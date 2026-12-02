"""Open-loop replay of R6's batch-K choice on recorded adaptive telemetry (openspec r6-step-cost-profile §8).

For every recorded plan step (batch size, per-request alpha, old K) the new chooser picks K with the
engine-step cost table and the 5 % switch margin. Throughput is predicted with the same step table:
tokens = sum_i E[tau(K, alpha_i)], time = C_step(K, B). Alphas are taken as recorded (open loop).

    python experiments/replay_r6_batch_k.py --out-dir experiments/results/r6_step_cost
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from flexsds.core.step_profile import build_step_matrix, first_segment  # noqa: E402
from src.proposer.controller import EmpiricalCostProfile  # noqa: E402
from src.server.budget_planner import DEFAULT_K_SWITCH_MARGIN, choose_batch_k  # noqa: E402

BUDGETS = (0, 1, 2, 3, 4)
RUNS = ROOT / "experiments" / "runs" / "flexsds_bench"
RESULTS = ROOT / "experiments" / "results"
CAMPAIGNS = {
    "A10": ("flexsds-fast-a10-2611b", "flexsds_bench_flexsds-fast-a10-2611b_summary.json", "sm_86_remote_a10"),
    "T4": ("flexsds-fast-t4-2711c", "flexsds_bench_flexsds-fast-t4-2711c_summary.json", "sm_75_remote_t4"),
    "A100": ("flexsds-fast-a100-2711b", "flexsds_bench_flexsds-fast-a100-2711b_provisional_summary.json",
             "sm_80_remote_a100"),
}
WORKLOADS = ("W1_V3", "W2", "W3")
BUCKETS = ("B=1", "B=2-8", "B>8")


class ReplayStep(NamedTuple):
    plan_sequence: int
    batch: int
    alphas: List[float]
    old_k: int
    probe: bool


def expected_tokens(k: int, alpha: float) -> float:
    return 1.0 + sum(alpha ** j for j in range(1, k + 1))


def bucket(batch: int) -> str:
    return "B=1" if batch <= 1 else ("B=2-8" if batch <= 8 else "B>8")


def load_plans(records: Sequence[dict]) -> Tuple[List[ReplayStep], int]:
    """Plan steps with a decision per scheduled request and at least one finite alpha; returns (steps, skipped)."""
    grouped: "collections.OrderedDict[int, List[dict]]" = collections.OrderedDict()
    compact = []
    for record in records:
        if record.get("record_type") == "step_plan":
            compact.append(record)
            continue
        if record.get("record_type") == "planned_decision" and isinstance(record.get("plan_sequence"), int):
            grouped.setdefault(record["plan_sequence"], []).append(record)
    steps, skipped = [], 0
    for record in compact:  # compact telemetry: one step_plan record per plan with the alpha list
        alphas = [a for a in record.get("alphas") or [] if isinstance(a, (int, float))]
        batch, old_k = record.get("concurrency_batch_b"), record.get("batch_k_selected")
        if not alphas or not isinstance(batch, int) or not isinstance(old_k, int):
            skipped += 1
            continue
        steps.append(ReplayStep(record["plan_sequence"], batch, alphas, old_k, bool(record.get("batch_probe"))))
    for seq, decisions in grouped.items():
        batch = decisions[0].get("concurrency_batch_b")
        old_k = decisions[0].get("batch_k_selected")
        alphas = [d.get("geometric_alpha_mle") for d in decisions]
        alphas = [a for a in alphas if isinstance(a, (int, float))]
        if not isinstance(batch, int) or len(decisions) < batch or not alphas or not isinstance(old_k, int):
            skipped += 1
            continue
        steps.append(ReplayStep(seq, batch, alphas, old_k, bool(decisions[0].get("batch_probe"))))
    return steps, skipped


def replay_steps(steps: Sequence[ReplayStep], cost: Callable[[int, int], float], *, prev_k: Optional[int] = None,
                 margin: float = DEFAULT_K_SWITCH_MARGIN) -> List[int]:
    chosen = []
    for step in steps:
        costs = {k: cost(k, step.batch) for k in BUDGETS}
        k, _, _ = choose_batch_k(step.alphas, costs, prev_k, budgets=BUDGETS, expected_tokens=expected_tokens,
                                 switch_margin=margin)
        prev_k = k
        chosen.append(k)
    return chosen


def predicted_tpot(steps: Sequence[ReplayStep], cost: Callable[[int, int], float],
                   ks: Optional[Sequence[int]] = None) -> float:
    """Per-request TPOT = sum of step costs / sum of mean expected tokens per request."""
    ks = ks if ks is not None else [s.old_k for s in steps]
    time = sum(cost(k, s.batch) for s, k in zip(steps, ks))
    tokens = sum(statistics.fmean(expected_tokens(k, a) for a in s.alphas) for s, k in zip(steps, ks))
    return time / tokens


def throughput(steps: Sequence[ReplayStep], ks: Sequence[int], cost: Callable[[int, int], float]) -> float:
    tokens = sum(sum(expected_tokens(k, a) for a in s.alphas) for s, k in zip(steps, ks))
    return tokens / sum(cost(k, s.batch) for s, k in zip(steps, ks))


def _read_plans(path: Path) -> List[dict]:
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if '"planned_decision"' in line or '"step_plan"' in line:
                records.append(json.loads(line))
    return first_segment(records)


def _profile(stem: str) -> Tuple[str, dict]:
    path = sorted((ROOT / "src" / "flexsds" / "profiles").glob(f"profile_{stem}_step_*.json"))[0]
    return path.name, json.loads(path.read_text(encoding="utf-8"))


def _cost_fn(matrix: Dict[str, float]) -> Callable[[int, int], float]:
    table = EmpiricalCostProfile(matrix={(int(k.split("_")[0][1:]), int(k.split("_")[1][1:])): v
                                         for k, v in matrix.items()})
    return table.get_cost


def _workload_cost_fn(profile: dict, workload: str) -> Callable[[int, int], float]:
    """Per-workload step cost: the workload's own cell median when measured, else the table x workload factor."""
    cells, matrix = profile["evidence"]["cells"], profile["cost_matrix_ms"]
    own = {key: c["per_workload"][workload]["median_ms"] for key, c in cells.items() if workload in c["per_workload"]}
    factor = statistics.median(own[key] / matrix[key] for key in own) if own else 1.0
    merged = _cost_fn(matrix)

    def cost(k: int, batch: int) -> float:
        key = f"k{k}_b{1 if batch <= 1 else batch}"
        return own[key] if key in own else merged(k, batch) * factor
    return cost


def _holdout(profile: dict) -> dict:
    """K3 at B = 1/8/32: the final cell, its provenance, and the value the table had without static anchors."""
    cells = profile["evidence"]["cells"]
    stripped = {}
    for key, cell in cells.items():
        kept = {w: v for w, v in cell["per_workload"].items() if v.get("source") != "static_lane"}
        if kept:
            stripped[key] = dict(cell, per_workload=kept)
    without, _ = build_step_matrix(stripped, profile["evidence"]["component_matrix"])
    out = {}
    for batch in (1, 8, 32):
        key = f"k3_b{batch}"
        final = profile["cost_matrix_ms"][key]
        fill = profile["evidence"]["fills"].get(key, {})
        measured = key in cells and fill.get("rule", "measured") == "measured"
        sources = sorted({v.get("source", "telemetry") for v in cells.get(key, {}).get("per_workload", {}).values()})
        out[str(batch)] = {"final_ms": final, "measured": measured, "sources": sources,
                           "without_static_ms": without[key], "error_without_static_pct": 100.0 * (without[key] / final - 1.0)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=RESULTS / "r6_step_cost")
    parser.add_argument("--margin", type=float, default=DEFAULT_K_SWITCH_MARGIN)
    args = parser.parse_args(argv)
    report = {"margin": args.margin, "gpus": {}, "model_check": [], "criteria": {}}
    for gpu, (campaign, summary_name, stem) in CAMPAIGNS.items():
        profile_name, profile = _profile(stem)
        cost = _cost_fn(profile["cost_matrix_ms"])
        summary = {(c["workload"], c["lane"], c["concurrency"]): c
                   for c in json.loads((RESULTS / summary_name).read_text(encoding="utf-8"))["cells"]}
        gpu_report = {"campaign": campaign, "profile": profile_name, "workloads": {}}
        for workload in WORKLOADS:
            path = RUNS / campaign / "servers" / gpu / f"{workload}__adaptive" / "telemetry" / "serving_steps.jsonl.gz"
            steps, skipped = load_plans(_read_plans(path))
            new_ks = replay_steps(steps, cost, margin=args.margin)
            rows = {}
            for name in BUCKETS:
                idx = [i for i, s in enumerate(steps) if bucket(s.batch) == name]
                if not idx:
                    continue
                sub = [steps[i] for i in idx]
                old, new = [steps[i].old_k for i in idx], [new_ks[i] for i in idx]
                dist = lambda ks: {str(k): round(100.0 * ks.count(k) / len(ks), 1) for k in BUDGETS if ks.count(k)}
                t_old, t_new = throughput(sub, old, cost), throughput(sub, new, cost)
                t_static = throughput(sub, [3] * len(sub), cost)
                rows[name] = {"steps": len(sub), "old_k_pct": dist(old), "new_k_pct": dist(new),
                              "pred_tokens_per_ms": {"old": t_old, "new": t_new, "static_k3": t_static},
                              "new_vs_old_pct": 100.0 * (t_new / t_old - 1.0),
                              "new_vs_static_pct": 100.0 * (t_new / t_static - 1.0)}
            gpu_report["workloads"][workload] = {"steps": len(steps), "skipped": skipped, "buckets": rows}
            b1 = [s for s in steps if s.batch == 1]
            measured = summary.get((workload, "adaptive", 1))
            if b1 and measured:
                predicted = predicted_tpot(b1, _workload_cost_fn(profile, workload))
                report["model_check"].append({"gpu": gpu, "workload": workload, "predicted_tpot_ms": predicted,
                                              "measured_tpot_p50_ms": measured["tpot_p50"],
                                              "error_pct": 100.0 * (predicted / measured["tpot_p50"] - 1.0)})
            print(f"{gpu} {workload}: {len(steps)} steps, {skipped} skipped", flush=True)
        gpu_report["k3_anchor_check"] = _holdout(profile)
        report["gpus"][gpu] = gpu_report

    def share(gpu, workload, name, k):
        return report["gpus"][gpu]["workloads"][workload]["buckets"].get(name, {}).get("new_k_pct", {}).get(str(k), 0.0)

    all_rows = [(g, w, n, r) for g, gr in report["gpus"].items() for w, wr in gr["workloads"].items()
                for n, r in wr["buckets"].items()]
    worst_error = max(abs(m["error_pct"]) for m in report["model_check"])
    a100_high = [share("A100", w, "B>8", 1) for w in WORKLOADS]
    report["criteria"] = {
        "R1_model_error_max_pct (theo dõi)": {"value": worst_error, "pass": None},
        "R2_A10_W3_B1_K1_pct": {"value": share("A10", "W3", "B=1", 1), "pass": share("A10", "W3", "B=1", 1) <= 15.0},
        "R2_T4_W3_B1_K1_pct": {"value": share("T4", "W3", "B=1", 1), "pass": share("T4", "W3", "B=1", 1) <= 15.0},
        "R3_A100_W2_B2-8_K4_pct": {"value": share("A100", "W2", "B=2-8", 4),
                                    "pass": share("A100", "W2", "B=2-8", 4) <= 20.0},
        "R3_A100_B>8_K1_pct_max": {"value": max(a100_high), "pass": max(a100_high) <= 30.0},
        "R4_worst_new_vs_old_pct": {"value": min(r["new_vs_old_pct"] for *_, r in all_rows),
                                    "pass": min(r["new_vs_old_pct"] for *_, r in all_rows) >= -1.0},
        "R5_worst_new_vs_static_B<=8_pct": {
            "value": min(r["new_vs_static_pct"] for _, _, n, r in all_rows if n != "B>8"),
            "pass": min(r["new_vs_static_pct"] for _, _, n, r in all_rows if n != "B>8") >= -2.0},
    }
    anchors = [(g, b, c) for g, gr in report["gpus"].items() for b, c in gr["k3_anchor_check"].items()]
    report["criteria"]["R7_K3_measured_at_B1_8_32"] = {
        "value": sum(1 for *_, c in anchors if c["measured"]), "of": len(anchors),
        "pass": all(c["measured"] for *_, c in anchors)}
    overhead = RESULTS / "r6_step_cost" / "planner_overhead.json"
    if overhead.exists():
        ratios = json.loads(overhead.read_text(encoding="utf-8"))["new_over_old_with_telemetry"]
        report["criteria"]["R6_cpu_overhead_new_over_old"] = {
            "value": ratios, "pass": ratios["32"] <= 0.5 and ratios["1"] <= 0.7}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "replay_summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (args.out_dir / "replay_report.md").write_text(render(report), encoding="utf-8")
    for name, item in report["criteria"].items():
        verdict = "INFO" if item["pass"] is None else ("PASS" if item["pass"] else "FAIL")
        print(f"{name}: {item['value']} -> {verdict}")
    return 0


def render(report: dict) -> str:
    lines = ["# Replay R6 batch-K với bảng chi phí bước (open loop)", "",
             f"Biên đổi K: {report['margin']:.0%}. Tốc độ là dự đoán bằng chính bảng chi phí bước, không phải đo.", "",
             "## Tiêu chí (design §8)", "", "| Tiêu chí | Giá trị | Kết quả |", "|---|---|---|"]
    for name, item in report["criteria"].items():
        value = item["value"]
        shown = ", ".join(f"B={k}: {v:.3f}" for k, v in value.items()) if isinstance(value, dict) else f"{value:.1f}"
        if "of" in item:
            shown = f"{item['value']}/{item['of']}"
        verdict = "theo dõi" if item["pass"] is None else ("ĐẠT" if item["pass"] else "CHƯA ĐẠT")
        lines.append(f"| {name} | {shown} | {verdict} |")
    lines += ["", "## Ô K3 sau khi neo bằng làn static (hold-out: giá trị nếu không neo)", "",
              "| GPU | B | K3 cuối (ms) | Nguồn | Không neo (ms) | Sai số nếu không neo |", "|---|---|---|---|---|---|"]
    for gpu, gr in report["gpus"].items():
        for batch, c in gr["k3_anchor_check"].items():
            lines.append(f"| {gpu} | {batch} | {c['final_ms']:.1f} | {'+'.join(c['sources']) or 'ước lượng'} | "
                         f"{c['without_static_ms']:.1f} | {c['error_without_static_pct']:+.1f}% |")
    lines += ["", "## Kiểm tra mô hình (TPOT c=1, quyết định cũ)", "",
              "| GPU | Workload | TPOT dự đoán (ms) | TPOT đo p50 (ms) | Sai số |", "|---|---|---|---|---|"]
    for m in report["model_check"]:
        lines.append(f"| {m['gpu']} | {m['workload']} | {m['predicted_tpot_ms']:.2f} | {m['measured_tpot_p50_ms']:.2f} "
                     f"| {m['error_pct']:+.1f}% |")
    lines += ["", "## Phân bố K và tốc độ dự đoán", "",
              "| GPU | Workload | Tải | Số bước | K cũ (%) | K mới (%) | Mới/cũ | Mới/static K=3 |",
              "|---|---|---|---|---|---|---|---|"]
    for gpu, gr in report["gpus"].items():
        for workload, wr in gr["workloads"].items():
            for name, r in wr["buckets"].items():
                fmt = lambda d: " ".join(f"K{k}:{v:g}" for k, v in d.items())
                lines.append(f"| {gpu} | {workload} | {name} | {r['steps']} | {fmt(r['old_k_pct'])} | "
                             f"{fmt(r['new_k_pct'])} | {r['new_vs_old_pct']:+.1f}% | {r['new_vs_static_pct']:+.1f}% |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
