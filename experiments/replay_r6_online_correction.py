"""Open-loop replay of R6's batch-K choice with the online step-cost correction (openspec
r6-online-cost-correction, design §8).

For every recorded compact step_plan (batch size, alphas, recorded K) the chooser picks K on the step table
scaled by StepCostCorrector; the corrector is then fed the recorded step: its K, the table cost and the
interval that closes it (step_interval_ms of the next plan). The recording ran v1, so only the K it executed
is ever measured, and prefill steps cannot be told apart (the median absorbs them).

    python experiments/replay_r6_online_correction.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.replay_r6_batch_k import expected_tokens  # noqa: E402
from src.server.budget_planner import DEFAULT_K_SWITCH_MARGIN, choose_batch_k  # noqa: E402
from src.server.step_cost_correction import StepCostCorrector  # noqa: E402

HIGH_LOAD_B = 25
WORKLOADS = ("W1_V3", "W2", "W3")
DEFAULT_CAMPAIGN = ROOT / "experiments" / "runs" / "flexsds_bench" / "flexsds-fast-a10-0112"
DEFAULT_OUT = ROOT / "experiments" / "results" / "r6_online_correction"


def _plans(records: Sequence[dict]) -> List[dict]:
    plans = [r for r in records if r.get("record_type") == "step_plan"
             and isinstance(r.get("concurrency_batch_b"), int) and isinstance(r.get("batch_k_selected"), int)
             and [a for a in r.get("alphas") or [] if isinstance(a, (int, float))]]
    return sorted(plans, key=lambda r: r["plan_sequence"])


def _switches(ks: Sequence[int]) -> int:
    return sum(1 for a, b in zip(ks, ks[1:]) if a != b)


def replay_with_correction(records: Sequence[dict], *, margin: float = DEFAULT_K_SWITCH_MARGIN,
                           grid: Optional[Sequence[int]] = None) -> dict:
    """Replay one server's compact step telemetry; returns agreement and high-load switch statistics.

    `grid` is the batch rows of the step table (as the planner uses it); None falls back to power-of-two buckets.
    """
    plans = _plans(records)
    corrector = StepCostCorrector(grid=grid)
    prev: Optional[int] = None
    replayed: List[int] = []
    for i, plan in enumerate(plans):
        table = {int(k): float(v) for k, v in (plan.get("table_costs") or plan["costs"]).items()}
        batch = plan["concurrency_batch_b"]
        alphas = [a for a in plan["alphas"] if isinstance(a, (int, float))]
        costs, _ = corrector.correct(table, batch)
        k, _, _ = choose_batch_k(alphas, costs, prev, budgets=sorted(table), expected_tokens=expected_tokens,
                                 switch_margin=margin)
        if not plan.get("batch_probe"):
            prev = k
        replayed.append(k)
        closing = plans[i + 1].get("step_interval_ms") if i + 1 < len(plans) else None
        recorded_k = plan["batch_k_selected"]
        if closing is not None and recorded_k in table:
            corrector.observe(recorded_k, batch, table[recorded_k], float(closing), 0)

    decisions = [(p, k) for p, k in zip(plans, replayed) if not p.get("batch_probe")]
    high = [(p, k) for p, k in decisions if p["concurrency_batch_b"] >= HIGH_LOAD_B]
    first_high = next((i for i, (p, _) in enumerate(decisions) if p["concurrency_batch_b"] >= HIGH_LOAD_B), None)
    first_k0 = next((i for i, (p, k) in enumerate(decisions)
                     if p["concurrency_batch_b"] >= HIGH_LOAD_B and k == 0), None)
    share: Dict[str, Dict[str, float]] = {}
    for label, picks in (("recorded", [p["batch_k_selected"] for p, _ in high]), ("replay", [k for _, k in high])):
        share[label] = {str(k): round(picks.count(k) / len(picks), 4) for k in sorted(set(picks))} if picks else {}
    return {
        "steps": len(plans),
        "decisions": len(decisions),
        "same_k_share": (sum(p["batch_k_selected"] == k for p, k in decisions) / len(decisions)) if decisions else None,
        "first_k0_after_b25": None if first_k0 is None else first_k0 - first_high,
        "switches_b25_recorded": _switches([p["batch_k_selected"] for p, _ in high]),
        "switches_b25_replay": _switches([k for _, k in high]),
        "k_share_b25": share,
        "corrector": corrector.snapshot(),
    }


def _read(path: Path) -> List[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if '"step_plan"' in line]


def profile_grid(path: Path) -> Optional[List[int]]:
    """Batch rows of a step profile (cost_matrix_ms keys k{K}_b{B}); None when the file has no matrix."""
    if not path.is_file():
        return None
    matrix = json.loads(path.read_text(encoding="utf-8")).get("cost_matrix_ms") or {}
    rows = sorted({int(key.split("_b")[1]) for key in matrix if "_b" in key})
    return rows or None


def evaluate(results: Dict[str, dict]) -> Dict[str, bool]:
    """Design §8 criteria (proposed, pending Dương's confirmation)."""
    w1 = results.get("W1_V3", {})
    return {
        "W1 K1->K0 within 20 steps at B>=25": w1.get("first_k0_after_b25") is not None
        and w1["first_k0_after_b25"] <= 20,
        "W2 and W3 keep K on >=95% of decisions": all(
            (results.get(w, {}).get("same_k_share") or 0) >= 0.95 for w in ("W2", "W3")),
        "no extra switching at B>=25": all(
            r["switches_b25_replay"] <= r["switches_b25_recorded"] + 2 for r in results.values()),
    }


def render(gpu: str, campaign: str, results: Dict[str, dict], verdict: Dict[str, bool]) -> str:
    lines = [f"# Replay hiệu chỉnh chi phí bước trực tuyến — {gpu} ({campaign})", "",
             "| Workload | Bước | Giữ nguyên K | K0 sau (bước, B≥25) | Đổi K ở B≥25 (ghi / replay) | K ở B≥25 (ghi) | K ở B≥25 (replay) |",
             "|---|---|---|---|---|---|---|"]
    for w, r in results.items():
        same = "—" if r["same_k_share"] is None else f"{r['same_k_share']:.1%}"
        k0 = "—" if r["first_k0_after_b25"] is None else str(r["first_k0_after_b25"])
        lines.append(f"| {w} | {r['steps']} | {same} | {k0} | {r['switches_b25_recorded']} / "
                     f"{r['switches_b25_replay']} | {r['k_share_b25']['recorded']} | {r['k_share_b25']['replay']} |")
    lines += ["", "| Tiêu chí (đề xuất, chờ Dương xác nhận) | Kết quả |", "|---|---|"]
    lines += [f"| {name} | {'PASS' if ok else 'FAIL'} |" for name, ok in verdict.items()]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--campaign-dir", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--gpu", default="A10")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--margin", type=float, default=DEFAULT_K_SWITCH_MARGIN)
    args = parser.parse_args(argv)
    grid = profile_grid(args.campaign_dir / "servers" / args.gpu / "hardware_profile.json")
    results = {}
    for workload in WORKLOADS:
        path = args.campaign_dir / "servers" / args.gpu / f"{workload}__adaptive" / "telemetry" / "serving_steps.jsonl"
        results[workload] = replay_with_correction(_read(path), margin=args.margin, grid=grid)
    verdict = evaluate(results)
    stem = f"replay_{args.gpu.lower()}_{args.campaign_dir.name.rsplit('-', 1)[-1]}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {"campaign": args.campaign_dir.name, "gpu": args.gpu, "margin": args.margin, "grid": grid,
              "results": results, "criteria": verdict}
    (args.out_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
    text = render(args.gpu, args.campaign_dir.name, results, verdict)
    (args.out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if all(verdict.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
