"""Build a flexsds-step-v1 cost profile from the adaptive-lane telemetry of one benchmark campaign.

openspec r6-step-cost-profile, design §5. The cost of one engine step is read from the interval
between consecutive scheduling steps (experiments/../serving_steps.jsonl.gz); cells R6 rarely chose
are filled from the GPU's component profile and marked as estimated.

    python experiments/build_step_cost_profile.py --gpu A10 --campaign flexsds-fast-a10-2611b \
        --summary experiments/results/flexsds_bench_flexsds-fast-a10-2611b_summary.json \
        --out-dir src/flexsds/profiles

The component calibration the campaign ran with (servers/<GPU>/hardware_profile.json in its evidence)
is the default input for the estimated cells.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flexsds.core.step_profile import (  # noqa: E402
    add_static_anchors,
    build_step_matrix,
    extract_step_samples,
    first_segment,
    make_step_profile,
    summarize_cells,
)

sys.path.insert(0, str(ROOT / "experiments"))
from replay_r6_batch_k import expected_tokens, load_plans  # noqa: E402

WORKLOADS = ("W1_V3", "W2", "W3")
# A campaign id becomes a folder name under --runs-root, so it must not contain path separators or "..".
CAMPAIGN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _read(path: Path) -> list:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


LOADS = {1: lambda b: b == 1, 8: lambda b: 2 <= b <= 8, 32: lambda b: b > 8}


def _interference(cells, component, plans_by_workload, summary):
    """I_w(c) = max(1, q2_w(c) / q2_w(1)), q2 = adaptive TPOT_p50 / (telemetry step / E[tau]) (design ruling 28/11)."""
    import statistics
    matrix, _ = build_step_matrix(cells, component["cost_matrix_ms"])
    q2 = {}
    for workload, steps in plans_by_workload.items():
        own = {key: c["per_workload"][workload]["median_ms"] for key, c in cells.items() if workload in c["per_workload"]}
        factor = statistics.median(own[k] / matrix[k] for k in own) if own else 1.0

        def cost(k, batch):
            grid = min((1, 2, 4, 8, 16, 32), key=lambda g: (abs(g - batch), g))
            key = f"k{k}_b{grid}"
            return own.get(key, matrix[key] * factor)

        for load, select in LOADS.items():
            sub = [s for s in steps if select(s.batch)]
            cell = summary.get((workload, "adaptive", load))
            if not sub or not cell or not cell.get("tpot_p50"):
                continue
            step = statistics.fmean(cost(s.old_k, s.batch) for s in sub)
            tokens = statistics.fmean(statistics.fmean(expected_tokens(s.old_k, a) for a in s.alphas) for s in sub)
            q2[(workload, load)] = cell["tpot_p50"] / (step / tokens)
    raw = {key: max(1.0, value / q2[(key[0], 1)]) for key, value in q2.items() if (key[0], 1) in q2}
    out = {}
    for workload in plans_by_workload:
        for load in LOADS:
            if (workload, load) in raw:
                out[(workload, load)] = raw[(workload, load)]
            else:
                others = [v for (w, l), v in raw.items() if l == load]
                out[(workload, load)] = statistics.median(others) if others else 1.0
    return out


def build(gpu: str, campaign: str, runs_root: Path, component_path: Path, summary_path: Path = None) -> dict:
    component = json.loads(component_path.read_text(encoding="utf-8"))
    samples, sources, plans = {}, [], {}
    for workload in WORKLOADS:
        path = runs_root / campaign / "servers" / gpu / f"{workload}__adaptive" / "telemetry" / "serving_steps.jsonl.gz"
        records = first_segment(_read(path))
        samples[workload] = extract_step_samples(records)
        plans[workload] = load_plans(records)[0]
        sources.append({"path": path.relative_to(runs_root).as_posix(), "campaign": campaign,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "records": len(records), "samples": len(samples[workload])})
    meta = component["metadata"]
    cells = summarize_cells(samples)
    if summary_path is not None:
        summary = {(c["workload"], c["lane"], c["concurrency"]): c
                   for c in json.loads(summary_path.read_text(encoding="utf-8"))["cells"]}
        interference = _interference(cells, component, plans, summary)
        statics = {(w, load): (c["tpot_p50"], c["tau"]) for (w, lane, load), c in summary.items()
                   if lane == "static" and load in LOADS and c.get("tpot_p50") and c.get("tau")}
        cells = add_static_anchors(cells, statics, interference)
        sources.append({"path": summary_path.name, "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                        "role": "static-lane K3 anchors",
                        "interference": {f"{w}@c{l}": round(v, 4) for (w, l), v in sorted(interference.items())}})
    return make_step_profile(cells, component, device=meta["device"],
                             sm_architecture=meta["sm_architecture"], sources=sources,
                             vllm_version=meta.get("vllm_version", "0.30.0"))


def _inside(parser: argparse.ArgumentParser, flag: str, path: Path, base: Path) -> Path:
    """Resolve a path given on the command line and refuse anything outside ``base``."""
    root = Path(base).resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root):
        parser.error(f"{flag} must stay inside {root}: {resolved}")
    return resolved


def main(argv=None, base: Path = ROOT) -> int:
    """``base`` is the folder every path argument must stay in: the repository (tests pass a temporary folder)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gpu", required=True, choices=["T4", "A10", "L40S", "A100"])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "experiments" / "runs" / "flexsds_bench")
    parser.add_argument("--component-profile", type=Path, default=None,
                        help="Component profile used for estimated cells (default: the campaign's evidence copy)")
    parser.add_argument("--summary", type=Path, default=None,
                        help="Campaign summary.json: anchors K3 cells with the static lane (design ruling 28/11)")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not CAMPAIGN_RE.fullmatch(args.campaign) or ".." in args.campaign:
        parser.error("--campaign must be a folder name of letters, digits, '.', '_' or '-' (no '..')")
    # Only paths checked by _inside reach the file reads and writes below.
    runs_root = _inside(parser, "--runs-root", args.runs_root, base)
    if args.component_profile is None:
        component = runs_root / args.campaign / "servers" / args.gpu / "hardware_profile.json"
    else:
        component = _inside(parser, "--component-profile", args.component_profile, base)
    summary = None if args.summary is None else _inside(parser, "--summary", args.summary, base)
    out_dir = _inside(parser, "--out-dir", args.out_dir, base)
    profile = build(args.gpu, args.campaign, runs_root, component, summary)
    sm = profile["metadata"]["sm_architecture"].replace("sm_", "")
    out = out_dir / f"profile_sm_{sm}_remote_{args.gpu.lower()}_step_{profile['metadata']['raw_sha256'][:12]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(profile, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    cells = profile["evidence"]["cells"]
    print(f"{out}: {len(cells)} measured cells, {len(profile['evidence']['fills'])} estimated or adjusted")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
