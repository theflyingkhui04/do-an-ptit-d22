"""CPU cost of the R6 planner per scheduling step: old per-request path vs cheap batch path (design §7).

Drives AdaptiveBudgetPlanner the way the scheduler does (plan_step, then one scheduled-budget and one
verification call per request) with the packaged A10 step profile, and reports microseconds per step.

    python experiments/bench_planner_overhead.py --steps 2000 --out experiments/results/r6_step_cost/planner_overhead.json
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.proposer.adapter import AdaptiveProposerAdapter  # noqa: E402
from src.proposer.controller import EmpiricalCostProfile  # noqa: E402
from src.server.budget_planner import AdaptiveBudgetPlanner  # noqa: E402


def _profile():
    path = sorted((ROOT / "src" / "flexsds" / "profiles").glob("profile_sm_86_remote_a10_step_*.json"))[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    matrix = {(int(k.split("_")[0][1:]), int(k.split("_")[1][1:])): v for k, v in data["cost_matrix_ms"].items()}
    return path.name, EmpiricalCostProfile(matrix=matrix), data["grid"]["candidate_budgets"]


def run(batch: int, steps: int, mode: str, telemetry: bool, seed: int = 1) -> float:
    _, profile, budgets = _profile()
    adapter = AdaptiveProposerAdapter(controller_kwargs={"cost_profile": profile, "candidate_budgets": budgets,
                                                         "alpha_estimator": "geometric_mle",
                                                         "enable_vram_guard": False})
    with tempfile.TemporaryDirectory() as tmp:
        planner = AdaptiveBudgetPlanner(adapter=adapter, k_selection="batch", step_telemetry_mode=mode,
                                        step_telemetry_path=str(Path(tmp) / "steps.jsonl") if telemetry else None,
                                        step_telemetry_flush_every=64)
        rng = random.Random(seed)
        ids = [f"r{i}" for i in range(batch)]
        start = time.perf_counter()
        for step in range(steps):
            plan = planner.plan_step(ids, batch_size=batch, kv_usage=0.3)
            for req_id in ids:
                planner.record_scheduled_budget(req_id, plan.batch_k, plan.per_request_k[req_id], dynamic=True,
                                                schedule_sequence=step + 1, plan_sequence=plan.plan_sequence)
            for req_id, k in plan.per_request_k.items():
                if k > 0:
                    planner.record_verification(req_id, k, rng.randint(0, k))
        elapsed = time.perf_counter() - start
        planner.close()
    return elapsed / steps * 1e6


def _inside(parser: argparse.ArgumentParser, flag: str, path: Path, base: Path) -> Path:
    """Resolve a path given on the command line and refuse anything outside ``base``."""
    root = Path(base).resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(root):
        parser.error(f"{flag} must stay inside {root}: {resolved}")
    return resolved


def main(argv=None, base: Path = ROOT) -> int:
    """``base`` is the folder the --out file must stay in: the repository (tests pass a temporary folder)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.out is not None:
        args.out = _inside(parser, "--out", args.out, base)
    rows = []
    for batch in (1, 8, 32):
        for mode, label in (("full", "old"), ("compact", "new")):
            for telemetry in (False, True):
                us = statistics.median(run(batch, args.steps, mode, telemetry, seed=r) for r in range(args.repeats))
                rows.append({"batch": batch, "path": label, "telemetry": "on" if telemetry else "off",
                             "us_per_step": round(us, 1)})
                print(f"B={batch:2d} {label:3s} telemetry={'on ' if telemetry else 'off'} {us:9.1f} us/step", flush=True)
    ratios = {}
    for batch in (1, 8, 32):
        old = next(r["us_per_step"] for r in rows if r["batch"] == batch and r["path"] == "old" and r["telemetry"] == "on")
        new = next(r["us_per_step"] for r in rows if r["batch"] == batch and r["path"] == "new" and r["telemetry"] == "on")
        ratios[str(batch)] = round(new / old, 3)
    print("new/old with telemetry:", ratios)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"profile": _profile()[0], "steps": args.steps, "repeats": args.repeats,
                                        "python": platform.python_version(), "machine": platform.processor(),
                                        "rows": rows, "new_over_old_with_telemetry": ratios}, indent=1) + "\n",
                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
