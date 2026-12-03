"""experiments/replay_r6_batch_k.py: open-loop replay of the batch-K choice on recorded telemetry (design §8)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from replay_r6_batch_k import ReplayStep, load_plans, predicted_tpot, replay_steps  # noqa: E402


def _plan(seq, b, k, alphas, probe=False):
    return [{"record_type": "planned_decision", "plan_sequence": seq, "concurrency_batch_b": b,
             "batch_k_selected": k, "batch_probe": probe, "geometric_alpha_mle": a, "request_id": f"r{i}"}
            for i, a in enumerate(alphas)]


def test_replay_skips_bad_steps():
    records = (_plan(1, 2, 3, [0.5, 0.6]) + _plan(2, 2, 3, [None, None])
               + _plan(3, 3, 1, [0.5]) + _plan(4, 1, 1, [0.4]))
    steps, skipped = load_plans(records)
    assert [s.plan_sequence for s in steps] == [1, 4]
    assert skipped == 2  # all-null alphas; fewer decisions than the batch size


def test_replay_uses_choose_batch_k_state():
    # K1 beats K3 by 3 % at alpha 0.5 with these costs: the replay starting from K3 holds K3.
    costs = {0: 20.0, 1: 20.0, 2: 99.0, 3: 1.875 * 20.0 / 1.5 * 1.03, 4: 99.0}
    steps = [ReplayStep(i, 1, [0.5], 3, False) for i in range(1, 4)]
    assert replay_steps(steps, lambda k, b: costs[k], prev_k=3) == [3, 3, 3]
    assert replay_steps(steps, lambda k, b: costs[k], prev_k=None) == [1, 1, 1]


def test_model_check_formula():
    steps = [ReplayStep(1, 1, [0.5], 3, False), ReplayStep(2, 1, [0.5], 1, False)]
    cost = {3: 20.0, 1: 18.0}
    assert predicted_tpot(steps, lambda k, b: cost[k]) == pytest.approx((20 + 18) / (1.875 + 1.5))


def test_load_plans_reads_compact_step_plan_records():
    records = [{"record_type": "step_plan", "plan_sequence": 5, "concurrency_batch_b": 2, "batch_k_selected": 3,
                "batch_probe": False, "alphas": [0.5, 0.6]},
               {"record_type": "step_plan", "plan_sequence": 6, "concurrency_batch_b": 2, "batch_k_selected": 1,
                "batch_probe": True, "alphas": []}]
    steps, skipped = load_plans(records)
    assert steps == [ReplayStep(5, 2, [0.5, 0.6], 3, False)] and skipped == 1
