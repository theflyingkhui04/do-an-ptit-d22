"""Batch-K choice with a switch margin (openspec r6-step-cost-profile, design §6)."""
from __future__ import annotations

import math
import random

import pytest

from src.server.budget_planner import AdaptiveBudgetPlanner, choose_batch_k
from tests.test_r6_batch_k_selection import _best_k_by_throughput, _profile, make_planner

def E_TAU(k, alpha):
    return 1.0 + sum(alpha**j for j in range(1, k + 1))


def _costs(profile, budgets, batch):
    return {k: profile.get_cost(k, batch) for k in budgets}


def test_margin_zero_matches_reference():
    profile, budgets = _profile()
    rng = random.Random(20261128)
    for _ in range(500):
        batch = rng.choice([1, 4, 8, 32])
        alphas = [rng.uniform(0.2, 0.9) for _ in range(batch)]
        prev = rng.choice([None, 0, 1, 2, 3, 4])
        k, _, _ = choose_batch_k(alphas, _costs(profile, budgets, batch), prev, budgets=budgets,
                                 expected_tokens=E_TAU, switch_margin=0.0)
        assert k == _best_k_by_throughput(profile, budgets, alphas, batch)


def _flat_costs(overrides=None):
    costs = {0: 20.0, 1: 20.0, 2: 20.0, 3: 20.0, 4: 20.0}
    costs.update(overrides or {})
    return costs


def test_hold_when_gain_below_margin():
    # alpha 0.5: E[tau(1)] = 1.5, E[tau(3)] = 1.875. Cost of K3 chosen so K1 beats K3 by 3 %.
    c3 = 1.875 * 20.0 / 1.5 * 1.03
    k, scores, reason = choose_batch_k([0.5], _flat_costs({2: 99.0, 3: c3, 4: 99.0}), 3,
                                       budgets=[0, 1, 2, 3, 4], expected_tokens=E_TAU)
    assert (k, reason) == (3, "hold")
    assert scores[1] / scores[3] == pytest.approx(1.03)


def test_switch_when_gain_at_or_above_margin():
    c3 = 1.875 * 20.0 / 1.5 * 1.0501
    k, _, reason = choose_batch_k([0.5], _flat_costs({2: 99.0, 3: c3, 4: 99.0}), 3,
                                  budgets=[0, 1, 2, 3, 4], expected_tokens=E_TAU)
    assert (k, reason) == (1, "best")


def test_hold_requires_prev_feasible():
    # prev K3 no longer beats K=0 by min_speedup: fall to K=0 even though the gap is small.
    k, scores, reason = choose_batch_k([0.02], _flat_costs(), 3, budgets=[0, 1, 2, 3, 4], expected_tokens=E_TAU)
    assert scores[3] < 1.05 * scores[0]
    assert (k, reason) == (0, "k0")


def test_no_previous_k_picks_best():
    k, _, reason = choose_batch_k([0.6], {0: 20.0, 1: 21.0, 2: 22.0, 3: 23.0, 4: 24.0}, None,
                                  budgets=[0, 1, 2, 3, 4], expected_tokens=E_TAU)
    assert reason == "best" and k == 4


def test_planner_holds_and_probe_does_not_update_prev():
    planner = make_planner()
    assert planner.k_switch_margin == pytest.approx(0.05)
    plan = planner.plan_step(["r1"], batch_size=1, kv_usage=0.1)
    first = plan.batch_k
    assert planner._last_batch_k == first
    planner._last_batch_k = 2
    batch = {"best_k": 0, "probe_k": 2}
    planner._batch_fallback_steps = planner._batch_probe_interval  # next K=0 step would probe
    before = planner._last_batch_k
    planner._record_batch_choice(batch, probe=True)
    assert planner._last_batch_k == before
