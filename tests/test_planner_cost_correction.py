"""Batch-K planner with online step-cost correction (openspec r6-online-cost-correction, design §6.3-6.5)."""
from __future__ import annotations

import json

import pytest

from src.proposer.controller import EmpiricalCostProfile
from src.server.budget_planner import AdaptiveBudgetPlanner
from tests.test_r6_batch_k_selection import make_planner, set_alpha

# Live A10 step-profile rows (01/12/2026 telemetry, step_plan "costs" at B=1 and B=32).
A10_LIKE = EmpiricalCostProfile(matrix={
    (0, 1): 18.81, (1, 1): 18.81, (2, 1): 19.91, (3, 1): 21.01, (4, 1): 22.23,
    (0, 32): 24.10, (1, 32): 31.18, (2, 32): 44.02, (3, 32): 56.87, (4, 32): 59.02})
W1_LIKE = {0: 1.29, 1: 2.56, 2: 2.56, 3: 2.56, 4: 2.56}   # measured / table on A10, W1_V3 at B=32
FLAT = {k: 1.0 for k in range(5)}
IDS = [f"r{i}" for i in range(32)]


def planner(**kwargs):
    return make_planner(controller_overrides={"cost_profile": A10_LIKE, "candidate_budgets": [0, 1, 2, 3, 4]},
                        **kwargs)


def drive(p, steps, ratio_by_k, b=32, alpha=0.6):
    """Plan `steps` steps of a full batch and report each one's measured duration; returns (batch_k, probe)."""
    ids = IDS[:b]
    out = []
    for _ in range(steps):
        for rid in ids:
            set_alpha(p, rid, alpha)
        plan = p.plan_step(ids, batch_size=b, kv_usage=0.1)
        probe = bool(p._last_decisions[ids[0]]["batch_probe"])
        p.record_step_done(plan.batch_k, b, A10_LIKE.get_cost(plan.batch_k, b) * ratio_by_k[plan.batch_k], 0)
        out.append((plan.batch_k, probe))
    return out


def _records(path, kind):
    return [r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            if r["record_type"] == kind]


def test_w1_like_switches_to_k0_within_ten_steps(tmp_path):
    p = planner(step_telemetry_path=str(tmp_path / "s.jsonl"))
    ks = drive(p, 40, W1_LIKE)
    assert ks[0][0] == 1  # v1 picks K1 at B=32: 1.6/31.18 > 1.05 * 1/24.10
    first_k0 = next(i for i, (k, _) in enumerate(ks) if k == 0)
    assert first_k0 <= 10
    assert all(k == 0 for k, probe in ks[first_k0:] if not probe)


def test_probes_keep_measuring_k1_after_the_switch():
    p = planner()
    ks = drive(p, 60, W1_LIKE)
    first_k0 = next(i for i, (k, _) in enumerate(ks) if k == 0)
    assert any(probe and k >= 1 for k, probe in ks[first_k0:])  # probe feasibility uses the table costs


def test_returns_to_k1_when_k1_becomes_cheap_again():
    p = planner()
    drive(p, 40, W1_LIKE)                     # long contexts: K0
    later = drive(p, 800, FLAT)               # short contexts again: probes refresh the K1 ratio
    assert later[-1] == (1, False)


def test_w2_like_matches_off_mode():
    on = drive(planner(), 200, FLAT)
    off = drive(planner(cost_correction="off"), 200, FLAT)
    assert on == off


def test_off_mode_ignores_samples():
    p = planner(cost_correction="off")
    assert p.record_step_done(1, 32, 80.0, 0) is False


def test_no_profile_yet_ignores_samples():
    assert planner().record_step_done(1, 32, 80.0, 0) is False


def test_step_plan_records_table_costs_and_factors(tmp_path):
    path = tmp_path / "s.jsonl"
    p = planner(step_telemetry_path=str(path))
    drive(p, 12, W1_LIKE)
    p.close()
    last = _records(path, "step_plan")[-1]
    assert last["table_costs"]["1"] == pytest.approx(31.18)
    assert last["cost_factors"]["1"] == pytest.approx(2.56)
    assert last["costs"]["1"] == pytest.approx(31.18 * 2.56)
    assert last["cost_factors"]["0"] is None or last["cost_factors"]["0"] == pytest.approx(1.29)


def test_cost_correction_snapshot_every_512_plans(tmp_path):
    path = tmp_path / "s.jsonl"
    p = planner(step_telemetry_path=str(path))
    drive(p, 1024, W1_LIKE)
    p.close()
    snaps = _records(path, "cost_correction")
    assert [s["plan_sequence"] for s in snaps] == [512, 1024]
    assert "factors" in snaps[0] and snaps[0]["accepted"] > 0


@pytest.mark.parametrize("raw,mode", [("", "online"), ("OFF", "off"), (" online ", "online")])
def test_from_env_parses_mode(raw, mode):
    assert AdaptiveBudgetPlanner.from_env({"ADAPTIVE_COST_CORRECTION": raw}).cost_correction == mode


def test_from_env_defaults_to_online():
    assert AdaptiveBudgetPlanner.from_env({}).cost_correction == "online"


def test_from_env_rejects_unknown_mode():
    with pytest.raises(ValueError):
        AdaptiveBudgetPlanner.from_env({"ADAPTIVE_COST_CORRECTION": "maybe"})


def test_corrector_error_falls_back_to_table(tmp_path, monkeypatch):
    path = tmp_path / "s.jsonl"
    p = planner(step_telemetry_path=str(path))

    def boom(*args, **kwargs):
        raise RuntimeError("corrector failed")

    monkeypatch.setattr(p._corrector, "correct", boom)
    drive(p, 3, W1_LIKE)
    p.close()
    last = _records(path, "step_plan")[-1]
    assert last["costs"] == last["table_costs"]
    assert set(last["cost_factors"].values()) == {None}


def test_corrector_error_raises_when_strict(monkeypatch):
    p = planner(strict=True)

    def boom(*args, **kwargs):
        raise RuntimeError("corrector failed")

    monkeypatch.setattr(p._corrector, "correct", boom)
    with pytest.raises(RuntimeError, match="corrector failed"):
        drive(p, 1, W1_LIKE)


# Rows B=1, 16 and 32 of the live A10 step profile (design §6.3a: groups follow the table rows).
GRID_PROFILE = EmpiricalCostProfile(matrix={
    **{key: value for key, value in A10_LIKE.matrix.items()},
    (0, 16): 21.73, (1, 16): 22.52, (2, 16): 29.42, (3, 16): 32.45, (4, 16): 32.45})


def test_planner_corrector_uses_the_profile_grid():
    p = make_planner(controller_overrides={"cost_profile": GRID_PROFILE, "candidate_budgets": [0, 1, 2, 3, 4]})
    ids = IDS[:20]
    for rid in ids:
        set_alpha(p, rid, 0.6)
    p.plan_step(ids, batch_size=20, kv_usage=0.1)  # a first choice gives the planner its table
    for _ in range(8):
        assert p.record_step_done(1, 20, GRID_PROFILE.get_cost(1, 20) * 1.5, 0) is True
    assert p._corrector.factors([1], 16)[1] == pytest.approx(1.5)
    assert p._corrector.factors([1], 32)[1] is None
