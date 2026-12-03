"""Cheap batch path and compact step telemetry (openspec r6-step-cost-profile, design §7)."""
from __future__ import annotations

import json
import random

import pytest

from src.server.budget_planner import AdaptiveBudgetPlanner
from tests.test_r6_batch_k_selection import make_planner


def _lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _drive(planner, steps, seed):
    """Random batch/KV trajectory with verification feedback; returns (batch_k, per_request_k) per step."""
    rng = random.Random(seed)
    active, next_id, out = [], 0, []
    for step in range(steps):
        while len(active) < rng.choice([1, 1, 4, 8, 16, 32]):
            active.append(f"r{next_id}")
            next_id += 1
        if rng.random() < 0.1 and len(active) > 1:
            gone = active.pop(0)
            planner.finish_request(gone)
        kv = rng.choice([0.1, 0.1, 0.1, 0.95])
        plan = planner.plan_step(list(active), batch_size=len(active), kv_usage=kv)
        out.append((plan.batch_k, dict(plan.per_request_k)))
        for req_id, k in plan.per_request_k.items():
            planner.record_scheduled_budget(req_id, plan.batch_k, k, dynamic=True, schedule_sequence=step + 1,
                                            plan_sequence=plan.plan_sequence)
            if k > 0:
                planner.record_verification(req_id, k, rng.randint(0, k))
    planner.close()
    return out


def test_cheap_path_same_k_as_full_path(tmp_path):
    full = make_planner(k_switch_margin=0.0, step_telemetry_path=str(tmp_path / "full.jsonl"),
                        step_telemetry_mode="full")
    compact = make_planner(k_switch_margin=0.0, step_telemetry_path=str(tmp_path / "compact.jsonl"),
                           step_telemetry_mode="compact")
    assert _drive(full, 300, 7) == _drive(compact, 300, 7)


def test_cheap_path_same_k_with_margin(tmp_path):
    full = make_planner(step_telemetry_path=str(tmp_path / "f.jsonl"), step_telemetry_mode="full")
    compact = make_planner(step_telemetry_path=str(tmp_path / "c.jsonl"), step_telemetry_mode="compact")
    assert _drive(full, 300, 11) == _drive(compact, 300, 11)


def test_memory_guard_caps_request_and_cooldown_advances(tmp_path):
    planner = make_planner(step_telemetry_path=str(tmp_path / "s.jsonl"))
    ks = []
    for kv in (0.95, 0.1, 0.1, 0.1):
        plan = planner.plan_step(["r1"], batch_size=1, kv_usage=kv)
        ks.append(plan.per_request_k["r1"])
        planner.record_verification("r1", max(plan.batch_k, 1), 1)
    assert ks[:3] == [0, 0, 0] and ks[3] > 0
    decisions = planner.plan_step(["r1"], batch_size=1, kv_usage=0.95).per_request_decisions
    assert decisions["r1"].decision_policy == "memory_guard" and decisions["r1"].k == 0


def test_compact_writes_one_plan_record_per_step(tmp_path):
    path = tmp_path / "s.jsonl"
    planner = make_planner(step_telemetry_path=str(path))
    assert planner.step_telemetry_mode == "compact"
    ids = [f"r{i}" for i in range(8)]
    for step in range(10):
        plan = planner.plan_step(ids, batch_size=8, kv_usage=0.1)
        for req_id in ids:
            planner.record_scheduled_budget(req_id, plan.batch_k, plan.per_request_k[req_id], dynamic=True,
                                            schedule_sequence=step + 1, plan_sequence=plan.plan_sequence)
    planner.close()
    records = _lines(path)
    kinds = [r["record_type"] for r in records]
    assert kinds.count("step_plan") == 10 and kinds.count("planned_decision") == 0
    assert kinds.count("step_schedule") == 10 and kinds.count("scheduled_budget") == 0
    first = next(r for r in records if r["record_type"] == "step_plan")
    for field in ("plan_sequence", "concurrency_batch_b", "batch_k_selected", "batch_probe", "reason",
                  "scores", "costs", "alphas", "guarded", "step_interval_ms", "recorded_at"):
        assert field in first
    assert first["concurrency_batch_b"] == 8 and len(first["alphas"]) == 8
    schedule = next(r for r in records if r["record_type"] == "step_schedule")
    assert schedule["n_requests"] == 8 and schedule["schedule_sequence"] == 1


def test_compact_feedback_aggregates(tmp_path):
    path = tmp_path / "s.jsonl"
    planner = make_planner(step_telemetry_path=str(path))
    plan = planner.plan_step(["a", "b", "c"], batch_size=3, kv_usage=0.1)

    class Source:
        plan_sequence = plan.plan_sequence
        schedule_sequence = 1
        request_k = 3
        batch_k = 3

    for req_id, accepted in (("a", 1), ("b", 3), ("c", 0)):
        planner.record_verification(req_id, 3, accepted, source=Source())
    planner.close()
    [feedback] = [r for r in _lines(path) if r["record_type"] == "step_feedback"]
    assert (feedback["n"], feedback["drafted"], feedback["accepted"], feedback["tested"]) == (3, 9, 4, 6)
    assert feedback["source_plan_sequence"] == plan.plan_sequence


def test_full_mode_unchanged(tmp_path):
    path = tmp_path / "s.jsonl"
    planner = make_planner(step_telemetry_path=str(path), step_telemetry_mode="full")
    plan = planner.plan_step(["a"], batch_size=1, kv_usage=0.1)
    planner.record_scheduled_budget("a", plan.batch_k, plan.batch_k, dynamic=True, schedule_sequence=1,
                                    plan_sequence=plan.plan_sequence)
    planner.record_verification("a", 3, 1)
    planner.close()
    assert [r["record_type"] for r in _lines(path)] == ["planned_decision", "scheduled_budget",
                                                         "verification_feedback"]


def test_step_interval_ms_recorded(tmp_path):
    path = tmp_path / "s.jsonl"
    planner = make_planner(step_telemetry_path=str(path))
    planner.plan_step(["a"], batch_size=1, kv_usage=0.1)
    planner.plan_step(["a"], batch_size=1, kv_usage=0.1)
    planner.close()
    plans = [r for r in _lines(path) if r["record_type"] == "step_plan"]
    assert plans[0]["step_interval_ms"] is None and plans[1]["step_interval_ms"] > 0


def test_request_aggregate_still_carries_last_decision(tmp_path):
    trace = tmp_path / "trace.jsonl"
    planner = make_planner(telemetry_path=str(trace), step_telemetry_path=str(tmp_path / "s.jsonl"))
    planner.plan_step(["a"], batch_size=1, kv_usage=0.1)
    record = planner.finish_request("a")
    assert record["record_type"] == "request_aggregate"
    assert record["last_planned_decision"]["batch_k_selected"] is not None
    assert record["concurrency_batch_b"] == 1


def test_env_telemetry_mode():
    assert AdaptiveBudgetPlanner.from_env({}).step_telemetry_mode == "compact"
    assert AdaptiveBudgetPlanner.from_env({"ADAPTIVE_STEP_TELEMETRY_MODE": "full"}).step_telemetry_mode == "full"
    with pytest.raises(ValueError):
        AdaptiveBudgetPlanner.from_env({"ADAPTIVE_STEP_TELEMETRY_MODE": "verbose"})


def test_request_aggregate_keeps_the_hardware_profile_identity(tmp_path):
    identity = {"name": "profile_sm_86_remote_a10_step_x.json", "sha256": "ab" * 32}
    planner = make_planner(telemetry_path=str(tmp_path / "trace.jsonl"), hardware_profile=identity)
    planner.plan_step(["a"], batch_size=1, kv_usage=0.1)
    record = planner.finish_request("a")
    assert record["hardware_profile"] == identity
    assert record["last_planned_decision"]["hardware_profile"] == identity
