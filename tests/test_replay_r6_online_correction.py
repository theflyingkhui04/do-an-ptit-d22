"""Offline replay of the online step-cost correction (openspec r6-online-cost-correction, design §8)."""
from __future__ import annotations

from experiments.replay_r6_online_correction import replay_with_correction

A10_32 = {"0": 24.10, "1": 31.18, "2": 44.02, "3": 56.87, "4": 59.02}  # live A10 table at B=32


def synthetic(*, b, k, table, interval_ratio, n, alphas, probe_every=0):
    """Compact step_plan records of a recording that always ran K=k; each interval closes the previous step."""
    records = []
    for i in range(n):
        records.append({
            "record_type": "step_plan", "plan_sequence": i + 1, "concurrency_batch_b": b,
            "batch_k_selected": k, "batch_probe": bool(probe_every and i and i % probe_every == 0),
            "alphas": list(alphas), "costs": dict(table),
            "step_interval_ms": None if i == 0 else table[str(k)] * interval_ratio,
        })
    return records


def test_w1_like_records_switch_to_k0_quickly():
    recs = synthetic(b=32, k=1, table=A10_32, interval_ratio=2.56, n=60, alphas=[0.6] * 32)
    out = replay_with_correction(recs)
    assert out["first_k0_after_b25"] is not None and out["first_k0_after_b25"] <= 20
    assert out["switches_b25_replay"] == 1  # one K1 -> K0 switch, no oscillation


def test_w2_like_records_keep_their_k():
    recs = synthetic(b=32, k=1, table=A10_32, interval_ratio=1.0, n=60, alphas=[0.6] * 32)
    out = replay_with_correction(recs)
    assert out["same_k_share"] == 1.0
    assert out["first_k0_after_b25"] is None
    assert out["switches_b25_replay"] == out["switches_b25_recorded"] == 0


def test_probe_steps_are_not_compared():
    recs = synthetic(b=32, k=1, table=A10_32, interval_ratio=1.0, n=60, alphas=[0.6] * 32, probe_every=20)
    for r in recs:
        if r["batch_probe"]:
            r["batch_k_selected"] = 4  # a forced probe K is not a decision to reproduce
    assert replay_with_correction(recs)["same_k_share"] == 1.0


def test_table_costs_take_precedence_over_costs():
    recs = synthetic(b=32, k=1, table=A10_32, interval_ratio=1.0, n=20, alphas=[0.6] * 32)
    for r in recs:  # a v2 recording: "costs" already corrected, "table_costs" is the table
        r["table_costs"], r["costs"] = dict(A10_32), {key: value * 3 for key, value in A10_32.items()}
    assert replay_with_correction(recs)["same_k_share"] == 1.0


A10_16 = {"0": 21.73, "1": 22.52, "2": 29.42, "3": 32.45, "4": 32.45}  # live A10 table row B=16


def test_replay_uses_grid_rows():
    # The batch drains at B=20 (costed with row 16) where K1 runs 2.56x the table, then refills to B=32 where
    # the table is right. With table-row groups the drain ratio must not reach B=32.
    drain = synthetic(b=20, k=1, table=A10_16, interval_ratio=2.56, n=20, alphas=[0.6] * 20)
    full = synthetic(b=32, k=1, table=A10_32, interval_ratio=1.0, n=40, alphas=[0.6] * 32)
    for i, record in enumerate(drain + full):
        record["plan_sequence"] = i + 1
    with_grid = replay_with_correction(drain + full, grid=(1, 2, 4, 8, 16, 32))
    assert with_grid["first_k0_after_b25"] is None
    assert with_grid["switches_b25_replay"] == 0
    shared_bucket = replay_with_correction(drain + full)  # power-of-two buckets: 17-32 mixes both rows
    assert shared_bucket["first_k0_after_b25"] is not None
