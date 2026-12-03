"""Online step-cost correction per (K, batch bucket) (openspec r6-online-cost-correction, design §6.2-6.3)."""
from __future__ import annotations

import pytest

from src.server.step_cost_correction import BUCKET_LABELS, StepCostCorrector, bucket_of, nearest_row

GRID = (1, 2, 4, 8, 16, 32)  # A10 step-profile batch rows


def feed(c, k, b, ratio, n, table=30.0):
    for _ in range(n):
        c.observe(k, b, table, table * ratio, 0)


def test_bucket_edges():
    assert [bucket_of(b) for b in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 64)] == [0, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    assert bucket_of(0) == 0
    assert BUCKET_LABELS == ("1", "2", "3-4", "5-8", "9-16", "17-32", "33+")


def test_no_factor_before_min_samples():
    c = StepCostCorrector()
    feed(c, 1, 32, 2.0, 7)
    assert c.factor(1, 32) is None
    feed(c, 1, 32, 2.0, 1)
    assert c.factor(1, 32) == pytest.approx(2.0)


def test_window_keeps_last_32():
    c = StepCostCorrector()
    feed(c, 1, 32, 3.0, 8)
    feed(c, 1, 32, 1.0, 32)
    assert c.factor(1, 32) == pytest.approx(1.0)


def test_median_and_clamp():
    c = StepCostCorrector()
    feed(c, 1, 32, 5.0, 8)
    assert c.factor(1, 32) == 4.0
    d = StepCostCorrector()
    feed(d, 1, 32, 0.3, 8)
    assert d.factor(1, 32) == 0.5


def test_median_ignores_a_minority_of_slow_steps():
    c = StepCostCorrector()
    feed(c, 1, 32, 1.0, 6)
    feed(c, 1, 32, 5.5, 3)  # GC pause / CPU contention: below the outlier cut, but a minority
    assert c.factor(1, 32) == pytest.approx(1.0)


def test_rejects_prefill_outliers_and_bad_table():
    c = StepCostCorrector()
    assert c.observe(1, 32, 30.0, 60.0, prefill_tokens=5) is False
    assert c.observe(1, 32, 30.0, 30.0 * 6.5, 0) is False  # idle gap between request waves / stall
    assert c.observe(1, 32, 0.0, 30.0, 0) is False
    assert c.observe(1, 32, float("nan"), 30.0, 0) is False
    assert c.observe(1, 32, 30.0, 60.0, 0) is True
    s = c.snapshot()
    assert (s["accepted"], s["rejected_prefill"], s["rejected_outlier"], s["rejected_table"]) == (1, 1, 1, 2)


def test_borrow_nearest_measured_k_prefers_smaller_on_tie():
    c = StepCostCorrector()
    feed(c, 1, 32, 2.56, 8)
    assert c.factors([0, 1, 2, 3, 4], 32) == {0: None, 1: pytest.approx(2.56), 2: pytest.approx(2.56),
                                              3: pytest.approx(2.56), 4: pytest.approx(2.56)}
    feed(c, 3, 32, 1.8, 8)
    f = c.factors([0, 1, 2, 3, 4], 32)
    assert f[2] == pytest.approx(2.56) and f[4] == pytest.approx(1.8) and f[3] == pytest.approx(1.8)
    assert f[0] is None


def test_k0_never_borrows():
    c = StepCostCorrector()
    feed(c, 1, 32, 2.56, 8)
    assert c.factors([0], 32) == {0: None}
    feed(c, 0, 32, 1.29, 8)
    assert c.factors([0], 32) == {0: pytest.approx(1.29)}


def test_buckets_are_independent():
    c = StepCostCorrector()
    feed(c, 1, 32, 2.56, 8)
    assert c.factors([0, 1], 1) == {0: None, 1: None}


def test_correct_multiplies_table():
    c = StepCostCorrector()
    feed(c, 1, 32, 2.56, 8)
    costs, factors = c.correct({0: 24.10, 1: 31.18, 2: 44.02}, 32)
    assert costs[0] == pytest.approx(24.10) and costs[1] == pytest.approx(31.18 * 2.56)
    assert costs[2] == pytest.approx(44.02 * 2.56) and factors[0] is None


def test_snapshot_lists_measured_cells_only():
    c = StepCostCorrector()
    feed(c, 1, 32, 2.0, 8)
    feed(c, 3, 1, 1.0, 2)
    s = c.snapshot()
    assert s["factors"] == {"17-32": {"1": [pytest.approx(2.0), 8]}, "1": {"3": [None, 2]}}
    assert s["accepted"] == 10


# --- design §6.3a (amendments approved 01/12): table-row groups and a ±25 % deadband -----------------------

def test_grid_groups_follow_nearest_table_row():
    assert [nearest_row(GRID, b) for b in (1, 2, 3, 4, 5, 6, 7, 12, 13, 24, 25, 40)] == \
        [1, 2, 2, 4, 4, 4, 8, 8, 16, 16, 32, 32]


def test_drain_phase_ratio_does_not_leak_into_full_batch():
    c = StepCostCorrector(grid=GRID)
    feed(c, 1, 20, 1.4, 8)  # B=20 is costed with the B=16 row while the batch drains
    assert c.factors([1], 32)[1] is None
    assert c.factors([1], 20)[1] == pytest.approx(1.4)


@pytest.mark.parametrize("ratio,used", [(1.10, None), (1.20, None), (1.30, 1.30),
                                        (0.90, None), (0.80, None), (0.70, 0.70)])
def test_deadband_keeps_the_table_for_small_deviations(ratio, used):
    c = StepCostCorrector()
    feed(c, 1, 32, ratio, 8)
    assert c.factor(1, 32) == pytest.approx(ratio)  # the raw factor is still reported
    assert c.factors([1], 32)[1] == (None if used is None else pytest.approx(used))


def test_deadband_applies_to_borrowed_factors():
    c = StepCostCorrector()
    feed(c, 1, 32, 1.10, 8)
    assert c.factors([1, 2], 32) == {1: None, 2: None}


def test_grid_snapshot_labels_are_table_rows():
    c = StepCostCorrector(grid=GRID)
    feed(c, 1, 20, 1.4, 8)
    assert c.snapshot()["factors"] == {"16": {"1": [pytest.approx(1.4), 8]}}


def test_default_deadband_is_25_percent():
    from src.server.step_cost_correction import DEADBAND
    assert DEADBAND == 0.25
