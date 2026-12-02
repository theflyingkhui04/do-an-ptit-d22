"""Engine-step cost table built from serving telemetry (openspec r6-step-cost-profile, design §5)."""
from __future__ import annotations

import pytest

from flexsds.core.step_profile import (
    StepSample,
    merge_workloads,
    build_step_matrix,
    extract_step_samples,
    first_segment,
    grid_batch,
    summarize_cells,
)


def _sched(seq, k, t_ms, n=1):
    """n scheduled_budget records of one schedule step at time t_ms (milliseconds)."""
    return [{"record_type": "scheduled_budget", "schedule_sequence": seq, "scheduled_scalar_k": k,
             "recorded_at": t_ms / 1000.0 + i * 1e-6, "request_id": f"r{i}"} for i in range(n)]


def test_extract_keeps_only_stable_consecutive_steps():
    records = []
    for seq, (k, t) in enumerate([(3, 0), (3, 20), (3, 40), (1, 58), (1, 76), (1, 94)], start=1):
        records += _sched(seq, k, t)
    records += _sched(7, 1, 112, n=2)
    samples = extract_step_samples(records)
    assert [(s.k, s.batch, round(s.interval_ms)) for s in samples] == [(3, 1, 20), (3, 1, 18), (1, 1, 18)]


def test_extract_drops_non_positive_and_long_intervals():
    records = _sched(1, 3, 0) + _sched(2, 3, 0) + _sched(3, 3, 600) + _sched(4, 3, 620) + _sched(5, 3, 640)
    samples = extract_step_samples(records)
    assert [round(s.interval_ms) for s in samples] == [20, 20]


def test_extract_ignores_other_record_types():
    records = _sched(1, 3, 0) + [{"record_type": "planned_decision", "plan_sequence": 1}] + _sched(2, 3, 20) + _sched(3, 3, 40)
    assert [round(s.interval_ms) for s in extract_step_samples(records)] == [20]


def test_grid_batch_bins():
    assert [grid_batch(b) for b in (1, 2, 3, 5, 6, 11, 12, 23, 24, 32)] == [1, 2, 4, 4, 8, 8, 16, 16, 32, 32]


def test_first_segment_cuts_at_first_long_gap():
    records = [{"recorded_at": t} for t in (0.0, 1.0, 2.0, 2.0 + 18300, 3.0 + 18300)]
    assert len(first_segment(records)) == 3
    assert len(first_segment(records[:3])) == 3


def test_summarize_measured_needs_30_within_a_workload_and_flags_context_spread():
    split = {"W2": [StepSample(1, 1, 20.0)] * 29, "W3": [StepSample(1, 1, 20.0)] * 29}
    assert summarize_cells(split) == {}
    spread = {"W2": [StepSample(1, 1, 20.0)] * 30, "W3": [StepSample(1, 1, 23.0)] * 30}
    cell = summarize_cells(spread)["k1_b1"]
    assert cell["status"] == "measured" and cell["n"] == 60
    assert cell["per_workload"] == {"W2": {"n": 30, "median_ms": 20.0}, "W3": {"n": 30, "median_ms": 23.0}}
    assert cell["context_spread"] is True
    even = {"W2": [StepSample(1, 1, 20.0)] * 30, "W3": [StepSample(1, 1, 21.0)] * 30}
    assert summarize_cells(even)["k1_b1"]["context_spread"] is False


def test_merge_compares_k_within_workloads():
    # Long-context W1 is twice as slow at every K and mostly ran K3; W2 ran both K at the base cost.
    cells = {"k1_b8": {"status": "measured", "per_workload": {"W2": {"n": 50, "median_ms": 20.0}}},
             "k3_b8": {"status": "measured", "per_workload": {"W1": {"n": 900, "median_ms": 44.0},
                                                             "W2": {"n": 50, "median_ms": 22.0}}}}
    merged = merge_workloads(cells, 8)
    assert merged[3] / merged[1] == pytest.approx(1.10, abs=1e-6)


def _cells(values):
    return {key: {"status": "measured", "n": 100, "median_ms": v, "p25_ms": v, "p75_ms": v,
                  "per_workload": {"W": {"n": 100, "median_ms": v}}, "context_spread": False} for key, v in values.items()}


def _component(rows):
    """rows: {B: [C(0),C(1),C(2),C(3),C(4)]} -> component matrix."""
    return {f"k{k}_b{b}": c for b, row in rows.items() for k, c in enumerate(row)}


def test_fill_same_batch_delta():
    component = _component({b: [17.43, 15.20, 17.69, 18.47, 19.5] for b in (1, 2, 4, 8, 16, 32)})
    matrix, fills = build_step_matrix(_cells({"k1_b1": 18.43, "k3_b1": 20.58}), component)
    s = (20.58 - 18.43) / (18.47 - 15.20)
    assert fills["k4_b1"]["rule"] == "same_batch_delta"  # beyond the measured K: scaled component delta
    assert fills["k4_b1"]["s"] == pytest.approx(s, abs=1e-6)
    assert matrix["k4_b1"] == pytest.approx(20.58 + s * (19.5 - 18.47), abs=0.01)
    assert fills["k2_b1"]["rule"] == "k_interp"  # between measured K: linear in K
    assert matrix["k2_b1"] == pytest.approx((18.43 + 20.58) / 2)
    assert matrix["k1_b1"] == pytest.approx(18.43) and matrix["k3_b1"] == pytest.approx(20.58)


def test_fill_row_shape_beyond_component_grid():
    component = _component({b: [40.0, 50.0, 55.0, 60.0, 70.0] for b in (1, 2, 4, 8)})
    measured = {f"k{k}_b{b}": c for b in (1, 2, 4, 8) for k, c in enumerate([30.0, 40.0, 45.0, 50.0, 60.0])}
    measured.update({"k0_b8": 47.0, "k1_b8": 60.0, "k3_b8": 77.0, "k2_b8": 70.0, "k4_b8": 90.0,
                     "k0_b16": 52.0, "k3_b16": 92.0})
    matrix, fills = build_step_matrix(_cells(measured), component)
    assert fills["k4_b16"]["rule"] == "row_shape"
    assert matrix["k4_b16"] == pytest.approx(52.0 + (90 - 47) / (77 - 47) * (92 - 52), abs=1e-6)
    assert fills["k1_b16"]["rule"] == "k_interp"


def test_fill_batch_interpolation_when_row_empty():
    component = _component({b: [20.0, 20.0, 22.0, 24.0, 26.0] for b in (1, 2, 4, 8, 16, 32)})
    measured = {f"k{k}_b{b}": 20.0 + 2 * k + b / 4 for b in (1, 2, 8, 16, 32) for k in range(5)}
    matrix, fills = build_step_matrix(_cells(measured), component)
    assert fills["k3_b4"]["rule"] == "batch_interp"
    assert matrix["k3_b4"] == pytest.approx((measured["k3_b2"] * 4 + measured["k3_b8"] * 2) / 6, abs=1e-6)


def test_matrix_is_non_decreasing_in_k():
    component = _component({b: [18.0, 15.0, 17.0, 18.5, 19.5] for b in (1, 2, 4, 8, 16, 32)})
    measured = {f"k{k}_b{b}": c for b in (1, 2, 4, 8, 16, 32)
                for k, c in enumerate([19.0, 18.5, 19.6, 20.5, 21.7])}
    matrix, fills = build_step_matrix(_cells(measured), component)
    for b in (1, 2, 4, 8, 16, 32):
        row = [matrix[f"k{k}_b{b}"] for k in range(5)]
        assert row == sorted(row)
    assert matrix["k0_b1"] == pytest.approx(18.75) and fills["k0_b1"]["pav"] is True


def test_estimated_cell_never_moves_a_measured_cell():
    # Component K0 is above K1 (the calibration artefact): the filled K0 is capped at the measured K1.
    component = _component({b: [17.43, 15.20, 17.69, 18.47, 19.5] for b in (1, 2, 4, 8, 16, 32)})
    matrix, fills = build_step_matrix(_cells({"k1_b1": 18.43, "k3_b1": 20.58}), component)
    assert matrix["k1_b1"] == pytest.approx(18.43) and matrix["k3_b1"] == pytest.approx(20.58)
    assert matrix["k0_b1"] == pytest.approx(18.43) and fills["k0_b1"]["capped"] is True


def test_estimated_k0_does_not_lift_the_row():
    # A100-like row: only K4 measured at B=8, component K0 above every other K (calibration artefact).
    component = _component({b: [21.09, 17.07, 18.67, 19.48, 20.0] for b in (1, 2, 4, 8, 16, 32)})
    cells = _cells({"k4_b8": 26.97, "k1_b1": 21.14, "k1_b32": 28.35, "k3_b4": 23.85, "k3_b16": 28.19})
    matrix, fills = build_step_matrix(cells, component)
    assert fills["k3_b8"]["rule"] == "batch_interp"
    interpolated = 23.85 + (28.19 - 23.85) * 4 / 12
    assert interpolated <= matrix["k3_b8"] < matrix["k4_b8"]  # PAV may pool it with a higher estimated K2
    assert matrix["k3_b8"] < matrix["k4_b8"] == pytest.approx(26.97)
    row = [matrix[f"k{k}_b8"] for k in range(5)]
    assert row == sorted(row) and row[1] < row[4]


def test_merge_drops_k_values_not_linked_by_a_shared_workload():
    # A10 B=16: K0/K1 only seen in W2/W3, K2/K3 only in long-context W1_V3 -> not comparable.
    cells = {"k0_b16": {"status": "measured", "per_workload": {"W2": {"n": 46, "median_ms": 21.6},
                                                               "W3": {"n": 97, "median_ms": 21.9}}},
             "k1_b16": {"status": "measured", "per_workload": {"W3": {"n": 104, "median_ms": 22.6}}},
             "k2_b16": {"status": "measured", "per_workload": {"W1_V3": {"n": 1167, "median_ms": 56.0}}},
             "k3_b16": {"status": "measured", "per_workload": {"W1_V3": {"n": 36, "median_ms": 48.7}}}}
    assert sorted(merge_workloads(cells, 16)) == [0, 1]


def test_build_is_deterministic():
    component = _component({b: [17.43, 15.20, 17.69, 18.47, 19.5] for b in (1, 2, 4, 8, 16, 32)})
    cells = _cells({"k1_b1": 18.43, "k3_b1": 20.58, "k0_b32": 23.2, "k1_b32": 26.9})
    first = build_step_matrix(cells, component)
    second = build_step_matrix(cells, component)
    assert first == second
    matrix, _ = first
    assert set(matrix) == {f"k{k}_b{b}" for k in range(5) for b in (1, 2, 4, 8, 16, 32)}


def test_static_anchors_fill_only_missing_workload_cells():
    from flexsds.core.step_profile import add_static_anchors
    cells = {"k3_b8": {"status": "measured", "n": 40, "median_ms": 22.5, "p25_ms": 22.0, "p75_ms": 23.0,
                       "per_workload": {"W3": {"n": 40, "median_ms": 22.5}}, "context_spread": False}}
    statics = {("W3", 8): (13.4, 1.58), ("W2", 8): (19.4, 1.66), ("W2", 32): (44.0, 1.6)}
    interference = {("W3", 8): 1.0, ("W2", 8): 1.3, ("W2", 32): 1.53}
    out = add_static_anchors(cells, statics, interference)
    assert out["k3_b8"]["per_workload"]["W3"] == {"n": 40, "median_ms": 22.5}  # telemetry wins
    anchor = out["k3_b8"]["per_workload"]["W2"]
    assert anchor["source"] == "static_lane" and anchor["median_ms"] == pytest.approx(19.4 * 1.66 / 1.3)
    assert out["k3_b32"]["status"] == "measured"
    assert out["k3_b32"]["per_workload"]["W2"]["median_ms"] == pytest.approx(44.0 * 1.6 / 1.53)
    assert cells["k3_b8"]["per_workload"].keys() == {"W3"}  # input not mutated


def test_mid_k_cell_interpolates_between_known_neighbours():
    component = _component({b: [24.0, 43.0, 55.0, 68.0, 80.0] for b in (1, 2, 4, 8, 16, 32)})
    cells = _cells({"k0_b32": 24.1, "k1_b32": 31.2, "k3_b32": 56.9})
    matrix, fills = build_step_matrix(cells, component)
    assert fills["k2_b32"]["rule"] == "k_interp"
    assert matrix["k2_b32"] == pytest.approx((31.2 + 56.9) / 2)

def test_extract_reads_compact_step_schedule_records():
    records = [{"record_type": "step_schedule", "schedule_sequence": s, "batch_k": k, "n_requests": 1,
                "recorded_at": t / 1000.0} for s, (k, t) in enumerate([(3, 0), (3, 20), (3, 40), (1, 58)], start=1)]
    assert [(s.k, s.batch, round(s.interval_ms)) for s in extract_step_samples(records)] == [(3, 1, 20), (3, 1, 18)]


def test_bootstrap_matrix_comes_from_the_component_calibration():
    component = _component({b: [17.43, 15.20, 17.69, 18.47, 19.5] for b in (1, 2, 4, 8)})  # calibrated up to B=8
    matrix, fills = build_step_matrix({}, component)
    assert {f["rule"] for k, f in fills.items() if k.endswith(("_b1", "_b2", "_b4", "_b8"))} == {"component_bootstrap"}
    assert matrix["k3_b8"] == pytest.approx(18.47) and matrix["k4_b8"] == pytest.approx(19.5)
    assert matrix["k0_b1"] == matrix["k1_b1"] == pytest.approx((17.43 + 15.20) / 2)  # K0 > K1 artefact pooled
    assert fills["k3_b32"]["rule"] in ("batch_extrap", "batch_hold")
    for b in (1, 2, 4, 8, 16, 32):
        row = [matrix[f"k{k}_b{b}"] for k in range(5)]
        assert row == sorted(row)
