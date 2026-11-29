"""Engine-step cost table C(K, B) from serving telemetry (openspec r6-step-cost-profile, design §5).

Pure Python: no vLLM or torch, so the server, the profile validator and the replay share it on CPU.
A step sample is the interval between two consecutive scheduling steps of the adaptive lane; it holds
everything one real step costs (forward, sampling, scheduler, planner and telemetry).
"""
from __future__ import annotations

import statistics
from typing import Dict, Iterable, List, Mapping, NamedTuple, Sequence, Tuple

BATCHES = (1, 2, 4, 8, 16, 32)
BUDGETS = (0, 1, 2, 3, 4)
MAX_INTERVAL_MS = 500.0
MIN_SAMPLES = 30
CONTEXT_SPREAD = 0.10
SCALE_BOUNDS = (0.3, 1.0)


class StepSample(NamedTuple):
    k: int
    batch: int
    interval_ms: float


def cell_key(k: int, batch: int) -> str:
    return f"k{k}_b{batch}"


def first_segment(records: List[dict], max_gap_s: float = 600.0) -> List[dict]:
    """Records before the first gap longer than max_gap_s (a later server appended to the same file)."""
    previous = None
    for index, record in enumerate(records):
        t = record.get("recorded_at")
        if isinstance(t, (int, float)):
            if previous is not None and t - previous > max_gap_s:
                return records[:index]
            previous = t
    return list(records)


def extract_step_samples(records: Iterable[dict]) -> List[StepSample]:
    """Stable step intervals: consecutive steps, same K as the step before, same batch as the step after.

    Reads per-request scheduled_budget records (full telemetry) or step_schedule records (compact).
    """
    steps: Dict[int, list] = {}
    for record in records:
        kind = record.get("record_type")
        if kind not in ("scheduled_budget", "step_schedule"):
            continue
        seq, t = record.get("schedule_sequence"), record.get("recorded_at")
        if not isinstance(seq, int) or not isinstance(t, (int, float)):
            continue
        if kind == "step_schedule":  # compact telemetry: one record per scheduling step
            steps[seq] = [t, record.get("batch_k"), int(record.get("n_requests") or 0)]
            continue
        step = steps.setdefault(seq, [t, record.get("scheduled_scalar_k"), 0])
        step[0] = min(step[0], t)
        step[2] += 1
    samples = []
    for seq in sorted(steps):
        prev, nxt = steps.get(seq - 1), steps.get(seq + 1)
        t, k, batch = steps[seq]
        if prev is None or nxt is None or not isinstance(k, int) or prev[1] != k or nxt[2] != batch:
            continue
        interval = (nxt[0] - t) * 1000.0
        if 0.0 < interval < MAX_INTERVAL_MS:
            samples.append(StepSample(k, batch, interval))
    return samples


def grid_batch(batch: int) -> int:
    if batch <= 2:
        return max(batch, 1)
    if batch <= 5:
        return 4
    if batch <= 11:
        return 8
    if batch <= 23:
        return 16
    return 32


def summarize_cells(samples_by_workload: Mapping[str, Sequence[StepSample]],
                    min_samples: int = MIN_SAMPLES) -> Dict[str, dict]:
    """Cells with at least one workload holding n >= min_samples: per-workload n and median, pooled stats for reference.

    Long-context workloads have slower steps at every K, and each K is mostly sampled from the workload
    that chose it, so K values are only compared within a workload (build_step_matrix merges them).
    """
    pooled: Dict[str, List[float]] = {}
    per_workload: Dict[str, Dict[str, List[float]]] = {}
    for workload, samples in samples_by_workload.items():
        for sample in samples:
            key = cell_key(sample.k, grid_batch(sample.batch))
            pooled.setdefault(key, []).append(sample.interval_ms)
            per_workload.setdefault(key, {}).setdefault(workload, []).append(sample.interval_ms)
    cells = {}
    for key in sorted(pooled):
        kept = {w: v for w, v in sorted(per_workload[key].items()) if len(v) >= min_samples}
        if not kept:
            continue
        values = pooled[key]
        q1, _, q3 = statistics.quantiles(values, n=4)
        medians = {w: statistics.median(v) for w, v in kept.items()}
        low, high = min(medians.values()), max(medians.values())
        cells[key] = {"status": "measured", "n": len(values), "median_ms": statistics.median(values),
                      "p25_ms": q1, "p75_ms": q3,
                      "per_workload": {w: {"n": len(kept[w]), "median_ms": medians[w]} for w in kept},
                      "context_spread": low > 0 and (high - low) / low > CONTEXT_SPREAD}
    return cells


def add_static_anchors(cells: Mapping[str, dict], statics: Mapping[Tuple[str, int], Tuple[float, float]],
                       interference: Mapping[Tuple[str, int], float], requests: int = 160) -> Dict[str, dict]:
    """K3 entries from the static lane (always K=3): step = TPOT_p50 x tau / interference, per (workload, batch).

    Only (K3, batch, workload) entries the telemetry lacks are added; the telemetry stays authoritative.
    """
    import copy
    out = copy.deepcopy(dict(cells))
    for (workload, batch), (tpot, tau) in sorted(statics.items()):
        factor = interference.get((workload, batch), 1.0)
        key = cell_key(3, batch)
        value = tpot * tau / factor
        cell = out.setdefault(key, {"status": "measured", "n": 0, "median_ms": value, "p25_ms": value,
                                    "p75_ms": value, "per_workload": {}, "context_spread": False})
        if workload in cell["per_workload"]:
            continue
        cell["per_workload"][workload] = {"n": requests, "median_ms": value, "source": "static_lane",
                                          "static_tpot_p50_ms": tpot, "static_tau": tau, "interference": factor}
    return out


def merge_workloads(cells: Mapping[str, dict], batch: int, budgets: Sequence[int] = BUDGETS,
                    iterations: int = 200) -> Dict[int, float]:
    """Per-batch additive log model ln C_w(K) = x_K + u_w (workload offsets centred); returns exp(x_K)."""
    import math
    obs, counts = {}, {}
    for k in budgets:
        cell = cells.get(cell_key(k, batch))
        if cell and cell.get("status") == "measured":
            for workload, stats in cell["per_workload"].items():
                obs[(k, workload)] = math.log(stats["median_ms"])
                counts[(k, workload)] = stats.get("n", 0)
    if not obs:
        return {}
    # K values are only comparable through a shared workload: keep the K-workload connected component
    # with the most workloads (then the most samples); the other K values are filled as unmeasured.
    components, seen = [], set()
    for start in sorted(obs):
        if start in seen:
            continue
        stack, members = [start], set()
        while stack:
            node = stack.pop()
            if node in members:
                continue
            members.add(node)
            stack.extend(other for other in obs if other not in members
                         and (other[0] == node[0] or other[1] == node[1]))
        seen |= members
        components.append(members)
    best = max(components, key=lambda m: (len({w for _, w in m}), sum(counts[o] for o in m), -min(m)[0]))
    obs = {key: value for key, value in obs.items() if key in best}
    ks = sorted({k for k, _ in obs})
    workloads = sorted({w for _, w in obs})
    offset = {w: 0.0 for w in workloads}
    level = {}
    for _ in range(iterations):
        level = {k: statistics.fmean(v - offset[w] for (kk, w), v in obs.items() if kk == k) for k in ks}
        offset = {w: statistics.fmean(v - level[k] for (k, ww), v in obs.items() if ww == w) for w in workloads}
        centre = statistics.fmean(offset.values())
        offset = {w: u - centre for w, u in offset.items()}
    return {k: math.exp(level[k]) for k in ks}


def _clamp(value: float) -> float:
    return min(max(value, SCALE_BOUNDS[0]), SCALE_BOUNDS[1])


def _pair_scales(matrix: Mapping[str, float], component: Mapping[str, float], ks: Sequence[int], batch: int) -> List[float]:
    """(C_step(k2) - C_step(k1)) / (C_comp(k2) - C_comp(k1)) for measured pairs where both deltas are positive."""
    scales = []
    for i, k1 in enumerate(ks):
        for k2 in ks[i + 1:]:
            step = matrix[cell_key(k2, batch)] - matrix[cell_key(k1, batch)]
            comp = component[cell_key(k2, batch)] - component[cell_key(k1, batch)]
            if step > 0 and comp > 0:
                scales.append(step / comp)
    return scales


def build_step_matrix(cells: Mapping[str, dict], component_matrix: Mapping[str, float],
                      batches: Sequence[int] = BATCHES, budgets: Sequence[int] = BUDGETS
                      ) -> Tuple[Dict[str, float], Dict[str, dict]]:
    """Full C(K, B) grid: measured cells, then the design §5.3 fill rules, then non-decreasing in K (PAV)."""
    matrix = {cell_key(k, b): value for b in batches for k, value in merge_workloads(cells, b, budgets).items()}
    fills: Dict[str, dict] = {}
    measured_at = {b: [k for k in budgets if cell_key(k, b) in matrix] for b in batches}
    comp_rows = [b for b in batches if all(cell_key(k, b) in component_matrix for k in budgets)]

    # Rule 0: the same K measured at a smaller and a larger batch -> linear in B between them.
    measured_keys = set(matrix)
    if not measured_keys:  # bootstrap: no engine-step measurement yet, every cell from the component calibration
        for b in batches:
            for k in budgets:
                key = cell_key(k, b)
                if key in component_matrix:
                    matrix[key] = float(component_matrix[key])
                    fills[key] = {"rule": "component_bootstrap"}
    for k in budgets:
        known = [b for b in batches if cell_key(k, b) in measured_keys]
        for b in batches:
            key = cell_key(k, b)
            lower = [x for x in known if x < b]
            upper = [x for x in known if x > b]
            if key in matrix or not lower or not upper:
                continue
            lo, hi = lower[-1], upper[0]
            c_lo, c_hi = matrix[cell_key(k, lo)], matrix[cell_key(k, hi)]
            matrix[key] = c_lo + (c_hi - c_lo) * (b - lo) / (hi - lo)
            fills[key] = {"rule": "batch_interp", "from": [lo, hi]}
    measured_at = {b: [k for k in budgets if cell_key(k, b) in measured_keys] for b in batches}

    # Rule 0b: a K between two known cells of the same batch is linear in K (verification work grows per token).
    for b in batches:
        known = [k for k in budgets if cell_key(k, b) in matrix]
        for k in budgets:
            key = cell_key(k, b)
            lower = [m for m in known if m < k]
            upper = [m for m in known if m > k]
            if key in matrix or not lower or not upper:
                continue
            lo, hi = lower[-1], upper[0]
            c_lo, c_hi = matrix[cell_key(lo, b)], matrix[cell_key(hi, b)]
            matrix[key] = c_lo + (c_hi - c_lo) * (k - lo) / (hi - lo)
            fills[key] = {"rule": "k_interp", "from": [lo, hi]}

    all_scales = [s for b in comp_rows for s in _pair_scales(matrix, component_matrix, measured_at[b], b)]
    global_scale = _clamp(statistics.median(all_scales)) if all_scales else 1.0

    # Rule 1: same batch, scaled component delta from the nearest measured K.
    for b in comp_rows:
        ks = measured_at[b]
        if not ks:
            continue
        scales = _pair_scales(matrix, component_matrix, ks, b)
        scale = _clamp(statistics.median(scales)) if scales else global_scale
        for k in budgets:
            key = cell_key(k, b)
            if key in matrix:
                continue
            source = min(ks, key=lambda m: (abs(m - k), m))
            matrix[key] = matrix[cell_key(source, b)] + scale * (
                component_matrix[key] - component_matrix[cell_key(source, b)])
            fills[key] = {"rule": "same_batch_delta", "from": source, "s": scale}

    # Rule 2: batches beyond the component grid, shaped like the largest complete component row.
    complete = [b for b in comp_rows if all(cell_key(k, b) in matrix for k in budgets)]
    if complete:
        ref = max(complete)
        span = matrix[cell_key(3, ref)] - matrix[cell_key(0, ref)]
        for b in batches:
            if b in comp_rows or span <= 0:
                continue
            c0, c3 = matrix.get(cell_key(0, b)), matrix.get(cell_key(3, b))
            if c0 is None or c3 is None:
                continue
            for k in budgets:
                key = cell_key(k, b)
                if key in matrix:
                    continue
                weight = (matrix[cell_key(k, ref)] - matrix[cell_key(0, ref)]) / span
                matrix[key] = c0 + weight * (c3 - c0)
                fills[key] = {"rule": "row_shape", "from": ref, "w": weight}

    # Rule 3: linear in B between known cells of the same K; beyond the last known batch, extend the
    # line through the two nearest known batches (or hold a single known value).
    for k in budgets:
        known = [b for b in batches if cell_key(k, b) in matrix]
        if not known:
            raise ValueError(f"No measured or derivable cost for K={k}")
        for b in batches:
            key = cell_key(k, b)
            if key in matrix:
                continue
            lower = [x for x in known if x < b]
            upper = [x for x in known if x > b]
            if lower and upper:
                lo, hi = lower[-1], upper[0]
                rule = "batch_interp"
            else:
                side = lower if lower else upper
                pair = side[-2:] if lower else side[:2]
                if len(pair) < 2:
                    matrix[key] = matrix[cell_key(k, side[0] if upper else side[-1])]
                    fills[key] = {"rule": "batch_hold", "from": pair[0]}
                    continue
                lo, hi = pair
                rule = "batch_extrap"
            c_lo, c_hi = matrix[cell_key(k, lo)], matrix[cell_key(k, hi)]
            matrix[key] = c_lo + (c_hi - c_lo) * (b - lo) / (hi - lo)
            fills[key] = {"rule": rule, "from": [lo, hi]}

    # Non-decreasing in K at every batch. Estimated cells are first kept between their measured
    # neighbours, so an estimate never moves a measured cell; PAV then resolves measured-vs-measured.
    for b in batches:
        for index, k in enumerate(budgets):
            key = cell_key(k, b)
            if key not in fills:
                continue
            lower = [matrix[cell_key(m, b)] for m in budgets[:index] if cell_key(m, b) in measured_keys]
            upper = [matrix[cell_key(m, b)] for m in budgets[index + 1:] if cell_key(m, b) in measured_keys]
            value = matrix[key]
            if upper and value > min(upper):
                value = min(upper)
            if lower and value < max(lower):
                value = max(lower)
            if value != matrix[key]:
                matrix[key] = value
                fills[key]["capped"] = True
    for b in batches:
        keys = [cell_key(k, b) for k in budgets]
        blocks = [[matrix[key], 1, [key]] for key in keys]
        merged: List[list] = []
        for block in blocks:
            merged.append(block)
            while len(merged) > 1 and merged[-2][0] > merged[-1][0]:
                value_b, count_b, keys_b = merged.pop()
                value_a, count_a, keys_a = merged.pop()
                count = count_a + count_b
                merged.append([(value_a * count_a + value_b * count_b) / count, count, keys_a + keys_b])
        for value, count, members in merged:
            if count == 1:
                continue
            for key in members:
                if matrix[key] != value:
                    fills.setdefault(key, {"rule": "measured"})["pav"] = True
                matrix[key] = value
    return {cell_key(k, b): matrix[cell_key(k, b)] for b in batches for k in budgets}, fills


STEP_SCHEMA = "flexsds-step-v1"
STEP_SEMANTICS = "engine_step_interval_from_serving_telemetry"


def evidence_digest(evidence: Mapping) -> str:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()


def make_step_profile(cells: Mapping[str, dict], component_profile: Mapping, *, device: str,
                      sm_architecture: str, sources: Sequence[dict], vllm_version: str) -> dict:
    """A flexsds-step-v1 profile whose matrix is rebuilt from its own evidence by build_step_matrix."""
    from datetime import datetime, timezone
    component_matrix = dict(component_profile["cost_matrix_ms"])
    matrix, fills = build_step_matrix(cells, component_matrix)
    evidence = {"cells": {key: dict(cells[key]) for key in sorted(cells)},
                "component_matrix": component_matrix,
                "component_sha256": component_profile.get("metadata", {}).get("raw_sha256"),
                "fills": fills, "sources": [dict(s) for s in sources]}
    return {"metadata": {"schema": STEP_SCHEMA, "measurement_status": "measured", "scalar_only": True,
                         "device": device, "sm_architecture": sm_architecture,
                         "provenance": "serving_telemetry_schedule_interval",
                         "raw_sha256": evidence_digest(evidence),
                         "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                         "cost_semantics": STEP_SEMANTICS, "vllm_version": vllm_version},
            "models": dict(component_profile["models"]), "draft_method": component_profile["draft_method"],
            "grid": {"batches": list(BATCHES), "candidate_budgets": list(BUDGETS)},
            "cost_matrix_ms": matrix, "evidence": evidence}


def make_bootstrap_profile(component_profile: Mapping) -> dict:
    """A flexsds-step-v1 profile for a GPU without campaign telemetry (design §15).

    Every cell is estimated from the component calibration (rule component_bootstrap; batches beyond the
    calibrated grid are extrapolated in B; non-decreasing in K). The raw calibration samples are kept in
    evidence.component_evidence so the validator can rebuild the component matrix. Deterministic: the
    timestamp is the calibration's own, so the same calibration always gives the same file.
    """
    meta = component_profile["metadata"]
    component_matrix = dict(component_profile["cost_matrix_ms"])
    matrix, fills = build_step_matrix({}, component_matrix)
    evidence = {"cells": {}, "component_matrix": component_matrix,
                "component_sha256": meta.get("raw_sha256"),
                "component_grid": dict(component_profile["grid"]),
                "component_evidence": component_profile["evidence"],
                "fills": fills,
                "sources": [{"role": "component calibration (bootstrap)",
                             "measurement_mode": meta.get("measurement_mode"),
                             "timestamp_utc": meta.get("timestamp_utc")}]}
    return {"metadata": {"schema": STEP_SCHEMA, "measurement_status": "bootstrap", "scalar_only": True,
                         "device": meta["device"], "sm_architecture": meta["sm_architecture"],
                         "provenance": "component_calibration_bootstrap",
                         "raw_sha256": evidence_digest(evidence),
                         "timestamp_utc": meta.get("timestamp_utc"),
                         "cost_semantics": STEP_SEMANTICS, "vllm_version": meta.get("vllm_version"),
                         "measurement_mode": meta.get("measurement_mode")},
            "models": dict(component_profile["models"]), "draft_method": component_profile["draft_method"],
            "grid": {"batches": list(BATCHES), "candidate_budgets": list(BUDGETS)},
            "cost_matrix_ms": matrix, "evidence": evidence}


def calibrated_batches(profile: Mapping) -> List[int]:
    """Batches with calibration data: a bootstrap profile's component grid, else the profile grid."""
    if (profile.get("metadata") or {}).get("measurement_status") == "bootstrap":
        return list(((profile.get("evidence") or {}).get("component_grid") or {}).get("batches") or [])
    return list((profile.get("grid") or {}).get("batches") or [])

