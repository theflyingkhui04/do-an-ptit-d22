"""Online correction of the batch-K step-cost table (openspec r6-online-cost-correction, design §6).

The step profile gives C(K, B) per GPU, without the context length. Long contexts (W1: ~2-3.4k tokens per
request) make speculative steps much dearer than the table: A10, K1 at B=32 cost 79.7 ms against 31.2 ms in
the table. The scheduler reports every finished step; this module keeps, per (K, batch bucket), the last
ratios measured / table and returns the median as a factor on the table cost.
"""
from __future__ import annotations

import math
import statistics
from collections import deque
from typing import Deque, Dict, Mapping, Optional, Sequence, Tuple

WINDOW = 32           # ratios kept per (K, group)
MIN_SAMPLES = 8       # a cell corrects the table only with this many ratios
FACTOR_MIN = 0.5
FACTOR_MAX = 4.0
OUTLIER_RATIO = 6.0   # longer steps are idle gaps or stalls, not step cost
DEADBAND = 0.25       # factors within 1 +/- DEADBAND keep the table (design §6.3a): only clear table errors count

BUCKET_LABELS = ("1", "2", "3-4", "5-8", "9-16", "17-32", "33+")
_BUCKET_UPPER = (1, 2, 4, 8, 16, 32)  # inclusive upper edges of buckets 0..5; bucket 6 is everything above


def bucket_of(batch_size: int) -> int:
    """Bucket index 0..6 of a batch size (B < 1 counts as bucket 0); used when the table has no batch grid."""
    for index, upper in enumerate(_BUCKET_UPPER):
        if batch_size <= upper:
            return index
    return len(_BUCKET_UPPER)


def nearest_row(grid: Sequence[int], batch_size: int) -> int:
    """The table row a batch size is costed with: nearest measured B, the smaller one on ties.

    Same rule as EmpiricalCostProfile.get_cost, so every ratio of a group compares against the same table row.
    """
    return min(grid, key=lambda row: (abs(row - batch_size), row))


class StepCostCorrector:
    """Median of recent measured/table ratios per (K, batch group), clamped, with nearest-K borrowing.

    With a batch grid (the B rows of the step table) a group is the row a batch size is costed with; without
    one the power-of-two buckets of bucket_of are used.
    """

    def __init__(self, *, window: int = WINDOW, min_samples: int = MIN_SAMPLES,
                 clamp: Tuple[float, float] = (FACTOR_MIN, FACTOR_MAX), outlier_ratio: float = OUTLIER_RATIO,
                 grid: Optional[Sequence[int]] = None, deadband: float = DEADBAND):
        self._window = int(window)
        self._min_samples = int(min_samples)
        self._clamp = (float(clamp[0]), float(clamp[1]))
        self._outlier_ratio = float(outlier_ratio)
        self._grid = tuple(sorted({int(b) for b in grid})) if grid else None
        self._deadband = float(deadband)
        self._cells: Dict[Tuple[int, int], Deque[float]] = {}
        self._counts = {"accepted": 0, "rejected_prefill": 0, "rejected_outlier": 0, "rejected_table": 0}

    def _group(self, batch_size: int) -> int:
        return nearest_row(self._grid, batch_size) if self._grid else bucket_of(batch_size)

    def _label(self, group: int) -> str:
        return str(group) if self._grid else BUCKET_LABELS[group]

    def observe(self, k: int, batch_size: int, table_ms: float, measured_ms: float, prefill_tokens: int) -> bool:
        """Record one finished step; returns True when its ratio was kept."""
        if not (isinstance(table_ms, (int, float)) and math.isfinite(table_ms) and table_ms > 0):
            self._counts["rejected_table"] += 1
            return False
        if prefill_tokens > 0:
            self._counts["rejected_prefill"] += 1
            return False
        ratio = float(measured_ms) / float(table_ms)
        if not math.isfinite(ratio) or ratio > self._outlier_ratio or ratio <= 0:
            self._counts["rejected_outlier"] += 1
            return False
        cell = self._cells.setdefault((int(k), self._group(batch_size)), deque(maxlen=self._window))
        cell.append(ratio)
        self._counts["accepted"] += 1
        return True

    def _own(self, k: int, bucket: int) -> Optional[float]:
        cell = self._cells.get((k, bucket))
        if cell is None or len(cell) < self._min_samples:
            return None
        low, high = self._clamp
        return min(max(statistics.median(cell), low), high)

    def factor(self, k: int, batch_size: int) -> Optional[float]:
        """Raw factor of the (K, group) cell itself; None before MIN_SAMPLES ratios (no deadband)."""
        return self._own(int(k), self._group(batch_size))

    def factors(self, ks: Sequence[int], batch_size: int) -> Dict[int, Optional[float]]:
        """Factors used for ks: own factor, else (K>=1 only) the nearest measured K>=1, smaller K on ties.

        A factor within the deadband is reported as None: the table is kept (design §6.3a).
        """
        group = self._group(batch_size)
        measured = {k: f for k in {key for key, g in self._cells if g == group and key >= 1}
                    if (f := self._own(k, group)) is not None}
        out: Dict[int, Optional[float]] = {}
        for k in ks:
            factor = self._own(int(k), group)
            if factor is None and k > 0 and measured:
                factor = measured[min(measured, key=lambda other: (abs(other - k), other))]
            out[k] = None if factor is None or abs(factor - 1.0) <= self._deadband else factor
        return out

    def correct(self, table: Mapping[int, float], batch_size: int
                ) -> Tuple[Dict[int, float], Dict[int, Optional[float]]]:
        """Table costs multiplied by their factors (None = x1), and the factors used."""
        factors = self.factors(list(table), batch_size)
        costs = {k: float(v) * (factors[k] if factors[k] is not None else 1.0) for k, v in table.items()}
        return costs, factors

    def snapshot(self) -> dict:
        """Factor and sample count of every cell with at least one ratio, plus the filter counters."""
        cells: Dict[str, Dict[str, list]] = {}
        for (k, group), ratios in sorted(self._cells.items(), key=lambda item: (item[0][1], item[0][0])):
            cells.setdefault(self._label(group), {})[str(k)] = [self._own(k, group), len(ratios)]
        return {"factors": cells, **self._counts}
