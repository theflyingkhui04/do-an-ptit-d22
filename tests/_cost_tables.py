"""Explicit step-cost tables for unit tests.

Controllers decide K only from measured step costs and refuse without them (MissingCostProfileError), so a test
that exercises another behaviour (memory guard, adapter bookkeeping, telemetry, cleanup) passes one of these.
"""
from __future__ import annotations

# Step cost in ms per (K, batch size). K3 is the best budget for alpha 0.80-0.95 at B=1, and no budget pays
# (speedup <= 1.05 over K0) once alpha falls to about 0.55 or below.
K3_TABLE = {(0, 1): 20.0, (1, 1): 30.0, (2, 1): 36.0, (3, 1): 39.0, (4, 1): 48.0}


def k3_profile():
    """A fresh CostProfile over K3_TABLE (controllers may keep a reference, so never share one instance)."""
    from src.proposer.controller import CostProfile
    return CostProfile(matrix=dict(K3_TABLE))


# Step cost in ms per (K, batch size) under which the cost-driven rule (candidates 0/2/3/4, min speedup 1.05)
# picks exactly the K the deleted alpha-threshold rule picked: K0 below alpha 0.65, K2 from 0.65, K3 from 0.80,
# K4 from 0.90 (checked on a 0.0001 alpha grid; one measured batch row, so it holds for every batch size).
THRESHOLD_TABLE = {(0, 1): 20.0, (2, 1): 39.476, (3, 1): 47.759, (4, 1): 56.87}


def threshold_profile():
    """A fresh EmpiricalCostProfile over THRESHOLD_TABLE, the profile class serving builds from a measured file."""
    from src.proposer.controller import EmpiricalCostProfile
    return EmpiricalCostProfile(matrix=dict(THRESHOLD_TABLE))
