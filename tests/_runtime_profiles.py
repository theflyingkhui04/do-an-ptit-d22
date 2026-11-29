"""Runtime profiles for tests: since design §15 only engine-step profiles are served (r6-step-cost-profile)."""
from __future__ import annotations

import json
import tempfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A10_COMPONENT = ROOT / "experiments" / "runs" / "flexsds_bench" / "flexsds-fast-a10-2611b" / "servers" / "A10" / "hardware_profile.json"


def bootstrap(component: dict) -> dict:
    from flexsds.core.step_profile import make_bootstrap_profile
    return make_bootstrap_profile(component)


@lru_cache(maxsize=None)
def a10_runtime_profile() -> Path:
    """The A10 component calibration as a bootstrap step profile (the format the server accepts)."""
    out = Path(tempfile.mkdtemp(prefix="flexsds-a10-bootstrap-")) / "profile_sm_86_a10_bootstrap.json"
    out.write_text(json.dumps(bootstrap(json.loads(A10_COMPONENT.read_text(encoding="utf-8")))), encoding="utf-8")
    return out
