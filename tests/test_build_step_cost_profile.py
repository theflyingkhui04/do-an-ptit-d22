"""experiments/build_step_cost_profile.py: telemetry -> packaged flexsds-step-v1 profile."""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

from flexsds.core import cost_model as cm

ROOT = Path(__file__).resolve().parents[1]
# The A10 component calibration, kept in the A10 campaign evidence since it left the package.
COMPONENT = ROOT / "experiments" / "runs" / "flexsds_bench" / "flexsds-fast-a10-2611b" / "servers" / "A10" / "hardware_profile.json"


def _write_campaign(root: Path, campaign: str, gpu: str) -> None:
    """Three adaptive servers; each has 40 stable K1 steps and 40 stable K3 steps at B=1 (18 and 20 ms)."""
    for workload in ("W1_V3", "W2", "W3"):
        path = root / campaign / "servers" / gpu / f"{workload}__adaptive" / "telemetry" / "serving_steps.jsonl.gz"
        path.parent.mkdir(parents=True)
        t, seq, lines = 1000.0, 0, []
        for k, dt in ((1, 0.018), (3, 0.020)):
            for _ in range(42):
                seq += 1
                lines.append(json.dumps({"record_type": "scheduled_budget", "schedule_sequence": seq,
                                         "scheduled_scalar_k": k, "recorded_at": t, "request_id": "r"}))
                t += dt
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def test_cli_builds_profile_from_small_fixture(tmp_path):
    runs = tmp_path / "runs"
    _write_campaign(runs, "camp", "A10")
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "build_step_cost_profile.py"), "--gpu", "A10",
         "--campaign", "camp", "--runs-root", str(runs), "--component-profile", str(COMPONENT),
         "--out-dir", str(out)],
        capture_output=True, text=True, cwd=ROOT, check=False)
    assert result.returncode == 0, result.stderr
    [written] = list(out.glob("profile_sm_86_remote_a10_step_*.json"))
    data = json.loads(written.read_text(encoding="utf-8"))
    assert cm.validate_profile(data)["metadata"]["device"] == "NVIDIA A10"
    cells = data["evidence"]["cells"]
    assert cells["k1_b1"]["status"] == "measured" and round(cells["k1_b1"]["median_ms"], 3) == 18.0
    assert round(cells["k3_b1"]["median_ms"], 3) == 20.0
    assert [s["records"] for s in data["evidence"]["sources"]] == [84, 84, 84]
    assert written.name == f"profile_sm_86_remote_a10_step_{data['metadata']['raw_sha256'][:12]}.json"
