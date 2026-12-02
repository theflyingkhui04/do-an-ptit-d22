"""experiments/build_step_cost_profile.py: telemetry -> packaged flexsds-step-v1 profile."""
from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import pytest

from experiments import build_step_cost_profile as builder
from flexsds.core import cost_model as cm

ROOT = Path(__file__).resolve().parents[1]
# The A10 component calibration, kept in the A10 campaign evidence since it left the package.
COMPONENT = ROOT / "experiments" / "runs" / "flexsds_bench" / "flexsds-fast-a10-2611b" / "servers" / "A10" / "hardware_profile.json"
PATH_FLAGS = ("--runs-root", "--component-profile", "--summary", "--out-dir")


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


def _paths(root: Path) -> dict[str, Path]:
    """A complete set of CLI inputs under ``root`` (campaign, component calibration, summary) and the output folder."""
    _write_campaign(root / "runs", "camp", "A10")
    shutil.copy(COMPONENT, root / "component.json")
    (root / "summary.json").write_text('{"cells": []}\n', encoding="utf-8")
    return {"--runs-root": root / "runs", "--component-profile": root / "component.json",
            "--summary": root / "summary.json", "--out-dir": root / "out"}


def _argv(paths: dict[str, Path], flags=("--runs-root", "--component-profile", "--out-dir")) -> list[str]:
    argv = ["--gpu", "A10", "--campaign", "camp"]
    for flag in flags:
        argv += [flag, str(paths[flag])]
    return argv


def test_cli_builds_profile_from_small_fixture(tmp_path):
    paths = _paths(tmp_path)
    assert builder.main(_argv(paths), base=tmp_path) == 0
    [written] = list(paths["--out-dir"].glob("profile_sm_86_remote_a10_step_*.json"))
    data = json.loads(written.read_text(encoding="utf-8"))
    assert cm.validate_profile(data)["metadata"]["device"] == "NVIDIA A10"
    cells = data["evidence"]["cells"]
    assert cells["k1_b1"]["status"] == "measured" and round(cells["k1_b1"]["median_ms"], 3) == 18.0
    assert round(cells["k3_b1"]["median_ms"], 3) == 20.0
    assert [s["records"] for s in data["evidence"]["sources"]] == [84, 84, 84]
    assert written.name == f"profile_sm_86_remote_a10_step_{data['metadata']['raw_sha256'][:12]}.json"


def test_cli_refuses_paths_outside_the_repository(tmp_path, capsys):
    if tmp_path.resolve().is_relative_to(ROOT):
        pytest.skip("pytest's temporary folder is inside the repository here")
    paths = _paths(tmp_path)
    with pytest.raises(SystemExit) as exc:
        builder.main(_argv(paths))
    assert exc.value.code == 2
    assert "--runs-root" in capsys.readouterr().err
    assert not paths["--out-dir"].exists()


@pytest.mark.parametrize("campaign", ["../camp", "camp/../../camp", "..", "camp\\..\\x"])
def test_cli_refuses_a_campaign_name_with_path_parts(tmp_path, capsys, campaign):
    paths = _paths(tmp_path)
    argv = _argv(paths)
    argv[argv.index("camp")] = campaign
    with pytest.raises(SystemExit) as exc:
        builder.main(argv, base=tmp_path)
    assert exc.value.code == 2
    assert "--campaign" in capsys.readouterr().err
    assert not paths["--out-dir"].exists()


@pytest.mark.parametrize("flag", PATH_FLAGS)
def test_cli_refuses_each_path_outside_the_base(tmp_path, capsys, flag):
    base, outside = tmp_path / "repo", tmp_path / "elsewhere"
    inside_paths, outside_paths = _paths(base), _paths(outside)
    argv = ["--gpu", "A10", "--campaign", "camp"]
    for name in PATH_FLAGS:
        argv += [name, str((outside_paths if name == flag else inside_paths)[name])]
    with pytest.raises(SystemExit) as exc:
        builder.main(argv, base=base)
    assert exc.value.code == 2
    assert flag in capsys.readouterr().err
    assert not inside_paths["--out-dir"].exists() and not outside_paths["--out-dir"].exists()
