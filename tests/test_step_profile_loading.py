"""Step-cost profiles (flexsds-step-v1): build, validate, load, and serve (openspec r6-step-cost-profile §5.4–5.5)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from flexsds.core import cost_model as cm
from flexsds.core.hardware import HardwareInfo, build_remote_hardware_info

L4 = HardwareInfo(device_name="NVIDIA L4", sm_architecture="sm_89", total_vram_mb=24000.0, free_vram_mb=24000.0,
                  cuda_version="12.4", is_cuda_available=True, device_count=1, gpu_match_label="L4")
from flexsds.core.step_profile import STEP_SCHEMA, make_step_profile

PROFILES = Path(__file__).resolve().parents[1] / "src" / "flexsds" / "profiles"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "profiles"
# Component calibrations left the package (one profile per card); tests use copies of the campaign evidence.
A10_COMPONENT = FIXTURES / "a10_component_calibration.json"
T4_COMPONENT = FIXTURES / "t4_component_calibration.json"
A100_COMPONENT = FIXTURES / "a100_component_calibration.json"
# The packaged L40S profile (a bootstrap step profile since 29/11) stands in as the source of an L40S table.
L40S_COMPONENT = sorted(PROFILES.glob("profile_sm_89_remote_l40s_step_*.json"))[0]


def _cells(values):
    return {key: {"status": "measured", "n": 100, "median_ms": v, "p25_ms": v - 0.5, "p75_ms": v + 0.5,
                  "per_workload": {"W2": {"n": 100, "median_ms": v}}, "context_spread": False} for key, v in values.items()}


def _step_profile(component_path=A10_COMPONENT, device=None):
    component = json.loads(component_path.read_text(encoding="utf-8"))
    meta = component["metadata"]
    cells = _cells({"k1_b1": 18.43, "k3_b1": 20.58, "k4_b1": 21.76, "k0_b32": 23.19, "k1_b32": 26.91,
                    "k1_b8": 20.23, "k3_b8": 22.58})
    return make_step_profile(cells, component, device=device or meta["device"],
                             sm_architecture=meta["sm_architecture"],
                             sources=[{"path": "W3.jsonl.gz", "sha256": "0" * 64, "records": 10}],
                             vllm_version="0.30.0")


def test_step_profile_round_trip():
    data = _step_profile()
    assert data["metadata"]["schema"] == STEP_SCHEMA
    assert data["metadata"]["cost_semantics"] == "engine_step_interval_from_serving_telemetry"
    assert cm.validate_profile(json.loads(json.dumps(data))) is not None
    assert set(data["cost_matrix_ms"]) == {f"k{k}_b{b}" for k in range(5) for b in (1, 2, 4, 8, 16, 32)}
    assert data["cost_matrix_ms"]["k3_b1"] == pytest.approx(20.58)


def test_step_profile_tampered_matrix_rejected():
    data = _step_profile()
    data["cost_matrix_ms"]["k3_b1"] = 15.0
    with pytest.raises(ValueError):
        cm.validate_profile(data)


def test_step_profile_tampered_evidence_rejected():
    data = _step_profile()
    data["evidence"]["cells"]["k3_b1"]["median_ms"] = 15.0
    with pytest.raises(ValueError):
        cm.validate_profile(data)


def test_step_profile_wrong_card_rejected():
    data = _step_profile(L40S_COMPONENT)
    with pytest.raises(ValueError):
        cm.validate_profile(data, L4)


def test_component_profile_is_still_valid_calibration_input():
    # Not a runtime profile any more, but still the input that profile import converts.
    data = json.loads(A10_COMPONENT.read_text(encoding="utf-8"))
    assert cm.validate_measured_profile(data) is not None


def test_unknown_schema_rejected():
    with pytest.raises(ValueError):
        cm.validate_profile({"metadata": {"schema": "something-else", "measurement_status": "measured"}})

def test_step_profile_of_l40s_never_serves_l4(tmp_path, monkeypatch):
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "profile_sm_89_remote_l40s_step_test.json").write_text(json.dumps(_step_profile(L40S_COMPONENT)),
                                                                      encoding="utf-8")
    monkeypatch.setattr(cm, "PROFILES_DIR", bundled)
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path / "none")
    assert cm._measured_for_card(bundled / "profile_sm_89_remote_l40s_step_test.json",
                                 build_remote_hardware_info("modal", "L40S")) is True
    assert cm._measured_for_card(bundled / "profile_sm_89_remote_l40s_step_test.json", L4) is False

def test_campaign_readiness_uses_step_profiles_with_user_components_present(tmp_path, monkeypatch):
    from experiments import run_benchmark_campaign as camp

    user = tmp_path / "user"
    user.mkdir()
    for name, source in (("profile_sm_75_remote_t4_fcda5486b12d_full.json", T4_COMPONENT),
                         ("profile_sm_80_remote_a100_fcda5486b12d_full.json", A100_COMPONENT)):
        shutil.copy(source, user / name)
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", user)
    readiness = camp.resolve_adaptive_profiles(["T4", "A10", "A100"])
    assert all("_step_" in readiness[g]["profile_name"] for g in ("T4", "A10", "A100")), readiness


def test_imported_step_profile_is_measured_and_preferred(tmp_path, monkeypatch):
    from flexsds.core.profile_import import import_profile

    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path)
    text = sorted(PROFILES.glob("profile_sm_86_remote_a10_step_*.json"))[0].read_text(encoding="utf-8")
    path, status = import_profile(text, directory=tmp_path)
    assert status == "measured" and path.parent == tmp_path
    _, name = cm.load_profile_for_hardware(build_remote_hardware_info("modal", "A10"), strict=True)
    assert name == path.name


def test_each_packaged_card_has_exactly_one_measured_profile():
    # One profile per card: the engine-step profile replaced the component calibration for A10, T4 and A100.
    devices = {}
    for path in PROFILES.glob("profile_*.json"):
        meta = json.loads(path.read_text(encoding="utf-8")).get("metadata", {})
        if meta.get("schema") in cm.MEASURED_SCHEMAS:
            devices.setdefault(meta["device"], []).append((meta["schema"], path.name))
    assert all(len(found) == 1 for found in devices.values()), devices
    assert {device: found[0][0] for device, found in devices.items()} == {
        "NVIDIA A10": "flexsds-step-v1", "Tesla T4": "flexsds-step-v1",
        "NVIDIA A100-SXM4-80GB": "flexsds-step-v1", "NVIDIA L40S": "flexsds-step-v1"}


def test_bootstrap_profile_round_trip_from_a_component_calibration():
    from flexsds.core.step_profile import make_bootstrap_profile
    component = json.loads(A10_COMPONENT.read_text(encoding="utf-8"))
    data = json.loads(json.dumps(make_bootstrap_profile(component)))
    assert data["metadata"]["schema"] == STEP_SCHEMA and data["metadata"]["measurement_status"] == "bootstrap"
    assert data["evidence"]["cells"] == {} and data["metadata"]["device"] == "NVIDIA A10"
    assert cm.validate_profile(data) is not None
    assert data["cost_matrix_ms"]["k3_b32"] == pytest.approx(component["cost_matrix_ms"]["k3_b32"])


def test_bootstrap_profile_rejects_tampered_raw_samples():
    from flexsds.core.step_profile import make_bootstrap_profile
    data = make_bootstrap_profile(json.loads(A10_COMPONENT.read_text(encoding="utf-8")))
    data["evidence"]["component_evidence"]["groups"][0]["records"][0]["samples"]["target"] += 5.0
    with pytest.raises(ValueError):
        cm.validate_profile(data)


def test_component_profile_is_not_a_runtime_profile():
    with pytest.raises(ValueError, match="Import hardware profile") as caught:
        cm.validate_profile(json.loads(A10_COMPONENT.read_text(encoding="utf-8")))
    # The CLI has no `profile import` command: the only import is the wizard's menu entry.
    assert "profile import" not in str(caught.value)


def test_loader_skips_component_files_in_the_operator_store(tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    shutil.copy(A10_COMPONENT, user / "profile_sm_86_remote_a10g_fcda5486b12d.json")
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", user)
    for strict in (True, False):
        _, name = cm.load_profile_for_hardware(build_remote_hardware_info("modal", "A10"), strict=strict)
        assert name.startswith("profile_sm_86_remote_a10_step_"), strict


def test_import_converts_a_component_profile_to_a_bootstrap_step_profile(tmp_path, monkeypatch):
    from flexsds.core.profile_import import import_profile
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path)
    path, status = import_profile(A10_COMPONENT.read_text(encoding="utf-8"), directory=tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert status == "bootstrap" and data["metadata"]["schema"] == STEP_SCHEMA
    _, name = cm.load_profile_for_hardware(build_remote_hardware_info("modal", "A10"), strict=True)
    assert name == path.name
