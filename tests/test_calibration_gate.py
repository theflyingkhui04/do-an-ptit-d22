"""Every FlexSDS endpoint needs a calibrated GPU: adaptive, static (--no-adaptive) and vanilla alike."""
from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest

import flexsds.cli.main as cli_main
from flexsds.cli.main import main
from flexsds.core import cost_model as cm
from flexsds.core.hardware import HardwareInfo

TARGET, DRAFT = "Qwen/Qwen2.5-7B-Instruct-AWQ", "duckhoi/qwen2.5-7b-eagle3.1-speculator"
MODES = {"adaptive": ["--draft", DRAFT], "static": ["--draft", DRAFT, "--no-adaptive"], "vanilla": ["--vanilla"]}
L4 = HardwareInfo("NVIDIA L4", "sm_89", 22000, 22000, "12.4", True)
PACKAGED = cm.PROFILES_DIR


def _fake_preflight(monkeypatch):
    report = SimpleNamespace(draft_method="eagle3", eagle_version="EAGLE-3.1", target_revision="a" * 40,
                             draft_revision="b" * 40, use_heterogeneous_vocab=False, identified_method="eagle3_1",
                             oom_risk=False, warnings=[], recommendations=[], summary=lambda: "Compatibility: COMPATIBLE")
    monkeypatch.setattr(cli_main, "evaluate_serving_preflight",
                        lambda *a, **kw: SimpleNamespace(report=report, launch_reasons=lambda allow_oom: []))


def _profile_dirs(monkeypatch, tmp_path, *, bundled=None):
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path / "user")
    monkeypatch.setattr(cm, "PROFILES_DIR", bundled if bundled is not None else tmp_path / "bundled")


@pytest.mark.parametrize("backend", ["modal", "colab"])
@pytest.mark.parametrize("mode", list(MODES))
def test_serve_refuses_every_endpoint_on_an_uncalibrated_gpu(backend, mode, tmp_path, monkeypatch, capsys):
    _profile_dirs(monkeypatch, tmp_path)
    _fake_preflight(monkeypatch)
    assert main(["serve", "--backend", backend, "--gpu", "T4", "--target", TARGET, "--dry-run", *MODES[mode]]) == 1
    out = capsys.readouterr().out
    assert "No measured latency profile" in out and "flexsds profile --benchmark" in out
    assert "for static speculation" not in out


def test_serve_refuses_a_local_uncalibrated_gpu(tmp_path, monkeypatch, capsys):
    _profile_dirs(monkeypatch, tmp_path)
    _fake_preflight(monkeypatch)
    monkeypatch.setattr(cli_main, "detect_hardware", lambda: L4)
    assert main(["serve", "--backend", "local", "--target", TARGET, "--draft", DRAFT, "--no-adaptive", "--dry-run"]) == 1
    assert "No measured latency profile" in capsys.readouterr().out


def test_serve_static_runs_on_a_calibrated_gpu(tmp_path, monkeypatch):
    _profile_dirs(monkeypatch, tmp_path, bundled=PACKAGED)
    _fake_preflight(monkeypatch)
    assert main(["serve", "--backend", "modal", "--gpu", "T4", "--target", TARGET, "--draft", DRAFT,
                 "--no-adaptive", "--dry-run"]) == 0


def test_serve_accepts_the_a10g_alias(tmp_path, monkeypatch):
    _profile_dirs(monkeypatch, tmp_path, bundled=PACKAGED)
    _fake_preflight(monkeypatch)
    assert main(["serve", "--backend", "modal", "--gpu", "A10G", "--target", TARGET, "--draft", DRAFT,
                 "--no-adaptive", "--dry-run"]) == 0


def test_serve_accepts_a_user_calibrated_profile(tmp_path, monkeypatch):
    _profile_dirs(monkeypatch, tmp_path)  # nothing packaged
    (tmp_path / "user").mkdir()
    packaged_t4 = sorted(PACKAGED.glob("profile_sm_75_remote_t4_step_*.json"))[0]
    shutil.copy(packaged_t4, tmp_path / "user" / packaged_t4.name)
    _fake_preflight(monkeypatch)
    assert main(["serve", "--backend", "modal", "--gpu", "T4", "--target", TARGET, "--draft", DRAFT,
                 "--no-adaptive", "--dry-run"]) == 0


def test_profile_lookup_reports_a_missing_profile(tmp_path, monkeypatch, capsys):
    _profile_dirs(monkeypatch, tmp_path)
    monkeypatch.setattr(cli_main, "detect_hardware", lambda: L4)
    assert main(["profile"]) == 1
    out = capsys.readouterr().out
    assert "flexsds profile --benchmark" in out
    assert "conservative_analytical_fallback" not in out and "Linked hardware profile" not in out


def _wizard_prompts(monkeypatch, *, adaptive: bool, on_missing: str, asked: list):
    def choose(question, choices, default_idx=0):
        q = question.lower()
        if "action" in q:
            return "Launch serving"
        if "model configuration" in q:
            return choices[0]
        if "platform" in q:
            return "Modal.com (Cloud Serverless GPU)"
        if "modal gpu" in q:
            return "A10 [Medium] (Recommended)"
        if "missing" in q:
            asked.append(list(choices))
            return on_missing
        return choices[default_idx]

    def yes_no(question, default_val=True):
        return adaptive if "hardwareadaptive" in question.lower() else False

    monkeypatch.setattr("flexsds.cli.wizard.prompt_choice", choose)
    monkeypatch.setattr("flexsds.cli.wizard.prompt_bool", yes_no)
    monkeypatch.setattr("flexsds.cli.wizard.prompt_string", lambda question, default_val="": default_val)


@pytest.mark.parametrize("adaptive", [True, False])
def test_wizard_missing_profile_offers_only_calibrate_or_abort(adaptive, tmp_path, monkeypatch):
    from flexsds.cli.wizard import run_interactive_wizard
    monkeypatch.chdir(tmp_path)
    _profile_dirs(monkeypatch, tmp_path)
    asked: list = []
    _wizard_prompts(monkeypatch, adaptive=adaptive, on_missing="Abort setup", asked=asked)
    result = run_interactive_wizard(HardwareInfo("AMD Ryzen", "cpu", 16000.0, 16000.0, "N/A", False))
    assert asked == [["Calibrate GPU profile now (run micro-benchmark)", "Abort setup"]]
    assert result == {"action": "abort", "exit_code": 1}
    assert not (tmp_path / "serving_config.json").exists()
