"""FlexSDS never guesses a step cost: without a measured profile it refuses instead (prod-final-cleanup)."""
import pytest

from src.proposer.controller import (AdaptiveDraftController, BudgetController, CostProfile,
                                     EmpiricalCostProfile, MissingCostProfileError)

A10_B1 = {(0, 1): 16.0, (1, 1): 18.4, (2, 1): 19.9, (3, 1): 21.0, (4, 1): 22.2}


def test_cost_profile_never_invents_a_cost():
    with pytest.raises(MissingCostProfileError):
        CostProfile().get_cost(0, 1)
    with pytest.raises(MissingCostProfileError):
        CostProfile(matrix={(0, 1): 16.0}).get_cost(3, 1)


def test_cost_profile_uses_the_closest_measured_batch_and_ties_to_the_smaller():
    profile = CostProfile(matrix={(1, 1): 18.0, (1, 4): 25.0, (1, 8): 30.0})
    assert profile.get_cost(1, 2) == 18.0
    assert profile.get_cost(1, 6) == 25.0


def test_missing_cost_error_is_a_value_error_naming_the_calibration_command():
    with pytest.raises(ValueError, match="flexsds profile --benchmark"):
        CostProfile().get_cost(0, 1)


def test_controllers_without_a_cost_matrix_refuse_to_decide():
    with pytest.raises(MissingCostProfileError):
        AdaptiveDraftController().select_budget(batch_size=1)
    with pytest.raises(MissingCostProfileError):
        AdaptiveDraftController().select_budget(batch_size=1, free_vram_mb=0.0)
    with pytest.raises(MissingCostProfileError):
        BudgetController().select_budget(batch_size=1)


def test_threshold_rule_is_gone():
    assert not hasattr(AdaptiveDraftController, "apply_budget_rule")


def test_controller_with_a_measured_matrix_still_decides():
    decision = AdaptiveDraftController(cost_profile=EmpiricalCostProfile(matrix=A10_B1)).select_budget(batch_size=1)
    assert decision.k in (0, 1, 2, 3, 4) and decision.decision_policy != "threshold"


# --- flexsds.core.cost_model and the Colab runner: no fabricated or borrowed profile -------------------------

from flexsds.core import cost_model as cm
from flexsds.core.hardware import HardwareInfo
from flexsds.server.colab_runner import ColabServingRunner

L4 = HardwareInfo("NVIDIA L4", "sm_89", 22000, 22000, "", True)
CPU = HardwareInfo("CPU", "cpu", 0, 0, "", False)
T4 = HardwareInfo("Tesla T4", "sm_75", 15360, 15360, "", True)


def test_no_profile_is_ever_fabricated(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path)
    for hw in (L4, CPU):
        assert cm.load_profile_for_hardware(hw) == (None, "")
        assert cm.load_profile_for_hardware(hw, strict=True) == (None, "")


def test_legacy_vendor_profiles_are_not_packaged():
    assert not (cm.PROFILES_DIR / "profile_sm75_t4.json").exists()
    assert not (cm.PROFILES_DIR / "profile_sm89_l4.json").exists()


def test_t4_still_resolves_its_measured_step_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path)
    for strict in (False, True):
        model, name = cm.load_profile_for_hardware(T4, strict=strict)
        assert model is not None and name.startswith("profile_sm_75_remote_t4_step_")


def test_colab_instructions_name_only_measured_profiles(tmp_path, monkeypatch):
    monkeypatch.setattr(cm, "USER_PROFILES_DIR", tmp_path)
    runner = ColabServingRunner()
    assert runner.get_colab_instructions("T4")["cost_profile"].startswith("profile_sm_75_remote_t4_step_")
    assert runner.get_colab_instructions("L4")["cost_profile"] is None
    assert runner.get_colab_instructions("H100")["cost_profile"] is None


# --- no draft-tree research code and no analytical cost formula (prod-final-cleanup design §7.5) -------------

import importlib

REMOVED_MODULES = ("src.flexsds.core.controller", "src.flexsds.core.tree_topology",
                   "src.proposer.tree_adaptive", "src.proposer.cost_model")


@pytest.mark.parametrize("module", REMOVED_MODULES)
def test_draft_tree_and_l4_cost_modules_are_removed(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_packages_export_no_tree_or_formula_names():
    import src.flexsds.core as core
    import src.proposer as proposer
    assert not {"TreeTopology", "CANONICAL_TOPOLOGIES", "get_tree_topology",
                "list_available_topologies", "SolverResult"} & set(core.__all__)
    assert not {"TreeAdaptiveController", "TreeAdaptiveDecision", "HardwareCostModel"} & set(proposer.__all__)


def test_cost_model_keeps_only_measured_tables():
    model = cm.FlexCostModel.from_json({
        "cost_matrix_ms": {"k0_b1": 20.0, "k3_b1": 47.8, "topo_T4_b1": 30.0},
        "forward_costs_median_ms": {"target_c_t": {"1": 18.0}, "draft_c_d": {"1": 3.0}},
    })
    assert model.matrix == {(0, 1): 20.0, (3, 1): 47.8}
    assert (model.forward_target, model.forward_draft) == ({1: 18.0}, {1: 3.0})
    for name in ("get_forward_costs", "get_step_cost", "evaluate_speedup", "solve_alpha_star",
                 "select_optimal_topology", "calculate_alpha_star", "estimate_expected_tokens",
                 "select_optimal_budget"):
        assert not hasattr(model, name), name
