"""FlexSDS Core module."""
try:
    from flexsds.core.cost_model import (
        FlexCostModel,
        load_profile_for_hardware,
        save_hardware_profile,
        run_hardware_micro_benchmark,
        USER_PROFILES_DIR,
    )
except ModuleNotFoundError:
    from src.flexsds.core.cost_model import (
        FlexCostModel,
        load_profile_for_hardware,
        save_hardware_profile,
        run_hardware_micro_benchmark,
        USER_PROFILES_DIR,
    )

__all__ = [
    "FlexCostModel",
    "load_profile_for_hardware",
    "save_hardware_profile",
    "run_hardware_micro_benchmark",
    "USER_PROFILES_DIR",
]
