"""Measured step-cost profiles for FlexSDS: loading, validation and calibration."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

try:
    from flexsds.core.hardware import HardwareInfo
except ModuleNotFoundError:
    from src.flexsds.core.hardware import HardwareInfo

logger = logging.getLogger(__name__)
PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"
USER_PROFILES_DIR = Path.home() / ".flexsds" / "profiles"


class FlexCostModel:
    """A measured step-cost profile: the matrix C(k, B) in ms and the forward-pass tables stored with it.

    It only holds measured numbers; nothing here estimates a cost. A GPU without a measured profile is
    refused and pointed at `flexsds profile --measure`.
    """

    def __init__(
        self,
        cost_matrix: Optional[Dict[Tuple[int, int], float]] = None,
        forward_target: Optional[Dict[int, float]] = None,
        forward_draft: Optional[Dict[int, float]] = None,
        metadata: Optional[dict] = None,
    ):
        self.matrix: Dict[Tuple[int, int], float] = dict(cost_matrix) if cost_matrix else {}
        self.forward_target: Dict[int, float] = forward_target or {}
        self.forward_draft: Dict[int, float] = forward_draft or {}
        self.metadata: Dict[str, Any] = metadata or {}

    @classmethod
    def from_json(cls, path_or_dict: Union[str, Path, dict]) -> FlexCostModel:
        """Loads cost model from a profile JSON file."""
        if isinstance(path_or_dict, (str, Path)):
            with open(path_or_dict, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = path_or_dict

        matrix: Dict[Tuple[int, int], float] = {}
        for key_str, val in data.get("cost_matrix_ms", {}).items():
            parts = key_str.split("_")
            # k{k}_b{b}: one engine step with K draft tokens at batch size B
            if len(parts) == 2 and parts[0].startswith("k") and parts[1].startswith("b"):
                matrix[(int(parts[0][1:]), int(parts[1][1:]))] = float(val)

        c_target: Dict[int, float] = {}
        f_costs = data.get("forward_costs_median_ms", {})
        for b_str, val in f_costs.get("target_c_t", {}).items():
            c_target[int(b_str)] = float(val)
        if not c_target and "forward_target" in data:
            for b_str, val in data["forward_target"].items():
                c_target[int(b_str)] = float(val)

        c_draft: Dict[int, float] = {}
        for b_str, val in f_costs.get("draft_c_d", {}).items():
            c_draft[int(b_str)] = float(val)
        if not c_draft and "forward_draft" in data:
            for b_str, val in data["forward_draft"].items():
                c_draft[int(b_str)] = float(val)

        return cls(
            cost_matrix=matrix,
            forward_target=c_target,
            forward_draft=c_draft,
            metadata=data.get("metadata", {}),
        )


def save_hardware_profile(
    profile_data: dict,
    sm_architecture: str,
    device_name: str = "",
    target_dir: Optional[Path] = None,
) -> Path:
    """Saves a newly calibrated hardware latency profile to disk."""
    save_dir = target_dir or USER_PROFILES_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    slug = (
        device_name.lower().replace(" ", "_").replace("-", "_")
        if device_name
        else sm_architecture
    )
    filename = f"profile_{sm_architecture}_{slug}.json" if device_name else f"profile_{sm_architecture}.json"
    file_path = save_dir / filename
    import os
    import tempfile
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=save_dir, delete=False, encoding='utf-8') as f:
            temporary = Path(f.name)
            json.dump(profile_data, f, indent=2, allow_nan=False)
        os.replace(temporary, file_path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()
    return file_path


def resolve_profile_path(name: str) -> Path:
    for directory in (USER_PROFILES_DIR, PROFILES_DIR):
        path = directory / name
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Profile artifact missing: {name}")


def inspect_cost_matrix_monotonicity(cost_matrix_ms: Dict[str, float]) -> List[Dict[str, Any]]:
    """Inspect scalar k{k}_b{b} cost matrix for non-monotonic cells without mutating data."""
    by_batch: Dict[int, Dict[int, float]] = {}
    for key_str, raw_val in cost_matrix_ms.items():
        parts = key_str.split("_")
        if len(parts) == 2 and parts[0].startswith("k") and parts[1].startswith("b"):
            try:
                k_val = int(parts[0][1:])
                b_val = int(parts[1][1:])
            except ValueError:
                continue
            by_batch.setdefault(b_val, {})[k_val] = float(raw_val)

    anomalies: List[Dict[str, Any]] = []
    for batch in sorted(by_batch):
        entries = by_batch[batch]
        baseline_k0 = entries.get(0)
        prev_k: Optional[int] = None
        prev_cost: Optional[float] = None
        for k_val in sorted(entries):
            cost = entries[k_val]
            below_k0 = bool(k_val > 0 and baseline_k0 is not None and cost < baseline_k0)
            below_prev_k = bool(prev_cost is not None and cost < prev_cost)
            if below_k0 or below_prev_k:
                anomalies.append(
                    {
                        "batch": batch,
                        "k": k_val,
                        "cost_ms": cost,
                        "baseline_k0_ms": baseline_k0,
                        "prev_k": prev_k,
                        "prev_cost_ms": prev_cost,
                        "below_k0": below_k0,
                        "below_prev_k": below_prev_k,
                    }
                )
            prev_k = k_val
            prev_cost = cost
    return anomalies


def validate_measured_profile(data, hardware=None, target_model=None, draft_model=None):
    """Reproduce scalar matrix from preserved worker samples, not a measured label."""
    from flexsds.core.calibration import build_profile, SCHEMA
    meta = data.get('metadata', {})
    if meta.get('schema') != SCHEMA or meta.get('measurement_status') != 'measured':
        raise ValueError('Profile lacks verified empirical evidence; recalibrate')
    evidence = data.get('evidence', {})
    config = evidence.get('config', {})
    try:
        rebuilt = build_profile(config, evidence['groups'], data['grid']['batches'])
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('Malformed calibration evidence') from exc
    for field in ('cost_matrix_ms', 'models', 'draft_method', 'grid'):
        if data.get(field) != rebuilt[field]:
            raise ValueError(f'Profile {field} differs from worker evidence')
    for field in ('raw_sha256', 'device', 'sm_architecture', 'cost_semantics', 'vllm_version'):
        if meta.get(field) != rebuilt['metadata'][field]:
            raise ValueError(f'Profile {field} identity mismatch')
    if hardware and meta['sm_architecture'] != hardware.sm_architecture:
        raise ValueError('Profile GPU architecture mismatch')
    if hardware and hardware.is_cuda_available:
        from flexsds.core.hardware import matches_gpu_label
        expected_label = getattr(hardware, "gpu_match_label", None) or hardware.device_name.removeprefix("Remote ")
        if not matches_gpu_label(expected_label, meta['device']):
            raise ValueError('Profile GPU model mismatch')
    if target_model and data['models']['target'] != target_model:
        raise ValueError('Profile target model mismatch')
    if draft_model and data['models']['draft'] != draft_model:
        raise ValueError('Profile draft model mismatch')
    return data


COMPONENT_SCHEMA = "flexsds-component-v2"  # calibration output format only; converted, never used at runtime
STEP_SCHEMA = "flexsds-step-v1"
MEASURED_SCHEMAS = (STEP_SCHEMA,)  # the only runtime profile format (design §15)
COMPONENT_HINT = ("Component calibration profiles are no longer runtime profiles; "
                  "convert this file in the `flexsds` menu: Measure & available profile GPU > Import hardware profile")


def _check_identity(meta, models, hardware, target_model, draft_model):
    if hardware and meta['sm_architecture'] != hardware.sm_architecture:
        raise ValueError('Profile GPU architecture mismatch')
    if hardware and hardware.is_cuda_available:
        from flexsds.core.hardware import matches_gpu_label
        expected_label = getattr(hardware, "gpu_match_label", None) or hardware.device_name.removeprefix("Remote ")
        if not matches_gpu_label(expected_label, meta['device']):
            raise ValueError('Profile GPU model mismatch')
    if target_model and models['target'] != target_model:
        raise ValueError('Profile target model mismatch')
    if draft_model and models['draft'] != draft_model:
        raise ValueError('Profile draft model mismatch')


def validate_step_profile(data, hardware=None, target_model=None, draft_model=None):
    """Rebuild the engine-step matrix from the preserved telemetry cells (openspec r6-step-cost-profile)."""
    from flexsds.core.step_profile import BATCHES, BUDGETS, STEP_SEMANTICS, build_step_matrix, evidence_digest
    meta = data.get('metadata', {})
    status = meta.get('measurement_status')
    if meta.get('schema') != STEP_SCHEMA or status not in ('measured', 'bootstrap'):
        raise ValueError('Profile lacks verified empirical evidence; recalibrate')
    if meta.get('cost_semantics') != STEP_SEMANTICS or not meta.get('device') or not meta.get('sm_architecture'):
        raise ValueError('Step profile identity incomplete')
    if data.get('grid') != {"batches": list(BATCHES), "candidate_budgets": list(BUDGETS)}:
        raise ValueError('Step profile grid differs from the step-profile grid')
    evidence = data.get('evidence', {})
    try:
        matrix, fills = build_step_matrix(evidence['cells'], evidence['component_matrix'])
        digest = evidence_digest(evidence)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Malformed step-profile evidence') from exc
    if data.get('cost_matrix_ms') != matrix or evidence.get('fills') != fills:
        raise ValueError('Profile cost_matrix_ms differs from telemetry evidence')
    if status == 'bootstrap' and (evidence.get('cells') or 'component_evidence' not in evidence):
        raise ValueError('Bootstrap profile must come from a component calibration only')
    if 'component_evidence' in evidence:
        # The component matrix behind estimated cells is reproduced from the raw calibration samples.
        from flexsds.core.calibration import build_profile
        raw = evidence['component_evidence']
        try:
            rebuilt = build_profile(raw['config'], raw['groups'], evidence['component_grid']['batches'])
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError('Malformed component calibration evidence') from exc
        if rebuilt['cost_matrix_ms'] != evidence['component_matrix'] or rebuilt['models'] != data.get('models'):
            raise ValueError('Component calibration evidence differs from the profile')
        if rebuilt['metadata']['device'] != meta.get('device'):
            raise ValueError('Component calibration device mismatch')
    if meta.get('raw_sha256') != digest:
        raise ValueError('Profile raw_sha256 identity mismatch')
    if not isinstance(data.get('models'), dict) or 'target' not in data['models'] or 'draft' not in data['models']:
        raise ValueError('Step profile models missing')
    _check_identity(meta, data['models'], hardware, target_model, draft_model)
    return data


def validate_profile(data, hardware=None, target_model=None, draft_model=None):
    """Validate a measured profile of either schema (component calibration or engine-step telemetry)."""
    schema = (data.get('metadata') or {}).get('schema') if isinstance(data, dict) else None
    if schema == STEP_SCHEMA:
        return validate_step_profile(data, hardware, target_model, draft_model)
    if schema == COMPONENT_SCHEMA:
        raise ValueError(COMPONENT_HINT)
    raise ValueError('Profile lacks verified empirical evidence; recalibrate')


def _is_component_file(path: Path) -> bool:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("metadata", {}).get("schema") == COMPONENT_SCHEMA
    except (OSError, ValueError, AttributeError):
        return False


def _measured_for_card(path: Path, hw_info: HardwareInfo) -> bool:
    """False for a measured (component or step) profile recorded on a different GPU model."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8")).get("metadata", {})
    except (OSError, ValueError):
        return False
    if meta.get("schema") not in MEASURED_SCHEMAS or not meta.get("device"):
        return True
    from flexsds.core.hardware import matches_gpu_label
    label = getattr(hw_info, "gpu_match_label", None) or hw_info.device_name.removeprefix("Remote ")
    return matches_gpu_label(label, meta["device"])


def load_profile_for_hardware(
    hw_info: Optional[HardwareInfo] = None,
    custom_profile_path: Optional[Union[str, Path]] = None,
    strict: bool = False,
    target_model: Optional[str] = None,
    draft_model: Optional[str] = None,
) -> Tuple[Optional[FlexCostModel], str]:
    """Loads hardware cost profile using a hierarchical resolution strategy.

    Resolution order:
    1. Explicit custom profile path.
    2. User profile repository (~/.flexsds/profiles/).
    3. Packaged measured profiles of this exact card.

    Nothing else: with no measured profile the result is (None, "") whatever ``strict`` is, so callers refuse to
    serve until the GPU is calibrated (`flexsds profile --measure`). ``strict`` only decides whether a
    malformed user/custom profile raises (non-strict) or is skipped (strict).
    """
    sm_arch = hw_info.sm_architecture if hw_info else "sm_89"
    if strict and sm_arch == "cpu":
        return None, ""

    def load_checked(path: Path) -> Tuple[FlexCostModel, str]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if strict and data.get("metadata", {}).get("schema") in MEASURED_SCHEMAS:
            validate_profile(data, hw_info, target_model, draft_model)
        elif strict:
            raise ValueError("Profile has no verified worker measurements; recalibrate with `flexsds profile --measure`")
        if sm_arch == "sm_80" and data.get("metadata", {}).get("schema") not in MEASURED_SCHEMAS:
            meta = data.get("metadata", {})
            matrix = data.get("cost_matrix_ms", {})

            expected = {
                f"k{k}_b{b}"
                for k in range(5)
                for b in (1, 2, 4, 8, 16, 32)
            }

            if (
                meta.get("sm_architecture") != "sm_80"
                or meta.get("scalar_only") is not True
                or meta.get("measurement_status") != "measured"
                or set(matrix) != expected
                or any(
                    type(v) not in (int, float)
                    or not math.isfinite(v)
                    or v <= 0
                    for v in matrix.values()
                )
            ):
                raise ValueError("Malformed/unmeasured A100 scalar profile")

        return FlexCostModel.from_json(path), path.name

    # Tier 1: explicit custom profile.
    if custom_profile_path:
        custom_p = Path(custom_profile_path)
        if custom_p.exists():
            return load_checked(custom_p)

    # Tier 2: user profile store.
    if USER_PROFILES_DIR.exists():
        user_direct = USER_PROFILES_DIR / f"profile_{sm_arch}.json"
        if user_direct.exists() and _is_component_file(user_direct):
            logger.warning("Skipping %s: %s", user_direct, COMPONENT_HINT)
        elif user_direct.exists():
            try:
                return load_checked(user_direct)
            except ValueError:
                if not strict:
                    raise

        matches = sorted(USER_PROFILES_DIR.glob(f"profile_{sm_arch}*.json"),
                         key=lambda path: (path.stem.endswith("_fast"), path.name))
        for match in matches:
            if match == user_direct:
                continue
            if _is_component_file(match):
                logger.warning("Skipping %s: %s", match, COMPONENT_HINT)
                continue
            try:
                return load_checked(match)
            except ValueError:
                if not strict:
                    raise

    # A100 (sm_80) uses its packaged measured profile like every card; nothing is substituted for it.
    if sm_arch == "sm_80":
        for path in sorted(PROFILES_DIR.glob("profile_sm*80*.json")):
            try:
                return load_checked(path)
            except ValueError:
                continue
        return None, ""

    # Packaged measured artifacts use the same evidence checks as user profiles. An architecture is shared
    # by several cards (sm_89: L4, RTX 40xx, L40S), so a measured profile of another card is skipped.
    for path in sorted(PROFILES_DIR.glob(f"profile_{sm_arch}*.json")):
        if hw_info is not None and not _measured_for_card(path, hw_info):
            continue
        try:
            return load_checked(path)
        except ValueError:
            continue

    # No measured profile for this GPU: FlexSDS neither guesses costs nor borrows another card's profile.
    return None, ""


def run_hardware_micro_benchmark(
    hw_info: HardwareInfo,
    target_model: str = "Qwen/Qwen2.5-7B-Instruct-AWQ",
    draft_model: str = "duckhoi/qwen2.5-7b-eagle3.1-speculator",
    batch_sizes: Optional[List[int]] = None,
    target_dir: Optional[Path] = None,
    backend: str = "local",
    measurement_mode: str = "full",
    gpu_memory_utilization: Optional[float] = None,
) -> Tuple[FlexCostModel, Path]:
    """Measure actual vLLM worker components; never substitute analytical costs.

    Remote hardware must be dispatched explicitly with backend='modal'.
    """
    from flexsds.core.calibration import BATCHES, KS, build_profile, run_local_group
    from flexsds.core.compatibility import check_compatibility
    from flexsds.core.calibration import measurement_settings
    measurement_settings({'measurement_mode': measurement_mode})
    batches = BATCHES if batch_sizes is None else sorted(set(batch_sizes))
    if not batches or any(type(b) is not int or b not in BATCHES for b in batches):
        raise ValueError("Invalid calibration batch grid")
    if backend == "local" and hw_info.device_name.startswith("Remote "):
        raise ValueError("Remote GPU calibration requires backend='modal'")
    if backend == "local" and not hw_info.is_cuda_available:
        raise RuntimeError("Calibration requires a real CUDA GPU; use --backend modal --gpu A10")
    report = check_compatibility(target_model, draft_model, hw_info.free_vram_mb)
    if report.draft_method == "unsupported" or not report.is_compatible:
        raise ValueError("Calibration blocked: " + "; ".join(report.blocking_reasons))
    config = dict(target_model=target_model, draft_model=draft_model,
                  draft_method=report.draft_method, sm_architecture=hw_info.sm_architecture,
                  measurement_mode=measurement_mode)
    if gpu_memory_utilization is not None:  # only when overridden, so default evidence keeps its shape
        config['gpu_memory_utilization'] = float(gpu_memory_utilization)
    for key in ('target_revision', 'draft_revision'):
        revision = getattr(report, key, None)
        if revision and revision != 'local':
            config[key] = revision
    if backend == "modal":
        from flexsds.server.modal_runner import ModalServingRunner
        from flexsds.server.modal_calibration import calibrate
        if not ModalServingRunner().check_credentials():
            raise RuntimeError("Modal credentials missing; run flexsds auth login --provider modal")
        config['target_gpu'] = hw_info.device_name.removeprefix('Remote ')
        groups = calibrate(config, batches)
    elif backend == "local":
        groups = [run_local_group(config, k, batches) for k in KS]
    else:
        raise ValueError("Calibration supports local CUDA or Modal, not Colab guidance")
    from flexsds.core.step_profile import make_bootstrap_profile
    data = make_bootstrap_profile(build_profile(config, groups, batches))  # component data -> bootstrap step profile
    import hashlib
    identity = hashlib.sha256(json.dumps(data['models'], sort_keys=True).encode()).hexdigest()[:12]
    saved_path = save_hardware_profile(data, hw_info.sm_architecture,
                                       f"{hw_info.device_name}_{identity}_{measurement_mode}", target_dir)
    return FlexCostModel.from_json(saved_path), saved_path
