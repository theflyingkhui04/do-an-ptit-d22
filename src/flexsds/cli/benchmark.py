"""FlexSDS CLI entrypoint and wizard flow for multi-GPU 3-node 3-lane benchmarks."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import subprocess
from typing import Any

try:
    from flexsds.cli.output import print_output as print
    from flexsds.core.hardware import MODAL_GPU_CHOICES, get_modal_gpu_spec
except ModuleNotFoundError:
    from src.flexsds.cli.output import print_output as print
    from src.flexsds.core.hardware import MODAL_GPU_CHOICES, get_modal_gpu_spec

from experiments import run_benchmark_campaign as camp


def _default_campaign_id(mode: str, *, preview: bool) -> str:
    if preview:
        return f"flexsds-bench-{mode}-preview"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"flexsds-bench-{mode}-{ts}"


def _campaign_calls(campaign_id: str) -> dict[str, str]:
    """GPU -> Modal call id recorded for one campaign (empty when nothing was submitted)."""
    record = camp.load_plan(campaign_id)
    return camp._load_calls(record, camp.PLAN_ROOT)


def run_benchmark_command(args: Any) -> int:
    """Execute `flexsds benchmark` subcommand actions safely."""
    action = getattr(args, "bench_action", None) or "plan"
    dry_run = bool(getattr(args, "dry_run", False))

    if dry_run:
        if action == "stop":
            campaign_id = getattr(args, "campaign_id", None)
            if campaign_id:
                calls = _campaign_calls(campaign_id)
                print(f"Dry-run: would cancel the Modal call(s) of campaign {campaign_id} "
                      f"({', '.join(f'{gpu} {call}' for gpu, call in calls.items()) or 'none recorded'}); "
                      "no Modal call was made.")
            else:
                print("Dry-run: would stop Modal benchmark app (flexsds-benchmark) and every campaign on it; "
                      "no Modal call was made.")
            return 0
        if action in ("status", "validate", "aggregate"):
            print(f"--dry-run is not supported with 'flexsds benchmark {action}'.")
            return 2
        action = "plan"

    if action == "stop":
        from experiments import modal_benchmark_runner as runner

        campaign_id = getattr(args, "campaign_id", None)
        try:
            if campaign_id:
                # One deployed app serves every campaign: cancel only this campaign's GPU calls.
                calls = _campaign_calls(campaign_id)
                for call_id in calls.values():
                    runner.cancel_call(call_id)
                runner.release_locks(campaign_id)
            else:
                runner.stop_app()
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
            print(f"Benchmark stop failed: {exc}")
            return 1
        if campaign_id:
            print(f"Cancelled {len(calls)} Modal call(s) of campaign {campaign_id}; other campaigns keep running.")
        else:
            print("Stopped Modal benchmark app (flexsds-benchmark) and every campaign on it.")
        return 0

    if action in ("status", "validate", "aggregate"):
        campaign_id = getattr(args, "campaign_id", None)
        if not campaign_id:
            print(f"--campaign-id is required for 'flexsds benchmark {action}'.")
            return 2
        try:
            record = camp.load_plan(campaign_id)
            if action == "status":
                for line in camp.format_campaign_status(record):
                    print(line)
            elif action == "validate":
                cells = camp.validate_campaign(record)
                print(f"VALID: {len(cells)} cells, {len(cells) * camp.REPEATS * camp.NUM_REQUESTS} measured requests")
            else:
                rows_from = getattr(args, "replace_rows_from", None)
                camp.aggregate(record, replace_rows_from=camp.load_plan(rows_from) if rows_from else None)
                print(f"Aggregated campaign {campaign_id}{f' with rows from {rows_from}' if rows_from else ''} successfully.")
            return 0
        except KeyboardInterrupt:
            print("Benchmark operation interrupted.")
            return 130
        except (FileNotFoundError, RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"Benchmark {action} failed: {exc}")
            return 1

    mode = getattr(args, "mode", "full")
    campaign_id = getattr(args, "campaign_id", None) or _default_campaign_id(mode, preview=(action == "plan"))
    try:
        sha = getattr(args, "execution_sha", None) or camp.resolve_git_head()
    except Exception:
        sha = "0" * 40

    try:
        record = camp.plan(
            campaign_id,
            sha,
            mode=mode,
            gpus=getattr(args, "gpus", "all"),
            workloads=getattr(args, "workloads", "all"),
            lanes_list=getattr(args, "lanes", "all"),
            target_model=getattr(args, "target", camp.DEFAULT_TARGET_MODEL),
            draft_model=getattr(args, "draft", camp.DEFAULT_DRAFT_MODEL),
            draft_method=getattr(args, "draft_method", camp.DEFAULT_DRAFT_METHOD),
            static_k=getattr(args, "static_k", camp.DEFAULT_STATIC_K),
            adaptive_max_k=getattr(args, "adaptive_max_k", camp.DEFAULT_ADAPTIVE_MAX_K),
            profile_dir=getattr(args, "profile_dir", None),
            concurrencies=getattr(args, "concurrencies", None),
        )
    except ValueError as exc:
        print(f"Invalid benchmark configuration: {exc}")
        return 2

    if action == "plan":
        if getattr(args, "json_output", False):
            print(json.dumps(record, indent=2, ensure_ascii=False))
        else:
            print("\n" + camp.format_plan_overview(record) + "\n")
        return 0

    print("\n" + camp.format_plan_overview(record) + "\n")
    if getattr(args, "allow_uncommitted", False):
        from experiments import modal_benchmark_runner as runner

        record["allow_uncommitted"] = True
        record["source_digest"] = runner.committed_bench_source(allow_uncommitted=True)[1]
        print(f"Uncommitted source: recording digest {record['source_digest'][:16]}... instead of a clean commit.")
    if not getattr(args, "yes", False):
        answer = input("Start this benchmark on Modal and spend the estimated GPU cost? [y/N]: ").strip().lower()
        if answer not in ("y", "yes"):
            print("Benchmark not started.")
            return 1
    try:
        camp.drive(
            record,
            retry_failed=bool(getattr(args, "retry_failed", False)),
            profile_dir=getattr(args, "profile_dir", None),
            auto_calibrate=bool(getattr(args, "auto_calibrate", False)),
            calibrate_mode=getattr(args, "calibrate_mode", "fast"),
        )
        print(f"\nBenchmark run complete for campaign {campaign_id}.")
        print(f"Next: flexsds benchmark aggregate --campaign-id {campaign_id}")
        return 0
    except KeyboardInterrupt:
        print("Benchmark interrupted; completed cells and remote Modal calls are preserved.")
        return 130
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Benchmark run failed: {exc}")
        return 1


def _prompt_static_k(wizard: Any, default: int = camp.DEFAULT_STATIC_K) -> int:
    while True:
        val = wizard.prompt_positive_int("Static K (1..8):", default)
        if 1 <= val <= 8:
            return val
        print("Static K must be between 1 and 8.")


def run_benchmark_wizard() -> dict[str, Any]:
    """Interactive multi-GPU 3-node 3-lane benchmark flow (entered via Measure -> Measure now)."""
    try:
        from flexsds.cli import wizard
    except ModuleNotFoundError:
        from src.flexsds.cli import wizard

    mode_choice = wizard.prompt_choice(
        "Benchmark mode:",
        [
            "Full benchmark (concurrency 1, 2, 4, 8, 16, 32 — 216 cells)",
            "Fast benchmark (concurrency 1, 8, 32 — 108 cells)",
        ],
        default_idx=0,
    )
    mode = "fast" if mode_choice.startswith("Fast benchmark") else "full"

    hw_choice = wizard.prompt_choice(
        "Benchmark hardware:",
        ["All 4 Modal GPUs (T4, A10, L40S, A100)", *MODAL_GPU_CHOICES],
        default_idx=0,
    )
    gpus: tuple[str, ...] = (
        camp.BENCHMARK_GPUS
        if hw_choice.startswith("All 4 Modal GPUs")
        else (get_modal_gpu_spec(hw_choice).name,)
    )

    model_choice = wizard.prompt_choice(
        "Model pair:",
        [
            "Default: Qwen2.5-7B-AWQ + EAGLE-3.1",
            "Custom Hugging Face model",
        ],
        default_idx=0,
    )
    target_model = camp.DEFAULT_TARGET_MODEL
    draft_model = camp.DEFAULT_DRAFT_MODEL
    draft_method = camp.DEFAULT_DRAFT_METHOD
    static_k = camp.DEFAULT_STATIC_K
    if model_choice.startswith("Custom"):
        target_model = wizard.prompt_string("Target model ID or path:", target_model)
        draft_model = wizard.prompt_string("Draft speculator ID or path:", draft_model)
        draft_method = wizard.prompt_choice("Draft method:", ["eagle3", "eagle", "draft_model"], default_idx=0)
        static_k = _prompt_static_k(wizard, static_k)

    try:
        sha = camp.resolve_git_head()
    except Exception:
        sha = "0" * 40
    campaign_id = _default_campaign_id(mode, preview=False)
    record = camp.plan(
        campaign_id,
        sha,
        mode=mode,
        gpus=gpus,
        workloads=camp.BENCHMARK_WORKLOADS,
        lanes_list=camp.BENCHMARK_LANES,
        target_model=target_model,
        draft_model=draft_model,
        draft_method=draft_method,
        static_k=static_k,
    )
    print("\n" + camp.format_plan_overview(record) + "\n")

    missing = [g for g, info in record["profile_readiness"].items() if info["status"] != "ready"]
    actions = ["Preview plan (dry-run)", "Run benchmark now"]
    if missing:
        actions.append("Auto-calibrate missing GPUs & run")
    actions.append("Back")

    selected_action = wizard.prompt_choice("Benchmark action:", actions, default_idx=0)
    if selected_action == "Back":
        return {"action": "profile", "back": True}
    if selected_action.startswith("Preview plan"):
        return {
            "action": "benchmark",
            "mode": mode,
            "gpus": list(gpus),
            "total_cells": record["total_cells"],
            "dry_run": True,
            "back": True,
        }

    auto_calibrate = selected_action.startswith("Auto-calibrate")
    calibrate_mode = "fast"
    if auto_calibrate:
        calibrate_mode = wizard.prompt_measurement_mode()

    try:
        camp.drive(record, auto_calibrate=auto_calibrate, calibrate_mode=calibrate_mode, wait=False)
    except KeyboardInterrupt:
        print("Benchmark cancelled.")
        return {"action": "abort", "exit_code": 130}
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Benchmark failed: {exc}")
        return {"action": "abort", "exit_code": 1}

    print(f"\nSubmitted to Modal. You can close this terminal; campaign ID: {campaign_id}")
    print(f"Progress: flexsds benchmark status --campaign-id {campaign_id}")
    print(f"When every GPU is done: flexsds benchmark aggregate --campaign-id {campaign_id}")
    return {
        "action": "benchmark",
        "campaign_id": campaign_id,
        "mode": mode,
        "gpus": list(gpus),
        "total_cells": record["total_cells"],
        "dry_run": False,
    }
