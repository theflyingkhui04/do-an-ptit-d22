"""Interactive serving wizard for FlexSDS with arrow-key navigation."""
from __future__ import annotations

import json
import os
import sys
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import termios
    import tty
    HAS_TERMIOS = True
except ImportError:
    HAS_TERMIOS = False

try:
    import msvcrt
    HAS_MSVCRT = True
except ImportError:
    HAS_MSVCRT = False

try:
    from flexsds import __version__
    from flexsds.cli.output import print_output as print
    from flexsds.core.hardware import (
        DEFAULT_MODAL_GPU,
        DEFAULT_MODAL_GPU_INDEX,
        MODAL_GPU_CHOICES,
        MODAL_GPU_SPECS,
        HardwareInfo,
        build_remote_hardware_info,
        detect_hardware,
        get_modal_gpu_spec,
        modal_gpu_footer,
    )
    from flexsds.core.compatibility import (
        evaluate_serving_preflight,
        ServingBlockedError,
    )
    from flexsds.core.cost_model import (
        load_profile_for_hardware,
        resolve_profile_path,
        run_hardware_micro_benchmark,
    )
    from flexsds.server.local_runner import LocalServingRunner, finish_launch
    from flexsds.server.colab_runner import ColabServingRunner
    from flexsds.server.modal_runner import ModalServingRunner
except ModuleNotFoundError:
    from src.flexsds import __version__
    from src.flexsds.cli.output import print_output as print
    from src.flexsds.core.hardware import (
        DEFAULT_MODAL_GPU,
        DEFAULT_MODAL_GPU_INDEX,
        MODAL_GPU_CHOICES,
        MODAL_GPU_SPECS,
        HardwareInfo,
        build_remote_hardware_info,
        detect_hardware,
        get_modal_gpu_spec,
        modal_gpu_footer,
    )
    from src.flexsds.core.compatibility import (
        evaluate_serving_preflight,
        ServingBlockedError,
    )
    from src.flexsds.core.cost_model import (
        load_profile_for_hardware,
        resolve_profile_path,
        run_hardware_micro_benchmark,
    )
    from src.flexsds.server.local_runner import LocalServingRunner, finish_launch
    from src.flexsds.server.colab_runner import ColabServingRunner
    from src.flexsds.server.modal_runner import ModalServingRunner


PLATFORM_CHOICES = [
    "Modal.com (Cloud Serverless GPU)",
    "Google Colab (Free GPU T4/L4)",
    "Local vLLM (Self-hosted GPU)",
]


def strip_ansi(s: str) -> str:
    """Removes ANSI escape codes to calculate visible string length."""
    import re
    return re.sub(r"\033\[[0-9;]*m", "", s)


def render_box(title: str, items: list[tuple[str, str, str]], min_width: int = 56) -> str:
    """Renders a self-adjusting border box with perfectly aligned borders.

    items: list of (label, value, value_ansi_color)
    """
    max_label_w = max(len(strip_ansi(label)) for label, _, _ in items) if items else 12
    label_w = max(max_label_w, 14)

    max_content_w = len(title) + 6
    for label, val, _ in items:
        line_w = label_w + len(strip_ansi(val)) + 5
        if line_w > max_content_w:
            max_content_w = line_w

    inner_w = max(max_content_w, min_width)

    title_strip = strip_ansi(title)
    top_left = "─── "
    remaining = inner_w - len(top_left) - len(title_strip) - 1
    top_right = "─" * max(2, remaining)
    actual_inner = len(top_left) + len(title_strip) + 1 + len(top_right)

    top = f"\033[90m┌{top_left}\033[1;37m{title_strip}\033[0m\033[90m {top_right}┐\033[0m"
    bottom = "\033[90m└" + "─" * actual_inner + "┘\033[0m"

    lines = [top]
    for label, val, color in items:
        clean_label = strip_ansi(label)
        clean_val = strip_ansi(val)
        prefix = f" {clean_label:<{label_w}} : "
        used = len(prefix) + len(clean_val)
        pad = " " * max(1, actual_inner - used)
        row = f"\033[90m│\033[0m{prefix}{color}{clean_val}\033[0m{pad}\033[90m│\033[0m"
        lines.append(row)

    lines.append(bottom)
    return "\n".join(lines)


def _get_key_stroke() -> str:
    """Reads a single key stroke across Linux/macOS and Windows."""
    if HAS_MSVCRT:
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ch2 = msvcrt.getwch()
            if ch2 == "H":
                return "up"
            elif ch2 == "P":
                return "down"
            return "other"
        elif ch in ("\r", "\n", " "):
            return "enter"
        elif ch == "\x03":
            return "ctrl_c"
        elif ch.isdigit():
            return f"digit:{ch}"
        elif ch in ("k", "K"):
            return "up"
        elif ch in ("j", "J"):
            return "down"
        return "other"

    if HAS_TERMIOS:
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                ch2 = sys.stdin.read(1)
                if ch2 == "[":
                    ch3 = sys.stdin.read(1)
                    if ch3 == "A":
                        return "up"
                    elif ch3 == "B":
                        return "down"
                return "other"
            elif ch in ("\r", "\n", " "):
                return "enter"
            elif ch == "\x03":
                return "ctrl_c"
            elif ch.isdigit():
                return f"digit:{ch}"
            elif ch in ("k", "K"):
                return "up"
            elif ch in ("j", "J"):
                return "down"
            return "other"
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    return "fallback"



CHOICE_HELP = {
    'Watch log': 'View live server logs. Copy the chat command into another terminal; Ctrl+O closes the log viewer.',
    'Realtime chat with deployed LLM': 'Send messages to the verified endpoint with streaming responses. /exit returns here.',
    'Export API config JSON (for web demo)': 'Save a secret-free JSON config file to import into the web demo.',
    "Launch serving": "Configure models, check compatibility, and start an inference API.",
    "Detect hardware": "Show local GPU, CUDA availability, and available memory.",
    "Running endpoint": "Browse deployed Modal endpoints, view details, chat, or stop a deployment.",
    "Delete Modal token": "Remove local Modal credentials and disconnect the active Modal profile.",
    "Measure & available profile GPU": "List available profiles, calibrate GPU costs, or run the 3-node multi-GPU benchmark.",
    "GPU cost profile": "Measure worker component latencies (K=0..4, B=1..32) to build an adaptive cost profile.",
    "Multi-GPU benchmark": "Run 3 nodes (W1_V3, W2, W3) x 4 Modal GPUs (T4, A10, L40S, A100) x 3 lanes.",
    "Full benchmark": "All 6 concurrencies (1, 2, 4, 8, 16, 32), 3 warm-up + 5x32 requests/cell (216 cells).",
    "Fast benchmark": "Reduced concurrencies (1, 8, 32), keeping full 3 warm-up + 5x32 requests/cell (108 cells).",
    "All 4 Modal GPUs": "Run across all 4 production Modal GPUs: T4 (16 GB), A10 (24 GB), L40S (48 GB), A100 (80 GB).",
    "Preview plan": "Inspect the benchmark cell matrix and per-GPU profile readiness without Modal calls.",
    "Run benchmark now": "One Modal container per GPU runs every cell (exact card, real concurrency); fails closed if an adaptive GPU profile is missing.",
    "Auto-calibrate missing GPUs": "Calibrate missing GPU profiles on Modal first, then run the benchmark campaign.",
    "Default:": "Use Qwen2.5-7B AWQ with the team's EAGLE-3.1 speculator.",
    "Custom Hugging Face model": "Enter your own target and draft model IDs or local paths.",
    "Modal.com": "Run on a cloud GPU using your Modal account.",
    "Google Colab": "Generate a notebook to upload to Colab (GPU choice does not auto-provision).",
    "Local vLLM": "Run vLLM on this machine; requires a compatible CUDA GPU.",
    "A100 / L4": "Hint only for VRAM estimate; select the actual GPU runtime inside Colab.",
    "Development": "Temporary Modal service; keep this terminal open to keep it running.",
    "Production": "Persistent Modal deployment; continues after the CLI exits.",
    "Calibrate": "Measure model costs on the selected GPU and save a real profile.",
    "Switch to static": "Serve with a fixed draft budget, without adaptive profile decisions.",
    "Abort setup": "Cancel setup without launching a server.",
}

BOOL_HELP = {
    "Enable HardwareAdaptive": (
        "Choose draft budget K from measured costs and acceptance feedback.",
        "Use static speculation without hardware-adaptive budget changes.",
    ),
    "Launch server": ("Start the configured server and verify its endpoint.", "Save configuration without starting a server."),
    "Run server in background": ("Keep the local server running and write logs to a file.", "Stream server logs here; Ctrl-C stops the foreground process."),
    "Configure Modal credentials": ("Save Modal credentials locally for cloud access.", "Skip credential setup; configure Modal before launching."),
    "Open containing folder": ("Open the notebook folder in your file manager.", "Keep the notebook path visible without opening a file manager."),
}


def choice_description(question: str, choice: str) -> str:
    if choice in ("Yes", "No"):
        for prefix, descriptions in BOOL_HELP.items():
            if question.startswith(prefix):
                return descriptions[choice == "No"]
        return "Continue with this setting." if choice == "Yes" else "Skip this setting."
    if question.startswith("Modal GPU"):
        try:
            return modal_gpu_footer(get_modal_gpu_spec(choice))
        except ValueError:
            pass
    if question.startswith("Colab GPU"):
        return "Hint only for VRAM estimate; select the actual GPU runtime inside Google Colab."
    for prefix, description in CHOICE_HELP.items():
        if choice.startswith(prefix):
            return description
    return f"Select {choice}."


def _menu_line(text: str) -> str:
    # Reserve one column: terminal auto-wrap would invalidate cursor movement.
    width = max(1, shutil.get_terminal_size((100, 24)).columns - 1)
    return text if len(text) <= width else text[:max(0, width - 3)] + "." * min(3, width)

def prompt_choice(question: str, choices: list[str], default_idx: int = 0) -> str:
    """Prompt user to select an option using arrow keys and Enter."""
    if not sys.stdin.isatty():
        print(f"\033[32m✔\033[0m \033[1m{question}\033[0m \033[36m{choices[default_idx]}\033[0m")
        return choices[default_idx]

    # If neither termios nor msvcrt is available, use interactive numbered input
    if not HAS_TERMIOS and not HAS_MSVCRT:
        print(f"\n\033[1;37m? {question}\033[0m")
        for i, c in enumerate(choices, 1):
            marker = " (default)" if i - 1 == default_idx else ""
            print(f"  \033[90m{i}.\033[0m {c}{marker}")
        print(f"  Info: {choice_description(question, choices[default_idx])}")
        try:
            raw = input(f"Select [1-{len(choices)}] (default {default_idx + 1}): ").strip()
            if not raw:
                choice = choices[default_idx]
            elif raw.isdigit() and 1 <= int(raw) <= len(choices):
                choice = choices[int(raw) - 1]
            else:
                choice = choices[default_idx]
        except (EOFError, KeyboardInterrupt):
            print("\n")
            sys.exit(0)
        print(f"\033[32m✔\033[0m \033[1m{question}\033[0m \033[36m{choice}\033[0m")
        return choice

    current = default_idx
    n = len(choices)

    print(f"\n\033[1;37m? {question}\033[0m\n", end="")
    print("\033[?25l", end="")  # Hide cursor
    sys.stdout.flush()

    def render(first: bool = False) -> None:
        if not first:
            print(f"\033[{n+1}A", end="")
        for i, choice in enumerate(choices):
            print("\r\033[K", end="")
            if i == current:
                print(f"\033[1;37m{_menu_line('  > ' + choice)}\033[0m\n", end="")
            else:
                print(f"\033[90m{_menu_line('    ' + choice)}\033[0m\n", end="")
        footer = _menu_line("  Info: " + choice_description(question, choices[current]))
        print(f"\r\033[K\033[36m{footer}\033[0m\n", end="")
        sys.stdout.flush()

    render(first=True)

    try:
        while True:
            key = _get_key_stroke()
            if key == "up":
                current = (current - 1) % n
                render()
            elif key == "down":
                current = (current + 1) % n
                render()
            elif key.startswith("digit:"):
                idx = int(key.split(":")[1]) - 1
                if 0 <= idx < n:
                    current = idx
                    render()
                    break
            elif key == "enter":
                break
            elif key == "ctrl_c":
                print("\033[?25h\n", end="")
                sys.exit(0)
    finally:
        print("\033[?25h", end="")  # Show cursor
        sys.stdout.flush()

    # Collapse into clean single confirmed line
    print(f"\033[{n+2}A\r\033[K\033[32m✔\033[0m \033[1m{question}\033[0m \033[36m{choices[current]}\033[0m\n", end="")
    for _ in range(n+1):
        print("\r\033[K\n", end="")
    print(f"\033[{n+1}A", end="")
    sys.stdout.flush()

    return choices[current]


def prompt_string(question: str, default_val: str = "") -> str:
    """Prompt for text input with a default fallback."""
    if not sys.stdin.isatty():
        print(f"\033[32m✔\033[0m \033[1m{question}\033[0m \033[36m{default_val}\033[0m")
        return default_val

    hint = f" \033[90m[{default_val}]\033[0m" if default_val else ""
    sep = " " if question.rstrip().endswith(":") else ": "
    try:
        print(f"\n\033[1;37m? {question}\033[0m{hint}{sep}", end="")
        sys.stdout.flush()
        user_input = sys.stdin.readline().strip()
        val = user_input if user_input else default_val
        print(f"\033[1A\r\033[K\033[32m✔\033[0m \033[1m{question}\033[0m \033[36m{val}\033[0m\n", end="")
        sys.stdout.flush()
        return val
    except (EOFError, KeyboardInterrupt):
        print("\n", end="")
        sys.exit(0)


def prompt_bool(question: str, default_val: bool = True) -> bool:
    """Prompt for Yes/No using arrow-key selection."""
    choices = ["Yes", "No"] if default_val else ["No", "Yes"]
    selected = prompt_choice(question, choices, default_idx=0)
    return selected == "Yes"


def prompt_positive_int(question, default):
    while True:
        value = prompt_string(question, default_val=str(default))
        try:
            number = int(value)
            if number > 0:
                return number
        except ValueError:
            pass
        print("Please enter a positive integer.")


def prompt_measurement_mode():
    choice = prompt_choice("Measurement mode:", ["Fast measure", "Full measure"], default_idx=0)
    return "fast" if choice == "Fast measure" else "full"


def _profile_mode(meta):
    """Where a profile's costs come from: serving telemetry, or the calibration mode (fast/full) of component data."""
    if meta.get("schema") == "flexsds-step-v1" and meta.get("measurement_status") == "measured":
        return "telemetry"
    return str(meta.get("measurement_mode") or "unknown")


def run_profile_wizard(hw_info):
    from flexsds.core.cost_model import PROFILES_DIR, USER_PROFILES_DIR
    import textwrap

    print("\nAvailable GPU profiles:")
    rows = []
    has_legacy = False
    for directory, origin in ((PROFILES_DIR, "bundled"), (USER_PROFILES_DIR, "local")):
        for path in sorted(directory.glob("profile_*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                meta, models = data.get("metadata", {}), data.get("models", {})
                measured = meta.get("schema") == "flexsds-step-v1"
                has_legacy |= not measured
                status = (meta.get("measurement_status", "measured") if measured
                          else "component (run profile import)" if meta.get("schema") == "flexsds-component-v2"
                          else "legacy")
                rows.append([origin, str(meta.get("device", "unknown")),
                             status,
                             _profile_mode(meta),
                             path.name, str(models.get("target", "?")), str(models.get("draft", "?"))])
            except (OSError, ValueError):
                rows.append([origin, "?", "unreadable", "?", path.name, "?", "?"])
    if rows:
        headers = ["Source", "GPU", "Status", "Mode", "Profile", "Target", "Draft"]
        widths = [max(len(row[i]) for row in [headers] + rows) for i in range(len(headers))]
        terminal_width = max(60, shutil.get_terminal_size((120, 24)).columns)
        while sum(widths) + 3 * len(widths) + 1 > terminal_width and max(widths) > 4:
            column = max(range(len(widths)), key=lambda i: widths[i])
            widths[column] -= 1
        border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

        def print_row(row):
            cells = [textwrap.wrap(cell, width=width, replace_whitespace=True) or [""]
                     for cell, width in zip(row, widths)]
            for line in range(max(map(len, cells))):
                print("| " + " | ".join((cell[line] if line < len(cell) else "").ljust(width)
                                         for cell, width in zip(cells, widths)) + " |")

        print(border)
        print_row(headers)
        print(border)
        for row in rows:
            print_row(row)
            print(border)
        if has_legacy:
            print("Legacy profiles require measurement for adaptive serving.")
    else:
        print("  No GPU profiles available.")
    action = prompt_choice("Profile action:", ["Measure now", "Import hardware profile", "Back to main menu"], default_idx=0)
    if action == "Back to main menu":
        return {"action": "profile", "back": True}
    if action == "Import hardware profile":
        return run_profile_import()
    return run_profile_measurement(hw_info)


def run_profile_import():
    from flexsds.core.profile_import import import_profile, read_profile_source
    from flexsds.cli.profile_paste import paste_profile
    import sqlite3
    while True:
        choice = prompt_choice("Import source:", ["Paste JSON (Ctrl+X to save)", "File path or URL", "Back"], default_idx=0)
        if choice == "Back":
            return {"action": "profile", "back": True}
        try:
            if choice.startswith("Paste JSON"):
                text = paste_profile()
                if text is None:
                    continue
            else:
                print("For web links, use a direct/raw JSON URL.")
                source = prompt_string("Hardware profile file path or URL:", "")
                if not source:
                    continue
                from flexsds.cli.spinner import status_spinner
                with status_spinner("Reading hardware profile"):
                    text = read_profile_source(source)
            path, status = import_profile(text)
        except KeyboardInterrupt:
            print("Import cancelled.")
            return {"action": "profile", "back": True}
        except (OSError, EOFError, ValueError, TypeError, KeyError, sqlite3.Error) as exc:
            print(f"Profile import failed: {exc}")
            if not sys.stdin.isatty():
                return {"action": "abort", "exit_code": 1}
            continue
        print(f"Hardware profile imported: {path}")
        print(f"Profile database: {path.parent / 'profiles.sqlite3'}")
        if status == "legacy":
            print("Saved as legacy. Adaptive serving still requires verified measurement evidence.")
        return {"action": "profile", "profile_path": str(path), "status": status, "back": True}


def run_profile_measurement(hw_info):
    measure_type = prompt_choice(
        "Measurement type:",
        ["GPU cost profile (calibration)", "Multi-GPU benchmark (3 nodes × 4 GPUs)"],
        default_idx=0,
    )
    if measure_type.startswith("Multi-GPU benchmark"):
        try:
            from flexsds.cli.benchmark import run_benchmark_wizard
        except ModuleNotFoundError:
            from src.flexsds.cli.benchmark import run_benchmark_wizard
        return run_benchmark_wizard()

    platform = prompt_choice("Measurement platform:", ["Modal", "Local CUDA (including Colab runtime)"], default_idx=0)
    backend = "modal" if platform == "Modal" else "local"
    hardware = hw_info
    if backend == "modal":
        chosen = prompt_choice("Modal GPU:", MODAL_GPU_CHOICES, default_idx=DEFAULT_MODAL_GPU_INDEX)
        gpu = get_modal_gpu_spec(chosen).name
        hardware = build_remote_hardware_info("modal", gpu)
    target = prompt_string("Target model ID or path:", "Qwen/Qwen2.5-7B-Instruct-AWQ")
    draft = prompt_string("Draft speculator ID or path:", "duckhoi/qwen2.5-7b-eagle3.1-speculator")
    model, name = load_profile_for_hardware(hardware, strict=True, target_model=target, draft_model=draft)
    if model is not None and name:
        print(f"Compatible profile already exists: {name}")
        if prompt_choice("Profile action:", ["Use existing profile", "Measure again"], default_idx=0) == "Use existing profile":
            return {"action": "profile", "profile_applied": name}
    mode = prompt_measurement_mode()
    try:
        _, path = run_hardware_micro_benchmark(hardware, target_model=target, draft_model=draft,
                                               backend=backend, measurement_mode=mode)
    except KeyboardInterrupt:
        print("Measurement cancelled.")
        return {"action": "abort", "exit_code": 130}
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"Measurement failed: {exc}")
        return {"action": "abort", "exit_code": 1}
    print(f"Measured and saved GPU profile: {path}")
    return {"action": "profile", "profile_path": str(path)}


def run_interactive_wizard(hw_info: HardwareInfo) -> Dict[str, Any]:
    """Guides the user through setting up and launching FlexSDS serving."""
    print("\n\033[1;37m--- FlexSDS Serving Wizard ---\033[0m")

    # Return to this menu after viewing hardware or managing Modal resources.
    while True:
        action = prompt_choice(
            "Select action:",
            ["Launch serving", "Detect hardware", "Measure & available profile GPU", "Delete Modal token", "Running endpoint"],
            default_idx=0,
        )
        if action == "Measure & available profile GPU":
            result = run_profile_wizard(hw_info)
            if result.get("back"):
                continue
            return result
        if action == "Running endpoint":
            from flexsds.cli.endpoints import run_endpoint_menu
            run_endpoint_menu()
            continue
        if action == "Detect hardware":
            print(f"\n\033[32m✔ Hardware specs: {hw_info.summary()}\033[0m")
            continue
        if action != "Delete Modal token":
            break
        from flexsds.server.modal_auth import clear_modal
        try:
            clear_modal(ModalServingRunner().cred_mgr)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Modal token deletion failed: {exc}")
        else:
            print("Modal token deleted locally. Log in again to use Modal.")


    # Step 2: Target & Draft Model Configuration
    model_mode = prompt_choice(
        "Model configuration:",
        [
            "Default: Qwen2.5-7B-AWQ + EAGLE-3.1",
            "Custom Hugging Face model",
        ],
        default_idx=0,
    )

    if "Default" in model_mode:
        target_model = "Qwen/Qwen2.5-7B-Instruct-AWQ"
        draft_model = "duckhoi/qwen2.5-7b-eagle3.1-speculator"
    else:
        target_model = prompt_string(
            "Target model ID or path:",
            default_val="Qwen/Qwen2.5-7B-Instruct-AWQ",
        )
        draft_model = prompt_string(
            "Draft speculator ID or path:",
            default_val="duckhoi/qwen2.5-7b-eagle3.1-speculator",
        )

    platform_choice = prompt_choice("Serving platform:", PLATFORM_CHOICES, default_idx=0)
    backend = "modal" if "Modal" in platform_choice else ("colab" if "Colab" in platform_choice else "local")
    target_gpu = DEFAULT_MODAL_GPU
    if backend == "modal":
        chosen = prompt_choice("Modal GPU:", MODAL_GPU_CHOICES, default_idx=DEFAULT_MODAL_GPU_INDEX)
        target_gpu = get_modal_gpu_spec(chosen).name
    elif backend == "colab":
        gpu_choice = prompt_choice("Colab GPU:", ["T4", "A100 / L4"], default_idx=0)
        target_gpu = "T4" if "T4" in gpu_choice else "L4"
    max_num_seqs = prompt_positive_int("Maximum concurrent sequences (batch):", 32)
    max_model_len = prompt_positive_int("Maximum context length:", 4096)
    allow_oom_risk = False
    while True:
        from flexsds.cli.spinner import status_spinner
        with status_spinner("Checking models compatibility"):
            preflight = evaluate_serving_preflight(target_model, draft_model, hw_info, backend, target_gpu,
                                                   max_num_seqs=max_num_seqs, max_model_len=max_model_len)
        if preflight.report.identified_method == "eagle" and preflight.report.checkpoint_verified:
            from flexsds.core.compatibility import select_report_eagle_version
            selected = prompt_choice("EAGLE version (shared checkpoint; select decoding version):",
                                     ["EAGLE-1", "EAGLE-2"], default_idx=0)
            preflight.report = select_report_eagle_version(preflight.report, selected.removeprefix("EAGLE-"))
        print(preflight.report.summary())
        report = preflight.report

        # Compatibility Report Box (dynamically auto-resizes)
        status_color = "\033[32m" if not report.oom_risk else "\033[33m"
        status_text = ("OK" if not report.oom_risk else "OOM RISK") if report.total_vram_needed_mb else "Not evaluated"
        vram_detail = f"(~{report.total_vram_needed_mb/1024:.1f} GiB / {report.free_vram_mb/1024:.1f} GiB budget)"
        vocab_text = report.vocabulary_status.split(" (")[0]

        box_items = [
            ("VRAM Status", f"{status_text}  {vram_detail}", status_color),
            ("Serving limits", f"batch={max_num_seqs}, context={max_model_len}", "\033[36m"),
            ("Weights", f"Target {report.target_vram_est_mb/1024:.2f} + draft {report.draft_vram_est_mb/1024:.2f} GiB", "\033[36m"),
            ("KV capacity", f"{report.kv_cache_min_mb/1024:.2f} GiB", "\033[36m"),
            ("Runtime reserve", f"{report.runtime_overhead_mb/1024:.2f} GiB (estimated)", "\033[36m"),
            ("Speculation", report.method_label, "\033[36m"),
            ("Architecture", report.method_family, "\033[36m"),
            ("Runtime policy", report.runtime_policy, "\033[36m"),
            ("Method support", "Supported" if report.method_supported else "Not supported yet / unverified", "\033[36m"),
            ("Vocabulary", vocab_text, "\033[32m"),
        ]
        if not report.total_vram_needed_mb:
            box_items = [("Speculation", report.method_label, "\033[33m"),
                         ("Architecture", report.method_family, "\033[33m"),
                         ("Method support", "Supported" if report.method_supported else "Not supported yet / unverified", "\033[33m"),
                         ("Vocabulary", report.vocabulary_status, "\033[33m"),
                         ("VRAM Status", "Not evaluated", "\033[33m")]
        import textwrap
        for warn in report.warnings:
            for i, line in enumerate(textwrap.wrap(warn, width=64)):
                box_items.append(("Warning" if i == 0 else "", line, "\033[33m"))

        for suggestion in report.recommendations:
            for i, line in enumerate(textwrap.wrap(suggestion, width=64)):
                box_items.append(("Suggestion" if i == 0 else "", line, "\033[36m"))
        box_items.append(("Detection", report.detection_evidence, "\033[36m"))
        value_width = max(24, min(64, shutil.get_terminal_size((100, 24)).columns - 23))
        wrapped_items = []
        for label, value, color in box_items:
            for i, line in enumerate(textwrap.wrap(value, width=value_width) or [""]):
                wrapped_items.append((label if i == 0 else "", line, color))
        print("\n" + render_box("Compatibility Report", wrapped_items))
        # Pairing, checkpoint, vocabulary and CUDA failures cannot be overridden.
        preflight.require_safe(allow_oom_risk=True)
        if not report.oom_risk:
            break
        print(f"Estimated VRAM exceeds the budget at batch={max_num_seqs}, context={max_model_len}.")
        print("Smaller workloads may still fit. Runtime memory fit is unverified.")
        risk_action = prompt_choice("VRAM risk action:",
            ["Adjust batch/context (recommended)", "Continue with current settings", "Cancel"], default_idx=0)
        if risk_action == "Continue with current settings":
            allow_oom_risk = True
            break
        if risk_action == "Cancel" or not sys.stdin.isatty():
            print("Serving setup cancelled; no server launched.")
            return {"action": "abort", "exit_code": 1}
        max_num_seqs = prompt_positive_int("Maximum concurrent sequences (batch):", max(1, max_num_seqs // 2))
        max_model_len = prompt_positive_int("Maximum context length:", max_model_len)

    colab_tunnel_url = ""
    modal_deploy = False
    if backend == "modal":
        modal_runner = ModalServingRunner()
        from flexsds.server.modal_auth import ensure_modal, print_token_instructions, save_verified_modal_token
        try:
            ensure_modal()
        except (OSError, RuntimeError) as exc:
            print(str(exc))
            return {"action": "abort", "exit_code": 1}
        if not modal_runner.check_credentials():
            print("\n\033[1;33m⚠ [Authentication Warning] Modal credentials not configured.\033[0m")
            print("  Modal requires MODAL_TOKEN_ID and MODAL_TOKEN_SECRET to serve or deploy.")
            setup_now = prompt_bool("Configure Modal credentials now?", default_val=True)
            if setup_now:
                print_token_instructions()
                token_id = prompt_string("Enter MODAL_TOKEN_ID (or press Enter to skip):", default_val="")
                import getpass
                token_secret = getpass.getpass("Enter MODAL_TOKEN_SECRET (or press Enter to skip): ")
                if token_id and token_secret:
                    try:
                        save_verified_modal_token(modal_runner.cred_mgr, token_id, token_secret)
                    except (OSError, RuntimeError) as exc:
                        print(str(exc))
                        return {"action": "abort", "exit_code": 1}
                else:
                    print("  Credentials not provided. You can configure later via 'flexsds auth login --provider modal'.")
            else:
                print("  Skipped. You can configure later via 'flexsds auth login --provider modal' or 'modal setup'.")

        mode_choice = prompt_choice("Modal deployment mode:",
                                   ["Development (modal serve)", "Production (modal deploy)"], default_idx=0)
        modal_deploy = "Production" in mode_choice

    elif backend == "local":
        if not hw_info.is_cuda_available:
            print("\n\033[33m⚠ No NVIDIA CUDA GPU detected on this system.\033[0m")
            print("  Modal or Google Colab is recommended for hardware acceleration.")
        else:
            print(f"\n\033[32m✔ Local GPU: {hw_info.device_name} ({hw_info.free_vram_gb} GB free)\033[0m")

    # Step 5: HardwareAdaptive Optimization Engine
    enable_adaptive = prompt_bool(
        "Enable HardwareAdaptive engine?",
        default_val=True,
    )

    # Step 6: Profile Mapping
    if backend in ("modal", "colab"):
        serving_hw = build_remote_hardware_info(backend, target_gpu)
    else:
        serving_hw = hw_info

    profile_name = None
    if not enable_adaptive:
        print("\033[32m✔ HardwareAdaptive engine: Disabled (Static speculation mode)\033[0m")
    else:
        cost_model, profile_name = load_profile_for_hardware(serving_hw, strict=True, target_model=target_model, draft_model=draft_model)
        if cost_model is None or not profile_name or profile_name == "conservative_analytical_fallback":
            print(
                f"\n\033[1;31m✖ [Hardware Profile Error] No measured latency profile found for GPU "
                f"'{target_gpu or serving_hw.device_name}' ({serving_hw.sm_architecture}).\033[0m"
            )
            print("  HardwareAdaptive requires an empirical calibration profile to dynamically optimize speculative step size k.")

            missing_action = prompt_choice(
                "Hardware profile is missing. What would you like to do?",
                [
                    "Calibrate GPU profile now (run micro-benchmark)",
                    "Switch to static speculation (serve without HardwareAdaptive)",
                    "Abort setup",
                ],
                default_idx=0,
            )

            if "Calibrate" in missing_action:
                print(f"\nCalibrating hardware cost profile for {serving_hw.device_name} ({serving_hw.sm_architecture})...")
                try:
                    cost_model, saved_path = run_hardware_micro_benchmark(
                        serving_hw, target_model=target_model, draft_model=draft_model, backend=backend,
                        measurement_mode=prompt_measurement_mode(),
                    )
                except KeyboardInterrupt:
                    print("Calibration cancelled; no server launched.")
                    return {"action": "abort", "exit_code": 130}
                except (RuntimeError, ValueError, OSError) as exc:
                    print(f"Calibration failed; no serving launched: {exc}")
                    return {"action": "abort", "exit_code": 1}
                print(f"\033[1;32m✔ Calibrated & saved new hardware profile: {saved_path}\033[0m")
                cost_model, profile_name = load_profile_for_hardware(serving_hw, strict=True, target_model=target_model, draft_model=draft_model)
                print(f"\033[32m✔ Linked hardware profile: {profile_name}\033[0m")
            elif "Switch to static" in missing_action:
                enable_adaptive = False
                profile_name = None
                print("\033[32m✔ Switched to static speculation mode (HardwareAdaptive disabled)\033[0m")
            else:
                print("\n\033[1;31m✖ Serving setup aborted: Cannot enable HardwareAdaptive without a calibrated profile.\033[0m")
                return {"action": "abort", "exit_code": 1}
        else:
            print(f"\033[32m✔ Linked hardware profile: {profile_name}\033[0m")

    # Save serving configuration
    config: Dict[str, Any] = {
        "flexsds_version": __version__,
        "action": "serve",
        "backend": backend,
        "target_model": target_model,
        "draft_model": draft_model,
        "draft_method": report.draft_method,
        "eagle_version": report.eagle_version.removeprefix("EAGLE-"),
        "target_revision": report.target_revision,
        "draft_revision": report.draft_revision,
        "use_heterogeneous_vocab": report.use_heterogeneous_vocab,
        "enable_adaptive": enable_adaptive,
        "max_num_seqs": max_num_seqs, "max_model_len": max_model_len,
        "allow_oom_risk": allow_oom_risk,
        "profile_applied": profile_name,
        "profile_path": str(resolve_profile_path(profile_name)) if profile_name else None,
        "target_gpu": target_gpu,
        "colab_tunnel_url": colab_tunnel_url,
        "modal_deploy": modal_deploy,
        "hardware": {
            "device_name": serving_hw.device_name,
            "sm_architecture": serving_hw.sm_architecture,
            "free_vram_mb": serving_hw.free_vram_mb,
        },
    }

    if backend == "colab":
        colab_runner = ColabServingRunner()
        nb_path = colab_runner.resolve_notebook_path()
        if not colab_runner.sync_notebook_config(config, notebook_path=str(nb_path)):
            print("Could not prepare the configured Colab notebook. Check the notebook file and write permissions.")
            return {"action": "abort", "exit_code": 1}

        instructions = colab_runner.get_colab_instructions(target_gpu=target_gpu)
        abs_nb = str(nb_path.resolve())
        parent_dir = str(nb_path.parent.resolve())
        cmd_linux = f'xdg-open "{parent_dir}"'
        cmd_win = f'explorer /select,"{abs_nb}"'

        print("\n\033[1;37mGoogle Colab Instructions:\033[0m")
        for step in instructions["steps"]:
            print(f"  \033[90m{step}\033[0m")
        print(f"\n  \033[1;37mLocal notebook path (upload this to Colab):\033[0m")
        print(f"    \033[36m{abs_nb}\033[0m")
        print(f"  \033[1;37mCommands to reveal notebook folder:\033[0m")
        print(f"    • Linux  : \033[33m{cmd_linux}\033[0m")
        print(f"    • Windows: \033[33m{cmd_win}\033[0m")
        print(f"  \033[1;37mTemplate Colab URL (does not include your selected configuration):\033[0m")
        print(f"    \033[34m{instructions['notebook_url']}\033[0m\n")

        open_folder = prompt_bool("Open containing folder in file manager now?", default_val=False)
        if open_folder:
            if colab_runner.open_in_file_manager(nb_path):
                print("  \033[32m✔ File manager opened.\033[0m")
            else:
                print("  \033[33m⚠ Could not open file manager automatically. Please use the command above.\033[0m")

        colab_tunnel_url = prompt_string("Paste Cloudflare tunnel URL (Enter to skip):", "")
        if colab_tunnel_url:
            print("\033[90mVerifying tunnel connection...\033[0m")
            if colab_runner.verify_tunnel_health(colab_tunnel_url):
                print("\033[32m✔ Cloudflare tunnel is reachable.\033[0m")
            else:
                print("\033[33m⚠ Endpoint not responding yet (model weights may still be loading).\033[0m")

        config["colab_tunnel_url"] = colab_tunnel_url

    config_file = Path("serving_config.json")
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"\033[32m✔ Configuration saved: {config_file.name}\033[0m")

    # Step 7: Launch Server
    should_launch = prompt_bool("Launch server now?", default_val=True)
    if should_launch:
        if backend == "local":
            local_runner = LocalServingRunner()
            run_in_bg = prompt_bool("Run server in background?", default_val=False)
            proc = local_runner.launch(config, background=run_in_bg)
            config["exit_code"] = finish_launch(proc, background=run_in_bg)
            return config
        elif backend == "modal":
            modal_runner = ModalServingRunner()
            if not modal_runner.check_credentials():
                print("\n\033[1;31m✖ [Authentication Error] Modal credentials not configured.\033[0m")
                print("  Please run: flexsds auth login --provider modal")
                print("  Or configure via: modal setup")
                config["exit_code"] = 1
                return config
            proc = modal_runner.launch(config, deploy=modal_deploy)
            config["exit_code"] = finish_launch(proc)
            return config
        elif backend == "colab":
            if colab_tunnel_url:
                clean_tunnel = colab_tunnel_url.rstrip("/")
                if not clean_tunnel.endswith("/v1"):
                    endpoint = f"{clean_tunnel}/v1"
                else:
                    endpoint = clean_tunnel
            else:
                endpoint = "http://localhost:8000/v1"
            config["endpoint"] = endpoint
            print("\n\033[1;32mColab guidance only; no server or endpoint created.\033[0m")
            print(f"  \033[1;37mTip:\033[0m Run command: \033[36mflexsds chat --endpoint {endpoint}\033[0m to start chatting!\n")
    else:
        print("\n\033[1;32mConfiguration saved; no server launched or readiness established.\033[0m")
        print("  \033[1;37mTip:\033[0m Run \033[36mflexsds chat\033[0m to connect when server is running.\n")

    return config
