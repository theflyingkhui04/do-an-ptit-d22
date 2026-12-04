"""Draw the README benchmark charts (light and dark SVG) from the summaries of the final campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = "flexsds_bench_flexsds-r6v2-*_summary.json"
GPUS = [("T4", "NVIDIA T4"), ("A10", "NVIDIA A10"), ("A100", "NVIDIA A100-SXM4-80GB")]
TASKS = [("W1_V3", "W1 · Trích xuất JSON"), ("W2", "W2 · Sinh SQL"), ("W3", "W3 · Viết báo cáo")]
LOADS = [1, 8, 32]
LANES = [("vanilla", "Vanilla"), ("static", "K = 3 cố định"), ("adaptive", "FlexSDS (K thích ứng)")]
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6", "base": "#8a8a8a",
              "vanilla": "#b4b4b4", "static": "#f47230", "adaptive": "#257de0"},
    "dark": {"surface": "#191919", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#333333", "base": "#8a8a8a",
             "vanilla": "#6e6e6e", "static": "#e76624", "adaptive": "#338ced"},
}
FONT = "'Segoe UI',system-ui,-apple-system,Roboto,'Helvetica Neue',Arial,sans-serif"
WIDTH = 960


def load_cells(results: Path) -> dict[tuple[str, str, int, str], dict]:
    cells = {}
    for path in sorted(results.glob(RESULTS)):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            key = (cell["gpu_tier"], cell["workload"], int(cell["concurrency"]), cell["lane"])
            if key in cells:
                raise ValueError(f"{path.name}: {key} is measured twice")
            cells[key] = cell
    wanted = len(GPUS) * len(TASKS) * len(LOADS) * len(LANES)
    if len(cells) != wanted:
        raise ValueError(f"expected {wanted} cells, found {len(cells)}")
    return cells


def speedup(cells: dict, gpu: str, task: str, load: int, lane: str) -> float:
    return cells[gpu, task, load, "vanilla"]["tpot_p50"] / cells[gpu, task, load, lane]["tpot_p50"]


def number(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def text(x, y, content, fill, size=12, anchor="start", weight=400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{content}</text>')


def legend(theme: dict, x: float, y: float, lanes: list[tuple[str, str]], dots: bool) -> str:
    out = []
    for lane, label in lanes:
        out.append(f'<circle cx="{x + 5:.1f}" cy="{y - 4:.1f}" r="5" fill="{theme[lane]}"/>' if dots else
                   f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="3" fill="{theme[lane]}"/>')
        out.append(text(x + 18, y, label, theme["ink"], 13))
        x += 34 + 7.4 * len(label)
    return "".join(out)


def document(theme: dict, height: int, title: str, desc: str, body: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
            f'role="img" font-family="{FONT}"><title>{title}</title><desc>{desc}</desc>'
            f'<rect width="{WIDTH}" height="{height}" rx="10" fill="{theme["surface"]}"/>' + "".join(body) + "</svg>\n")


def speedup_chart(cells: dict, theme: dict) -> str:
    """Dumbbell rows: the fixed budget and FlexSDS against vanilla (1.0)."""
    low, high, top, row, gap = 0.5, 1.8, 124, 22, 30
    label_w, value_w, pad, gutter = 150, 46, 24, 44
    panel = (WIDTH - label_w - pad - 2 * gutter) / 3
    plot = panel - value_w
    rows_h = len(TASKS) * (len(LOADS) * row + gap)
    body = [text(pad, 36, "Tốc độ sinh token so với vanilla", theme["ink"], 18, weight=600),
            text(pad, 57, "TPOT p50 của vanilla chia cho TPOT p50 của từng cách chạy. Lớn hơn 1 là nhanh hơn vanilla.", theme["muted"], 13),
            legend(theme, pad, 83, LANES[1:], dots=True)]
    for g, (gpu, name) in enumerate(GPUS):
        left = label_w + g * (panel + gutter)

        def px(value: float) -> float:
            return left + (value - low) / (high - low) * plot

        body.append(text(left, 108, name, theme["ink"], 13, weight=600))
        body.append(text(left + panel, 108, "FlexSDS", theme["muted"], 11, "end"))
        bottom = top + rows_h - 8
        for tick in (0.5, 1.0, 1.5):
            body.append(f'<line x1="{px(tick):.1f}" y1="{top - 4}" x2="{px(tick):.1f}" y2="{bottom}" '
                        f'stroke="{theme["base"] if tick == 1.0 else theme["grid"]}" stroke-width="{1.5 if tick == 1.0 else 1}"/>')
            body.append(text(px(tick), bottom + 16, number(tick, 1) + "×", theme["muted"], 11, "middle"))
        y = top
        for task, task_name in TASKS:
            if g == 0:
                body.append(text(pad, y + 12, task_name, theme["ink"], 12, weight=600))
            y += gap - 8
            for load in LOADS:
                cy = y + row / 2
                if g == 0:
                    body.append(text(label_w - 14, cy + 4, f"{load} yêu cầu", theme["muted"], 12, "end"))
                fixed, flex = (speedup(cells, gpu, task, load, lane) for lane in ("static", "adaptive"))
                body.append(f'<line x1="{px(fixed):.1f}" y1="{cy}" x2="{px(flex):.1f}" y2="{cy}" stroke="{theme["grid"]}" stroke-width="3"/>')
                for lane, value in (("static", fixed), ("adaptive", flex)):
                    body.append(f'<circle cx="{px(value):.1f}" cy="{cy}" r="5.5" fill="{theme[lane]}" stroke="{theme["surface"]}" stroke-width="2">'
                                f'<title>{name}, {task_name}, {load} yêu cầu: {dict(LANES)[lane]} {number(value)}×</title></circle>')
                body.append(text(left + panel, cy + 4, number(flex) + "×", theme["ink"], 12, "end"))
                y += row
            y += 8
    return document(theme, int(top + rows_h + 24), "Tốc độ sinh token so với vanilla",
                    "27 hàng đo: ba GPU, ba tác vụ, 1, 8 và 32 yêu cầu đồng thời", body)


def throughput_chart(cells: dict, theme: dict) -> str:
    """Bars: output tokens per second at the highest load."""
    load, top, bar, gap = 32, 122, 18, 2
    label_w, pad = 0, 24
    panel = (WIDTH - 2 * pad - 2 * 28) / 3
    scale = panel - 58
    peak = max(cells[g, t, load, lane]["throughput"] for g, _ in GPUS for t, _ in TASKS for lane, _ in LANES)
    group = 22 + 3 * (bar + gap) + 14
    body = [text(pad, 36, "Thông lượng khi có 32 yêu cầu đồng thời", theme["ink"], 18, weight=600),
            text(pad, 57, "Token sinh ra mỗi giây, gộp mọi yêu cầu. Ba GPU dùng chung một thang đo.", theme["muted"], 13),
            legend(theme, pad, 83, LANES, dots=False)]
    for g, (gpu, name) in enumerate(GPUS):
        left = pad + label_w + g * (panel + 28)
        body.append(text(left, 112, name, theme["ink"], 13, weight=600))
        y = top
        for task, task_name in TASKS:
            body.append(text(left, y + 13, task_name, theme["muted"], 12))
            y += 20
            first = y
            for lane, label in LANES:
                value = cells[gpu, task, load, lane]["throughput"]
                w = max(4.0, value / peak * scale)
                body.append(f'<path d="M{left:.1f} {y}h{w - 4:.1f}a4 4 0 0 1 4 4v{bar - 8}a4 4 0 0 1 -4 4h-{w - 4:.1f}z" fill="{theme[lane]}">'
                            f'<title>{name}, {task_name}: {label} {number(value, 1)} token/s</title></path>')
                body.append(text(left + w + 6, y + 13, number(value, 0), theme["ink"], 12))
                y += bar + gap
            body.append(f'<line x1="{left:.1f}" y1="{first - 2}" x2="{left:.1f}" y2="{y}" stroke="{theme["base"]}" stroke-width="1"/>')
            y = first - 20 + group
    return document(theme, int(top + 3 * group + 10), "Thông lượng khi có 32 yêu cầu đồng thời",
                    "Token mỗi giây của vanilla, K = 3 cố định và FlexSDS trên T4, A10 và A100", body)


def table(cells: dict) -> str:
    head = "| GPU | Tác vụ | Yêu cầu đồng thời | TPOT vanilla (ms) | TPOT K = 3 (ms) | TPOT FlexSDS (ms) | K = 3 so với vanilla | FlexSDS so với vanilla |"
    lines = [head, "|---|---|---:|---:|---:|---:|---:|---:|"]
    for gpu, name in GPUS:
        for task, task_name in TASKS:
            for load in LOADS:
                tpot = [number(cells[gpu, task, load, lane]["tpot_p50"]) for lane, _ in LANES]
                ratio = [number(speedup(cells, gpu, task, load, lane)) + "×" for lane in ("static", "adaptive")]
                lines.append(f"| {name.removeprefix('NVIDIA ')} | {task_name.split(' · ')[0]} | {load} | " + " | ".join(tpot + ratio) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "experiments/results")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "docs/images")
    parser.add_argument("--table", action="store_true", help="print the Markdown table of the 27 rows")
    args = parser.parse_args()
    cells = load_cells(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        (args.out / f"benchmark-speedup-{name}.svg").write_bytes(speedup_chart(cells, theme).encode("utf-8"))
        (args.out / f"benchmark-throughput-{name}.svg").write_bytes(throughput_chart(cells, theme).encode("utf-8"))
    if args.table:
        print(table(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
