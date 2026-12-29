#!/usr/bin/env python3
"""Generate the slime-0.8B comparison chart against small models.

Grouped vertical bars, one group per benchmark, four bars per group in a
fixed left-to-right order: slime-0.8B, Qwen3.5-0.8B, IBM Granite 4.0 350M,
Meta MobileLLM-R1.5-950M. Comparison scores come from each model's official
Hugging Face card and are used exactly as published. A "-" means the score
was not published; no bar is drawn there.

Usage:
  python make_comparison_chart.py                    # slime MMLU-Pro shown as pending
  python make_comparison_chart.py --mmlupro 29.18    # final chart

Writes assets/comparison.png next to this script unless --out is given.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODELS = ["slime-0.8B", "Qwen3.5-0.8B", "Granite 4.0 350M", "MobileLLM-R1.5-950M"]

# Brand colour for slime; muted colours for the comparison models.
COLORS = ["#4F46E5", "#94A3B8", "#B6C2D1", "#64748B"]
MODE_COLORS = {"T": "#4F46E5", "NT": "#0EA5A4"}
INK = "#1F2937"
MUTED = "#6B7280"
PENDING = object()

# Each cell is (display text, numeric value, slime mode or None), or None if not published.
# Order of cells follows MODELS.
ROWS = [
    ("HumanEval", [("37.80", 37.80, "T"), None, ("39", 39.0, None), None]),
    ("HumanEval+", [("34.15", 34.15, "T"), None, ("37", 37.0, None), None]),
    ("MBPP", [("48.15", 48.15, "NT"), None, ("48", 48.0, None), None]),
    ("MBPP+", [("40.74", 40.74, "NT"), None, ("38", 38.0, None), None]),
    ("LiveCodeBench v6", [("3.32", 3.32, "T"), None, None, ("29.1", 29.1, None)]),
    ("MATH-500", [("42.20", 42.20, "T"), None, None, ("86.6", 86.6, None)]),
    ("GSM8K", [("65.73", 65.73, "NT"), None, ("30.71", 30.71, None), ("82.6", 82.6, None)]),
    ("MMLU", [("53.87", 53.87, "NT"), None, ("35.01", 35.01, None), None]),
    ("MMLU-Pro", [PENDING, ("42.3", 42.3, None), ("12.13", 12.13, None), None]),
    ("GPQA-Diamond", [("20.20", 20.20, "NT"), ("11.9", 11.9, None), ("24.11", 24.11, None), None]),
    ("IFEval\n(prompt strict)", [("51.94", 51.94, "NT"), ("52.1", 52.1, None), ("49.17", 49.17, None), None]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmlupro", help="final slime-0.8B MMLU-Pro headline score, exactly as it should be shown")
    ap.add_argument("--mmlupro-mode", choices=["T", "NT"], help="mode of --mmlupro (optional; adds the T/NT mark)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "comparison.png")
    args = ap.parse_args()

    rows = []
    for label, cells in ROWS:
        cells = list(cells)
        if cells[0] is PENDING:
            if args.mmlupro is None:
                cells[0] = PENDING
            else:
                cells[0] = (args.mmlupro, float(args.mmlupro), args.mmlupro_mode)
        rows.append((label, cells))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(15.5, 6.6), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    n = len(MODELS)
    width = 0.19
    offsets = [(j - (n - 1) / 2) * width for j in range(n)]

    for i, (label, cells) in enumerate(rows):
        for j, cell in enumerate(cells):
            x = i + offsets[j]
            if cell is None:
                ax.text(x, 1.2, "\u2013", ha="center", va="bottom", color="#9CA3AF", fontsize=9)
                continue
            if cell is PENDING:
                ax.bar(x, 100, width=width * 0.9, color="#F3F4F6", edgecolor="#D1D5DB", hatch="///",
                       linewidth=0.6, zorder=2)
                ax.text(x, 50, "pending", ha="center", va="center", rotation=90, color=MUTED,
                        fontsize=8.5, style="italic", zorder=3)
                continue
            text, value, mode = cell
            ax.bar(x, value, width=width * 0.9, color=COLORS[j], zorder=3,
                   edgecolor=COLORS[0] if j == 0 else "none", linewidth=0)
            shown = text
            if j == 0 and mode:
                # small superscript mode mark (T / NT) at the top-right of the value
                shown = rf"{text}$^{{\mathrm{{{mode}}}}}$"
            ax.text(x, value + 1.2, shown, ha="center", va="bottom", color=INK if j == 0 else "#374151",
                    fontsize=8.2 if j == 0 else 7.8, fontweight="bold" if j == 0 else "normal",
                    rotation=90)

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], color=INK, fontsize=10)
    ax.set_xlim(-0.55, len(rows) - 0.45)
    ax.set_ylim(0, 104)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Score (%)", color=MUTED)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", colors=MUTED, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#E5E7EB")
    ax.grid(axis="y", color="#F3F4F6", zorder=0)
    ax.set_axisbelow(True)

    handles = [Patch(color=COLORS[j], label=MODELS[j]) for j in range(n)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.975), ncol=n,
               frameon=False, fontsize=10)

    fig.suptitle("slime-0.8B vs small models", x=0.065, y=0.975, ha="left", fontsize=17,
                 fontweight="bold", color=INK)
    fig.text(0.065, 0.915,
             "Comparison scores as published on each model's official Hugging Face card  \u00b7  "
             "\u2013 = not published  \u00b7  slime-0.8B: best of thinking (T) and non-thinking (NT)",
             ha="left", fontsize=9.5, color=MUTED)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
