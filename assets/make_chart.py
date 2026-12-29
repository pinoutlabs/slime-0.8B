#!/usr/bin/env python3
"""Generate the slime-0.8B benchmark bar chart.

Each bar is the best score for that benchmark across thinking (T) and
non-thinking (NT) mode, with the mode marked next to the value.

Usage:
  python make_chart.py                                   # MMLU-Pro shown as pending
  python make_chart.py --mmlupro 30.10 --mmlupro-mode NT  # final chart
  python make_chart.py --mmlupro-nt 30.10                 # picks the higher of T=29.18 and NT

Writes assets/benchmarks.png next to this script unless --out is given.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MMLUPRO_T = 29.18

# (label, score or None, mode) in display order, top to bottom.
ROWS = [
    ("HumanEval", 37.80, "T"),
    ("HumanEval+", 34.15, "T"),
    ("MBPP", 48.15, "NT"),
    ("MBPP+", 40.74, "NT"),
    ("LiveCodeBench v6", 3.32, "T"),
    ("MATH-500", 42.20, "T"),
    ("GSM8K", 65.73, "NT"),
    ("MMLU", 53.87, "NT"),
    ("MMLU-Pro", None, None),
    ("GPQA-Diamond", 20.20, "NT"),
    ("IFEval (prompt strict)", 51.94, "NT"),
    ("IFEval (prompt loose)", 57.30, "NT"),
]

COLORS = {"T": "#4F46E5", "NT": "#0EA5A4"}
INK = "#1F2937"
MUTED = "#6B7280"


def resolve_mmlupro(args):
    if args.mmlupro is not None:
        return args.mmlupro, args.mmlupro_mode
    if args.mmlupro_nt is not None:
        if args.mmlupro_nt > MMLUPRO_T:
            return args.mmlupro_nt, "NT"
        return MMLUPRO_T, "T"
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mmlupro", type=float, help="final MMLU-Pro headline score")
    ap.add_argument("--mmlupro-mode", choices=["T", "NT"], default="NT", help="mode for --mmlupro (default NT)")
    ap.add_argument("--mmlupro-nt", type=float, help="non-thinking MMLU-Pro score; the higher of T and NT is used")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "benchmarks.png")
    args = ap.parse_args()

    mp, mp_mode = resolve_mmlupro(args)
    rows = [(l, mp, mp_mode) if l == "MMLU-Pro" else (l, s, m) for l, s, m in ROWS]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9.2, 6.4), dpi=200)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ys = list(range(len(rows)))[::-1]
    for y, (label, score, mode) in zip(ys, rows):
        if score is None:
            ax.barh(y, 100, height=0.62, color="#F3F4F6", edgecolor="#D1D5DB", hatch="///", linewidth=0.6, zorder=2)
            ax.text(1.5, y, "pending", va="center", ha="left", color=MUTED, fontsize=10, style="italic")
            continue
        ax.barh(y, score, height=0.62, color=COLORS[mode], zorder=3)
        ax.text(score + 1.2, y, f"{score:.2f}", va="center", ha="left", color=INK, fontsize=10.5, fontweight="normal")
        # superscript mode mark, top-right of the number
        num_w = 5.6
        ax.annotate(mode, xy=(score + 1.2 + num_w, y), xytext=(1, 5), textcoords="offset points",
                    va="center", ha="left", color=COLORS[mode], fontsize=8, fontweight="bold")

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Score (%)", color=MUTED)
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#E5E7EB")
    ax.grid(axis="x", color="#F3F4F6", zorder=0)
    ax.set_axisbelow(True)

    fig.suptitle("slime-0.8B", x=0.125, y=0.975, ha="left", fontsize=17, fontweight="bold", color=INK)
    ax.set_title("Best score per benchmark, thinking (T) or non-thinking (NT)  ·  BF16, greedy, max 32,768 new tokens",
                 loc="left", fontsize=9.5, color=MUTED, pad=12)
    ax.legend(handles=[Patch(color=COLORS["T"], label="T  thinking"), Patch(color=COLORS["NT"], label="NT  non-thinking")],
              loc="lower right", frameon=False, fontsize=9.5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
