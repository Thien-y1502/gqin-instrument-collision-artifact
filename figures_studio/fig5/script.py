#!/usr/bin/env python3
"""Generate Figure 5: Original vs. Fresh Confirmation Under Gauge Regimes (V2)."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig5.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
col_map = {
    "GQIN": OI["blue"],
    "QIN-noneq": OI["orange"],
    "QIN-noneq+aug": OI["green"],
    "CanonGNN": OI["gold"],
    "GQIN-noT": OI["purple"],
    "MPNN": OI["black"],
}
order = ["GQIN", "QIN-noneq", "QIN-noneq+aug", "CanonGNN", "GQIN-noT", "MPNN"]

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.10), sharey=True, constrained_layout=True)

for idx, (reg, title) in enumerate([
    ("training_gauge", r"(a) Training-gauge test ($n=80$ each)"),
    ("random_gauge", r"(b) Random local gauges ($n=80$ each)"),
]):
    ax = axes[idx]
    sub = {r["model"]: r for r in rows if r["gauge_regime"] == reg}
    y = np.arange(len(order))[::-1]
    for p, m in enumerate(order):
        v1 = float(sub[m]["orig_80"])
        v2 = float(sub[m]["fresh_80"])
        c = col_map[m]
        ax.plot([v1, v2], [y[p] + 0.12, y[p] - 0.12], color=c, alpha=0.55, linewidth=1.2, zorder=2)
        ax.plot(v1, y[p] + 0.12, "o", color=c, markersize=5.8, zorder=4)
        ax.plot(v2, y[p] - 0.12, "s", markerfacecolor="white", color=c, markersize=5.4, markeredgewidth=1.35, zorder=4)

    if idx == 1:
        qk.add_clean_lateral_callout(
            ax,
            xy=(float(sub["GQIN"]["fresh_80"]), 4.88),
            xytext=(0.145, 5.18),
            text="4.7% confirmation\nadvantage (GQIN)",
            color=OI["blue"], side="right", shrinkB=6.5, fontsize=8.5, bold=False,
        )
        qk.add_clean_lateral_callout(
            ax,
            xy=(float(sub["MPNN"]["orig_80"]), 0.12),
            xytext=(0.165, 1.55),
            text="17.1% non-physical\n(outside Bloch ball)",
            color=OI["black"], side="right", shrinkB=6.5, fontsize=8.5, bold=False,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xscale("log")
    ax.set_xlim(0.042, 0.45)
    ax.set_xticks([0.05, 0.10, 0.20, 0.40])
    ax.set_xticklabels(["0.05", "0.10", "0.20", "0.40"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-0.65, len(order) - 0.10)
    ax.set_xlabel(r"Mean local trace distance $D$ (log scale)")
    ax.set_title(title, fontweight="normal")
    qk.style_axes(ax)
    ax.grid(axis="y", visible=False)

leg_handles = [
    Line2D([0], [0], marker="o", linestyle="None", color=OI["black"], markersize=6.0, label="Original 80 systems"),
    Line2D([0], [0], marker="s", linestyle="None", color=OI["black"], markerfacecolor="white", markeredgewidth=1.35, markersize=5.6, label="Fresh 80 confirmation"),
]
qk.place_top_legend(
    fig, leg_handles, ["Original 80 systems", "Fresh 80 confirmation"],
    ncol=2, y=0.87, top_margin=0.83, fontsize=9.0,
)

qk.export_figure(
    fig, OUT, "fig5", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure comparing training-gauge vs. random-gauge generalization.",
)
print("Generated V2 fig5")
