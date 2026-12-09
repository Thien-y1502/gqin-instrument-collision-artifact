#!/usr/bin/env python3
"""Generate Figure 7: Cross-Regime Size Transfer & Early-Window Transient Skill (V2)."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig7.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
styles = {
    "GQIN": (OI["blue"], "-", "o"),
    "QIN-noneq": (OI["orange"], "--", "^"),
    "CanonGNN": (OI["gold"], "-.", "s"),
    "GQIN-noT": (OI["purple"], ":", "X"),
    "MPNN": (OI["black"], (0, (3, 1.5, 1, 1.5)), "D"),
    "MeanField": (OI["sky"], "-", "v"),
}

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.65), constrained_layout=True)

ax1 = axes[0]
cats = ["ID (6 sites)", "Random frames (6 sites)", "Exploratory (8 sites)"]
x = np.arange(len(cats))
for m in ["GQIN", "QIN-noneq", "CanonGNN", "GQIN-noT", "MPNN"]:
    c, ls, mk = styles[m]
    vals = [
        float(next(r["value"] for r in rows if r["panel"] == "transfer" and r["model"] == m and r["setting"] == ct))
        for ct in cats
    ]
    ax1.plot(x, vals, color=c, linestyle=ls, marker=mk, markersize=5.4, linewidth=1.6, label=m, zorder=4)

ax1.set_xticks(x)
ax1.set_xticklabels(["ID\n($N=6, n=80$)", "Random gauge\n($N=6, n=80$)", "Transfer\n($N=8, n=10$)"])
ax1.set_xlim(-0.20, 2.20)
ax1.set_ylabel(r"Mean local trace distance $D$")
ax1.set_ylim(0.0, 0.41)
ax1.set_title("(a) Cross-regime and size transfer", pad=6)
qk.style_axes(ax1)
ax1.grid(axis="x", visible=False)

ax2 = axes[1]
b_models = ["GQIN", "QIN-noneq", "CanonGNN", "GQIN-noT", "MPNN", "MeanField"]
yb = np.arange(len(b_models))[::-1]
h = 0.35
for p, m in enumerate(b_models):
    v_id = float(next(r["value"] for r in rows if r["panel"] == "transient_skill" and r["model"] == m and r["setting"] == "ID (6 sites)"))
    v_rg = float(next(r["value"] for r in rows if r["panel"] == "transient_skill" and r["model"] == m and r["setting"] == "Random frames (6 sites)"))
    ax2.barh(
        yb[p] + h / 2, v_id, height=h, color=OI["blue"], edgecolor="#222222", linewidth=0.45,
        label="ID gauge" if p == 0 else None, zorder=3,
    )
    ax2.barh(
        yb[p] - h / 2, v_rg, height=h, color=OI["orange"], edgecolor="#222222", linewidth=0.45, hatch="//",
        label="Random gauges" if p == 0 else None, zorder=3,
    )
ax2.axvline(0.0, color="#111827", linewidth=1.1, linestyle="--", zorder=4)
ax2.text(0.03, 5.62, "Steady-state ref. (0.0)", fontsize=8.5, color="#334155", ha="left", va="center")
ax2.set_yticks(yb)
ax2.set_yticklabels(b_models)
ax2.set_xlim(-0.62, 0.78)
ax2.set_ylim(-0.65, len(b_models) - 0.10)
ax2.set_xlabel(r"Early-window transient skill $S_{\mathrm{trans}}$ ($t \leq 5$)")
ax2.set_title("(b) Transient skill vs. steady-state ref.", pad=6)
qk.style_axes(ax2)
ax2.grid(axis="y", visible=False)

qk.place_panel_top_legend(ax1, ncol=3, fontsize=8.5, pad=6.0, title_above=True)
qk.place_panel_top_legend(ax2, ncol=2, fontsize=8.5, pad=6.0, title_above=True)

qk.export_figure(
    fig, OUT, "fig7", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for cross-regime/size transfer and transient skill.",
)
print("Generated V2 fig7")
