#!/usr/bin/env python3
"""Generate Figure 6: Loop-Flux Sensitivity and Error Across Flux Angles (V2)."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig6.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
styles = {
    "Exact": (OI["black"], "-", "D", "full"),
    "GQIN": (OI["blue"], "-", "o", "full"),
    "QIN-noneq": (OI["orange"], "--", "^", "none"),
    "CanonGNN": (OI["gold"], "-.", "s", "full"),
    "GQIN-noT": (OI["purple"], ":", "X", "full"),
    "MPNN": ("#475569", (0, (4, 1.5, 1, 1.5)), "v", "full"),
}

xticks = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]
xticklabels = ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.60), constrained_layout=True)

ax1 = axes[0]
for m in ["Exact", "GQIN", "QIN-noneq", "CanonGNN", "GQIN-noT"]:
    pts = sorted(
        [(float(r["phi_rad"]), float(r["flux_response_td"])) for r in rows if r["model"] == m and r["flux_response_td"]],
        key=lambda x: x[0],
    )
    c, ls, mk, fs = styles[m]
    ax1.plot(
        [p[0] for p in pts], [p[1] for p in pts],
        color=c, linestyle=ls, marker=mk, fillstyle=fs,
        markersize=5.2, markeredgewidth=1.2, linewidth=1.6, label=m, zorder=4,
    )
ax1.set_xticks(xticks)
ax1.set_xticklabels(xticklabels)
ax1.set_xlim(-0.18, np.pi + 0.18)
ax1.set_ylim(-0.004, 0.066)
ax1.set_xlabel(r"Gauge-invariant loop flux $\varphi$ (rad)")
ax1.set_ylabel(r"Mean $D(\rho(\varphi), \rho(0))$")
ax1.set_title("(a) Trajectory sensitivity to loop flux", pad=6)
qk.style_axes(ax1)
qk.add_clean_lateral_callout(
    ax1,
    xy=(3 * np.pi / 4, 0.0),
    xytext=(3 * np.pi / 4, 0.0068),
    text="GQIN-noT blind\n(zero flux response)",
    color=OI["purple"], side="left", ha="center", va="bottom", shrinkB=6.5, fontsize=8.5, bold=False,
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=OI["purple"], lw=0.80, alpha=0.92),
)

ax2 = axes[1]
for m in ["GQIN", "QIN-noneq", "CanonGNN", "GQIN-noT", "MPNN"]:
    pts = sorted(
        [(float(r["phi_rad"]), float(r["test_error_td"])) for r in rows if r["model"] == m and r["test_error_td"]],
        key=lambda x: x[0],
    )
    c, ls, mk, fs = styles[m]
    ax2.plot(
        [p[0] for p in pts], [p[1] for p in pts],
        color=c, linestyle=ls, marker=mk, fillstyle=fs,
        markersize=5.2, markeredgewidth=1.2, linewidth=1.6,
        label=m, zorder=4,
    )
ax2.set_xticks(xticks)
ax2.set_xticklabels(xticklabels)
ax2.set_xlim(-0.18, np.pi + 0.18)
ax2.set_xlabel(r"Gauge-invariant loop flux $\varphi$ (rad)")
ax2.set_ylabel(r"Mean test trace distance $D$")
ax2.set_ylim(0.048, 0.090)
ax2.set_title("(b) Prediction error across flux angles", pad=6)
qk.style_axes(ax2)

qk.place_panel_top_legend(ax1, ncol=3, fontsize=8.5, pad=6.0, title_above=True)
qk.place_panel_top_legend(ax2, ncol=3, fontsize=8.5, pad=6.0, title_above=True)

qk.export_figure(
    fig, OUT, "fig6", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for loop-flux sensitivity and error across flux angles.",
)
print("Generated V2 fig6")
