#!/usr/bin/env python3
"""Generate Figure 8: M2 Ring-Size Scaling (N=6,8,10,12) Gauge Equivariance, Holonomy, & Runtime (V2)."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig8.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
Ns = [6, 8, 10, 12]

styles = {
    "GQIN": (OI["blue"], "-", "o"),
    "QIN-noneq": (OI["orange"], "--", "^"),
    "CanonGNN": (OI["gold"], "-.", "s"),
    "GQIN-noT": (OI["purple"], ":", "X"),
    "MPNN": (OI["black"], (0, (4, 1.5, 1, 1.5)), "D"),
}

fig, axes = plt.subplots(1, 3, figsize=(8.65, 3.25), constrained_layout=True)

# Panel (a): Gauge equivariance residual vs. ring size N
ax1 = axes[0]
for m in ["GQIN", "QIN-noneq", "CanonGNN", "GQIN-noT", "MPNN"]:
    c, ls, mk = styles[m]
    vals = [
        max(float(next(r["metric_a"] for r in rows if r["panel"] == "gauge" and int(r["N"]) == n and r["model"] == m)), 1e-16)
        for n in Ns
    ]
    ax1.plot(Ns, vals, color=c, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.6, label=m, zorder=4)

ax1.set_yscale("log")
ax1.set_xticks(Ns)
ax1.set_xlim(5.5, 12.5)
ax1.set_ylim(2e-16, 2e6)
ax1.set_xlabel("Ring size $N$")
ax1.set_ylabel("Mean gauge residual (log scale)")
ax1.set_title("(a) Gauge equivariance ($N=6$ to $12$)")
qk.style_axes(ax1)
qk.add_clean_lateral_callout(
    ax1,
    xy=(10, 1.01),
    xytext=(9.0, 45.0),
    text="MPNN: 23–25%\ninvalid states",
    color=OI["black"], side="left", ha="center", va="bottom", shrinkB=6.5, fontsize=8.5, bold=False,
)

# Panel (b): Loop-flux detection at phi = pi vs. ring size N
ax2 = axes[1]
for m in ["GQIN", "QIN-noneq", "CanonGNN", "GQIN-noT"]:
    c, ls, mk = styles[m]
    vals = [
        float(next(r["metric_a"] for r in rows if r["panel"] == "holonomy_pi" and int(r["N"]) == n and r["model"] == m))
        for n in Ns
    ]
    ax2.plot(Ns, vals, color=c, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.6, zorder=4)
ax2.set_xticks(Ns)
ax2.set_xlim(5.5, 12.5)
ax2.set_ylim(-0.004, 0.058)
ax2.set_xlabel("Ring size $N$")
ax2.set_ylabel(r"Flux shift $D(\rho(\pi), \rho(0))$")
ax2.set_title(r"(b) Loop holonomy ($\varphi=\pi$)")
qk.style_axes(ax2)
qk.add_clean_lateral_callout(
    ax2,
    xy=(8, 0.0),
    xytext=(8.6, 0.0058),
    text="GQIN-noT = 0.0\nacross all $N$",
    color=OI["purple"], side="left", ha="center", va="bottom", shrinkB=6.5, fontsize=8.5, bold=False,
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=OI["purple"], lw=0.80, alpha=0.92),
)

# Panel (c): CPU rollout time & params/4^N compression across 4^N Hilbert dimension
ax3 = axes[2]
for m in ["GQIN", "QIN-noneq", "CanonGNN", "MPNN"]:
    c, ls, mk = styles[m]
    vals = [
        float(next(r["metric_a"] for r in rows if r["panel"] == "runtime" and int(r["N"]) == n and r["model"] == m))
        for n in Ns
    ]
    ax3.plot(Ns, vals, color=c, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.6, zorder=4)

ax3.set_xticks(Ns)
ax3.set_xticklabels([f"{n}\n($4^{{{n}}}$)" for n in Ns])
ax3.set_xlim(5.5, 12.5)
ax3.set_ylim(0.4, 2.25)
ax3.set_xlabel(r"Ring size $N$ (density dim $4^N$)")
ax3.set_ylabel("CPU rollout time (ms/traj)")
ax3.set_title("(c) Constant-width CPU scaling")
qk.style_axes(ax3)
qk.add_clean_lateral_callout(
    ax3,
    xy=(8, 1.266),
    xytext=(9.4, 1.78),
    text=r"GQIN slope $-0.004$ ms/site" + "\n" + r"$0.0040\times 4^{12}$ params",
    color=OI["blue"], side="left", ha="center", va="bottom", shrinkB=6.5, fontsize=8.5, bold=False,
)

handles, labels = ax1.get_legend_handles_labels()
qk.place_top_legend(
    fig, handles, labels, ncol=5, y=0.87, top_margin=0.82, fontsize=8.8,
    columnspacing=1.0, handletextpad=0.35,
)

qk.export_figure(
    fig, OUT, "fig8", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for M2 CPU ring-scaling N=6,8,10,12 equivariance, holonomy, and runtime.",
)
print("Generated V2 fig8")
