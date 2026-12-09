#!/usr/bin/env python3
"""Generate Figure 4: Horizon Rollout Error on XXZ (N=6) and FakeLagosV2 (N=7) (V2)."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig4.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))
styles = {
    "QIN": (OI["blue"], "-", "o"),
    "MPNN": (OI["black"], "--", "D"),
    "NODE-MPNN": (OI["purple"], "-.", "^"),
    "Transformer": (OI["green"], ":", "s"),
    "LocalKraus": (OI["gold"], (0, (4, 1.5, 1, 1.5)), "v"),
}

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.20), constrained_layout=True)

specs = [
    ("xxz_n6", r"(a) Dissipative XXZ ring ($N=6$)", 10, 40, (-0.008, 0.285), 0.262),
    ("fakelagos_n7", r"(b) FakeLagosV2 noise circuit ($N=7$)", 5, 16, (-0.005, 0.168), 0.153),
]

for idx, (task, title, cutoff, kmax, ylim, lbl_y) in enumerate(specs):
    ax = axes[idx]
    ax.axvspan(0, cutoff, color="#E2E8F0", alpha=0.45, zorder=0)
    ax.axvline(cutoff, color="#475569", linestyle="--", linewidth=1.15, zorder=1)
    ax.text(
        cutoff / 2.0, lbl_y,
        rf"Fit window" + "\n" + rf"($k \leq {cutoff}$)",
        fontsize=8.5, color="#334155", ha="center", va="center",
    )

    for m, (c, ls, mk) in styles.items():
        pts = sorted(
            [(int(r["k"]), float(r["mean_td"]), float(r["ci95"])) for r in rows if r["task"] == task and r["model"] == m],
            key=lambda x: x[0],
        )
        ks = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        ci = np.array([p[2] for p in pts])
        stride = 4 if idx == 0 else 2
        markevery = [i for i, k in enumerate(ks) if k % stride == 0]
        ax.fill_between(ks, ys - ci, ys + ci, color=c, alpha=0.14, zorder=2)
        ax.plot(
            ks, ys, color=c, linestyle=ls, marker=mk, markevery=markevery,
            markersize=4.8, linewidth=1.6, label=m if idx == 0 else None, zorder=4,
        )

    ax.set_xlim(-1.4 if idx == 0 else -0.6, kmax + (1.4 if idx == 0 else 0.6))
    if idx == 1:
        ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_ylim(*ylim)
    ax.set_xlabel("Prediction step $k$")
    ax.set_ylabel("Mean local trace distance $D$" if idx == 0 else "")
    ax.set_title(title)
    qk.style_axes(ax)

handles, labels = axes[0].get_legend_handles_labels()
qk.place_top_legend(fig, handles, labels, ncol=5, y=0.87, top_margin=0.82, fontsize=9.0, columnspacing=1.0, handletextpad=0.35)

qk.export_figure(
    fig, OUT, "fig4", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for rollout error curves on XXZ and FakeLagosV2.",
)
print("Generated V2 fig4")
