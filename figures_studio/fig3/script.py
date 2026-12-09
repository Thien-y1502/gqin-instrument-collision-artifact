#!/usr/bin/env python3
"""Generate Figure 3: Parameter Efficiency vs. Extrapolation Accuracy (V2)."""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
OVERLEAF_PDF = PAPER_DIR / "overleaf_package" / "fig3.pdf"

for cand in (OUT.parent, PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"):
    if (cand / "q1_figure_kit.py").is_file():
        sys.path.insert(0, str(cand))
        break
import q1_figure_kit as qk

qk.apply_style(preset="ieee_journal", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.5)
OI = qk.OI

rows = list(csv.DictReader((OUT / "plot_data.csv").open(encoding="utf-8")))

styles = {
    "QIN": (OI["blue"], "o", 7.0),
    "QIN-fixed": (OI["green"], "s", 6.5),
    "QIN-free": (OI["sky"], "^", 7.0),
    "QIN-value": (OI["gold"], "D", 6.2),
    "LocalKraus": (OI["purple"], "P", 6.8),
    "MPNN": (OI["orange"], "X", 7.0),
    "MPNN-proj": ("#64748B", "v", 6.5),
    "NODE-MPNN": (OI["black"], "*", 8.5),
    "Transformer": ("#475569", "<", 6.5),
}

fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.35), constrained_layout=True)

panels = [
    ("xxz_n6", r"(a) XXZ spin chain ($N=6$)", (0.015, 0.056)),
    ("fakelagos_n7", r"(b) \texttt{FakeLagosV2} ($N=7$)", (0.044, 0.095)),
]
# Use pure mathtext/plain font for title without raw \texttt
panels = [
    ("xxz_n6", r"(a) XXZ spin chain ($N=6$)", (0.018, 0.055)),
    ("fakelagos_n7", r"(b) FakeLagosV2 ($N=7$)", (0.044, 0.095)),
]

for idx, (task, title, ylim) in enumerate(panels):
    ax = axes[idx]
    sub = [r for r in rows if r["task"] == task]
    ss_val = float(sub[0]["steady_state_td"])
    ax.axhline(ss_val, color="#475569", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(
        180 if idx == 0 else 4500, ss_val + (0.0012 if idx == 0 else 0.0018),
        f"Steady-state ref. ({ss_val:.4f})",
        fontsize=8.5, color="#334155", ha="left", va="bottom",
    )

    by_m = {r["model"]: r for r in sub}
    for m, (col, mk, ms) in styles.items():
        if m not in by_m:
            continue
        r = by_m[m]
        xp = float(r["n_params"])
        yv = float(r["extrap_td"])
        ci = float(r["ci95"])
        ax.errorbar(
            xp, yv, yerr=ci, fmt=mk, markersize=ms, color=col, ecolor=col,
            elinewidth=1.2, capsize=2.8, markeredgecolor="#111827", markeredgewidth=0.45,
            label=m if idx == 0 else None, zorder=4,
        )

    if idx == 0:
        r_qin = by_m["QIN"]
        qk.ortho_callout(
            ax, r"QIN ($416$ params)" + "\n" + r"$165\times$ smaller",
            xy=(float(r_qin["n_params"]), float(r_qin["extrap_td"])),
            xytext=(900, 0.0495), color=OI["blue"], mode="hv", fontsize=8.5,
        )
    else:
        r_qin = by_m["QIN"]
        r_node = by_m["NODE-MPNN"]
        qk.ortho_callout(
            ax, "QIN (2,880 params)\n0.0673 D",
            xy=(float(r_qin["n_params"]), float(r_qin["extrap_td"])),
            xytext=(4800, 0.0870), color=OI["blue"], mode="vh", fontsize=8.5,
        )
        qk.add_clean_lateral_callout(
            ax,
            xy=(float(r_node["n_params"]), float(r_node["extrap_td"])),
            xytext=(24000, float(r_node["extrap_td"]) - 0.0005),
            text="NODE-MPNN\n0.0548 D",
            color=OI["black"], side="left", shrinkB=6.5, fontsize=8.5,
        )

    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(120 if idx == 0 else 1000, 180000)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Trainable parameters (log scale)")
    ax.set_ylabel("Mean extrapolation trace distance D" if idx == 0 else "")
    ax.set_title(title)
    qk.style_axes(ax)

handles, labels = axes[0].get_legend_handles_labels()
qk.place_top_legend(fig, handles, labels, ncol=5, y=0.86, top_margin=0.82, fontsize=9.0, columnspacing=0.9, handletextpad=0.35)

qk.export_figure(
    fig, OUT, "fig3", overleaf_pdf=OVERLEAF_PDF,
    source_csvs=[OUT / "plot_data.csv"], preset="ieee_journal", dpi=600,
    notes="V2 IEEE STIX figure for parameter count vs. extrapolation error on XXZ and FakeLagosV2.",
)
print("Generated V2 fig3")
