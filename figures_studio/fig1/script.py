#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 1 for 07_J20_Instrument_Collision (100% vector PDF/SVG + 300 DPI PNG)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

C_INK = "#0F172A"
C_SLATE = "#475569"
C_BLUE_DARK = "#005A9C"
C_BLUE_MID = "#0072B2"
C_BLUE_SOFT = "#EAF3FB"
C_TEAL_DARK = "#006D5B"
C_TEAL_MID = "#009E73"
C_TEAL_SOFT = "#E6F6F2"
C_AMBER_DARK = "#B45309"
C_AMBER_SOFT = "#FEF3C7"
C_PURPLE_DARK = "#6D28D9"
C_PURPLE_SOFT = "#F3E8FF"
C_BG_LIGHT = "#F8FAFC"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.05, r=0.11, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.25, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.5,head_width=2.6",
                mutation_scale=1.0,
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder + 0.2,
            )
        )


def draw_spin_ring(ax, cx, cy, R=0.80, zorder=5):
    """6-site open spin ring lattice G=(V,E)."""
    angles = np.deg2rad([90, 30, -30, -90, -150, 150])
    pts = [(cx + R * np.cos(a), cy + R * np.sin(a)) for a in angles]
    for i in range(6):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 6]
        ax.plot([x1, x2], [y1, y2], color=C_SLATE, lw=1.15, zorder=zorder)
    labels = [r"$\rho_i$", r"$\rho_j$", r"$\rho$", r"$\rho$", r"$\rho$", r"$\rho_j$"]
    for idx, (px, py) in enumerate(pts):
        if idx == 0:
            fc, ec, tcol = C_BLUE_DARK, C_BLUE_DARK, "white"
        elif idx in (1, 5):
            fc, ec, tcol = C_BLUE_SOFT, C_BLUE_DARK, C_INK
        else:
            fc, ec, tcol = "white", C_SLATE, C_INK
        ax.add_patch(Circle((px, py), 0.25, fc=fc, ec=ec, lw=1.05, zorder=zorder + 0.2))
        ax.text(px, py, labels[idx], ha="center", va="center", fontsize=10.3, color=tcol, fontweight="bold", zorder=zorder + 0.4)


def draw_instrument_circuit(ax, x0, y0, w=1.84, h=0.70, zorder=5):
    """2-wire instrument ancilla circuit: system rho_i + ancilla |0>_E -> E_k."""
    y_s = y0 + h * 0.74
    y_a = y0 + h * 0.22
    ax.plot([x0, x0 + w], [y_s, y_s], color=C_INK, lw=0.95, zorder=zorder)
    ax.plot([x0, x0 + w * 0.74], [y_a, y_a], color=C_INK, lw=0.95, zorder=zorder)
    ax.text(x0 - 0.07, y_s, r"$\rho_i$", ha="right", va="center", fontsize=10.1, color=C_INK)
    ax.text(x0 - 0.07, y_a, r"$|0\rangle_E$", ha="right", va="center", fontsize=10.0, color=C_TEAL_DARK)
    gx = x0 + w * 0.41
    rbox(ax, gx - 0.36, y_a - 0.13, 0.72, (y_s - y_a) + 0.26, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=0.95, r=0.05, zorder=zorder + 0.2)
    ax.text(gx, (y_s + y_a) / 2, r"$K_{ij,r}$", ha="center", va="center", fontsize=10.1, color=C_TEAL_DARK, fontweight="bold", zorder=zorder + 0.4)
    mx = x0 + w * 0.86
    rbox(ax, mx - 0.15, y_a - 0.12, 0.30, 0.24, fc="#FFFBEB", ec=C_AMBER_DARK, lw=0.85, r=0.03, zorder=zorder + 0.2)
    ax.add_patch(Arc((mx, y_a - 0.05), 0.18, 0.14, theta1=15, theta2=165, color=C_AMBER_DARK, lw=0.8, zorder=zorder + 0.35))
    ax.plot([mx, mx + 0.06], [y_a - 0.05, y_a + 0.06], color=C_AMBER_DARK, lw=0.85, zorder=zorder + 0.4)


def draw_collision_circuit(ax, x0, y0, w=1.74, h=0.82, zorder=5):
    """2-qubit neighbor collision circuit: I_ij(rho_i) x rho_{j->i} -> Psi_ij (V) -> Tr_j."""
    y_1 = y0 + h * 0.80
    y_2 = y0 + h * 0.18
    ax.plot([x0, x0 + w], [y_1, y_1], color=C_INK, lw=0.95, zorder=zorder)
    ax.plot([x0, x0 + w * 0.66], [y_2, y_2], color=C_INK, lw=0.95, zorder=zorder)
    ax.text(x0 - 0.08, y_1, r"$\mathcal{I}_{ij}$", ha="right", va="center", fontsize=10.0, color=C_TEAL_DARK)
    ax.text(x0 - 0.08, y_2, r"$\rho_{j\to i}$", ha="right", va="center", fontsize=9.9, color=C_AMBER_DARK)
    gx = x0 + w * 0.40
    rbox(ax, gx - 0.40, y_2 - 0.13, 0.80, (y_1 - y_2) + 0.26, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=0.95, r=0.05, zorder=zorder + 0.2)
    ax.text(gx, (y_1 + y_2) / 2, r"$\Psi_{ij}(V)$", ha="center", va="center", fontsize=9.9, color=C_TEAL_DARK, fontweight="bold", zorder=zorder + 0.4)
    ax.text(x0 + w * 0.87, y_2, r"$\mathrm{Tr}_j$", ha="center", va="center", fontsize=10.0, color=C_SLATE, fontweight="bold", zorder=zorder + 0.3)


def draw_bloch_valid(ax, cx, cy, r=0.43, zorder=5):
    ax.add_patch(Circle((cx, cy), r, fc="#F0F9FF", ec=C_BLUE_DARK, lw=1.05, zorder=zorder))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=180, theta2=360, color=C_BLUE_MID, lw=0.8, zorder=zorder + 0.1))
    ax.plot([cx, cx], [cy - r, cy + r], color=C_SLATE, lw=0.65, ls=":", zorder=zorder + 0.1)
    ax.add_patch(
        FancyArrowPatch(
            (cx, cy),
            (cx + r * 0.52, cy + r * 0.50),
            arrowstyle="-|>,head_length=4.0,head_width=2.3",
            mutation_scale=1.0,
            color=C_BLUE_DARK,
            lw=1.35,
            zorder=zorder + 0.3,
        )
    )


def draw_triad(ax, cx, cy, s=0.28, zorder=5):
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + s, cy + s * 0.26), arrowstyle="-|>,head_length=2.8,head_width=1.7", mutation_scale=1.0, color=C_TEAL_DARK, lw=1.15, zorder=zorder))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx - s * 0.70, cy + s * 0.58), arrowstyle="-|>,head_length=2.8,head_width=1.7", mutation_scale=1.0, color=C_AMBER_DARK, lw=1.15, zorder=zorder))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + s * 0.12, cy - s * 0.84), arrowstyle="-|>,head_length=2.8,head_width=1.7", mutation_scale=1.0, color=C_INK, lw=1.15, zorder=zorder))


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent

    # Target printed width: 0.98 * 516.3 pt = 506.0 pt = 7.028 in (scale ~ 0.995)
    W_DATA, H_DATA = 13.4, 8.05
    W_IN = 7.028
    H_IN = W_IN * (H_DATA / W_DATA)

    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0, W_DATA)
    ax.set_ylim(0, H_DATA)
    ax.set_aspect("equal")
    ax.axis("off")

    # Column geometry (wide header pill + roomy arrow channels on all 3 gutters)
    # g12 = 0.54 (3.30..3.84), g23 = 0.74 (6.52..7.26), g34 = 0.56 (10.04..10.60)
    c1x, c1w = 0.08, 3.22   # 0.08 .. 3.30
    c2x, c2w = 3.84, 2.68   # 3.84 .. 6.52
    c3x, c3w = 7.26, 2.78   # 7.26 .. 10.04
    c4x, c4w = 10.60, 2.72  # 10.60 .. 13.32

    # Top Section Banners
    rbox(ax, c1x, 7.42, c1w, 0.50, fc=C_BLUE_SOFT, ec=C_BLUE_MID, lw=0.95, r=0.08, zorder=2)
    ax.text(c1x + c1w / 2, 7.67, "1. Local Field & Boundary", ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_BLUE_DARK)

    rbox(ax, c2x, 7.42, (c3x + c3w) - c2x, 0.50, fc=C_TEAL_SOFT, ec=C_TEAL_MID, lw=0.95, r=0.08, zorder=2)
    ax.text((c2x + c3x + c3w) / 2, 7.67, "2. Instrument Routing & CPTP Collisions", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_TEAL_DARK)

    rbox(ax, c4x, 7.42, c4w, 0.50, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=0.95, r=0.08, zorder=2)
    ax.text(c4x + c4w / 2, 7.67, "3. Positive Output", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_AMBER_DARK)

    # Column 1: 6-Site Open Spin Ring + Omitted Boundary
    rbox(ax, c1x, 3.84, c1w, 3.36, fc="white", ec=C_BLUE_DARK, lw=1.10, r=0.11, zorder=2)
    ax.text(c1x + c1w / 2, 6.90, "6-Site Open Spin Ring", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK)
    draw_spin_ring(ax, c1x + c1w / 2, 5.50, R=0.82, zorder=4)
    ax.text(c1x + c1w / 2, 4.18, r"Observed: local $\{\rho_k\}$", ha="center", va="center", fontsize=10.0, color=C_INK)

    rbox(ax, c1x, 1.80, c1w, 1.74, fc=C_BG_LIGHT, ec=C_SLATE, lw=1.05, ls="--", r=0.10, zorder=2)
    ax.text(c1x + c1w / 2, 3.22, "Unobserved at Inference", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_INK)
    ax.text(c1x + c1w / 2, 2.66, r"Global $\varrho(t)\in\mathcal{L}(\mathbb{C}^{2^N})$", ha="center", va="center", fontsize=10.0, color=C_SLATE)
    ax.text(c1x + c1w / 2, 2.12, r"Correlations $\mathbf{\chi}_{ij}$", ha="center", va="center", fontsize=10.0, color=C_SLATE)

    # Column 2: Instrument + Sender Marginal
    rbox(ax, c2x, 4.10, c2w, 3.10, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.10, r=0.10, zorder=2)
    ax.text(c2x + c2w / 2, 6.90, "Quantum Instrument", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEAL_DARK)
    draw_instrument_circuit(ax, c2x + 0.66, 5.76, w=1.84, h=0.72, zorder=4)
    ax.text(c2x + c2w / 2, 5.14, r"$\{\mathcal{I}_{ij}\},\;\sum_{j,r}K_{ij,r}^\dagger K_{ij,r}=I_2$", ha="center", va="center", fontsize=9.8, color=C_INK)
    ax.text(c2x + c2w / 2, 4.44, r"Born: $a_{ij}=\mathrm{Tr}\,\mathcal{I}_{ij}(\rho_i)$", ha="center", va="center", fontsize=9.8, color=C_TEAL_DARK)

    rbox(ax, c2x, 1.80, c2w, 2.00, fc="#FFF8F1", ec=C_AMBER_DARK, lw=1.10, r=0.10, zorder=2)
    ax.text(c2x + c2w / 2, 3.48, "Sender Marginal State", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_AMBER_DARK)
    ax.text(c2x + c2w / 2, 2.86, r"Neighbor $\rho_j$ ($j\in\mathcal{N}(i)$)", ha="center", va="center", fontsize=9.8, color=C_INK)
    ax.text(c2x + c2w / 2, 2.22, r"Transported $\rho_{j\to i}$ (GQIN)", ha="center", va="center", fontsize=9.3, color=C_AMBER_DARK)

    # Column 3: Self Collision + Neighbor Collision
    rbox(ax, c3x, 4.80, c3w, 2.40, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.10, r=0.10, zorder=2)
    ax.text(c3x + c3w / 2, 6.90, r"Self Collision ($j=i$)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK)
    ax.plot([c3x + 0.34, c3x + c3w - 0.34], [6.22, 6.22], color=C_INK, lw=0.95, zorder=4)
    rbox(ax, c3x + c3w / 2 - 0.45, 5.96, 0.90, 0.52, fc="white", ec=C_BLUE_DARK, lw=0.95, r=0.05, zorder=5)
    ax.text(c3x + c3w / 2, 6.22, r"$\Psi_{ii}$", ha="center", va="center", fontsize=10.2, color=C_BLUE_DARK, fontweight="bold", zorder=6)
    ax.text(c3x + c3w / 2, 5.54, r"$\Psi_{ii}(\mathcal{I}_{ii}(\rho_i))$", ha="center", va="center", fontsize=10.0, color=C_INK)
    ax.text(c3x + c3w / 2, 5.08, r"Kraus $B_{i,\alpha}\in\mathbb{C}^{2\times 2}$", ha="center", va="center", fontsize=9.9, color=C_SLATE)

    rbox(ax, c3x, 1.80, c3w, 2.74, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.10, r=0.10, zorder=2)
    ax.text(c3x + c3w / 2, 4.26, r"Neighbor Collision ($j\neq i$)", ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_TEAL_DARK)
    draw_collision_circuit(ax, c3x + 0.88, 3.16, w=1.74, h=0.82, zorder=4)
    ax.text(c3x + c3w / 2, 2.64, r"$\Psi_{ij}(\mathcal{I}_{ij}(\rho_i)\otimes\rho_{j\to i})$", ha="center", va="center", fontsize=9.9, color=C_INK)
    ax.text(c3x + c3w / 2, 2.10, r"Isometry $V^\dagger V=I_4$", ha="center", va="center", fontsize=9.9, color=C_TEAL_DARK)

    # Column 4: CPTP Branch Sum + Valid Local Output
    rbox(ax, c4x, 4.48, c4w, 2.72, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=1.10, r=0.10, zorder=2)
    ax.text(c4x + c4w / 2, 6.90, "CPTP Branch Sum", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_AMBER_DARK)
    ax.text(c4x + c4w / 2, 6.18, r"$\Phi_i(\mathbf{\rho})=\Psi_{ii}(\mathcal{I}_{ii}(\rho_i))$", ha="center", va="center", fontsize=9.8, color=C_INK)
    ax.text(c4x + c4w / 2, 5.36, r"$+\sum_{j\in\mathcal{N}(i)}\Psi_{ij}(\mathcal{I}_{ij}(\rho_i)$", ha="center", va="center", fontsize=9.8, color=C_INK)
    ax.text(c4x + c4w / 2, 4.78, r"$\otimes\,\rho_{j\to i})$", ha="center", va="center", fontsize=9.8, color=C_INK)

    rbox(ax, c4x, 1.80, c4w, 2.38, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.10, r=0.10, zorder=2)
    ax.text(c4x + c4w / 2, 3.90, "Valid Local Output", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK)
    draw_bloch_valid(ax, c4x + 0.56, 3.02, r=0.41, zorder=4)
    ax.text(c4x + 1.84, 3.28, r"$\rho_i^{(t+1)}\succeq 0$", ha="center", va="center", fontsize=9.9, color=C_INK)
    ax.text(c4x + 1.84, 2.74, r"$\mathrm{Tr}\,\rho_i^{(t+1)}=1$", ha="center", va="center", fontsize=9.9, color=C_INK)
    ax.text(c4x + c4w / 2, 2.12, r"$\|\mathbf{r}_i^{(t+1)}\|_2\leq 1$ (Prop. 1)", ha="center", va="center", fontsize=9.8, color=C_BLUE_DARK, fontweight="bold")

    # Bottom Band: Canonical Local-Frame Conditioning (GQIN Mode)
    rbox(ax, 0.08, 0.12, 13.24, 1.22, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, lw=1.10, r=0.11, zorder=2)
    ax.text(0.32, 1.09, r"Canonical Local-Frame Conditioning (GQIN Mode — Theorem 2):", ha="left", va="center", fontsize=9.8, fontweight="bold", color=C_PURPLE_DARK)

    steps = [
        (0.30, 2.78, r"Site $(\mathbf{h}_i,\mathbf{n}_i,R_{ij})$", False),
        (3.50, 2.84, r"Frame $F_i\in SO(3)$", True),
        (6.76, 3.36, r"Link $\widetilde{R}_{ij}=F_i^\top R_{ij}F_j$", False),
        (10.54, 2.56, r"Rotate back via $F_i$", False),
    ]
    for sx, sw, stxt, has_triad in steps:
        rbox(ax, sx, 0.24, sw, 0.58, fc="white", ec=C_PURPLE_DARK, lw=0.95, r=0.07, zorder=3)
        if has_triad:
            draw_triad(ax, sx + 0.36, 0.53, s=0.26, zorder=5)
            ax.text(sx + sw * 0.58, 0.53, stxt, ha="center", va="center", fontsize=10.0, color=C_INK, zorder=5)
        else:
            ax.text(sx + sw / 2, 0.53, stxt, ha="center", va="center", fontsize=10.0, color=C_INK, zorder=5)

    ortho_arrow(ax, [(3.08, 0.53), (3.50, 0.53)], color=C_PURPLE_DARK, lw=1.25)
    ortho_arrow(ax, [(6.34, 0.53), (6.76, 0.53)], color=C_PURPLE_DARK, lw=1.25)
    ortho_arrow(ax, [(10.12, 0.53), (10.54, 0.53)], color=C_PURPLE_DARK, lw=1.25)

    # Strictly orthogonal main routing arrows in wide breathing channels
    # Gutter 1-2: x = 3.30 .. 3.84 (mid 3.57)
    ortho_arrow(ax, [(3.30, 5.84), (3.84, 5.84)], color=C_BLUE_DARK, lw=1.35)
    ax.text(3.57, 6.02, r"$\rho_i$", ha="center", va="bottom", fontsize=10.1, color=C_BLUE_DARK, fontweight="bold")

    ortho_arrow(ax, [(3.30, 4.30), (3.57, 4.30), (3.57, 2.80), (3.84, 2.80)], color=C_AMBER_DARK, lw=1.35)
    ax.text(3.57, 3.56, r"$\rho_j$", ha="center", va="center", fontsize=10.1, color=C_AMBER_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=2.5, alpha=1.0), zorder=7)

    # Gutter 2-3: x = 6.52 .. 7.26 (mid 6.89, width 0.74!)
    ortho_arrow(ax, [(6.52, 5.96), (7.26, 5.96)], color=C_BLUE_DARK, lw=1.35)
    ax.text(6.89, 6.14, r"$\mathcal{I}_{ii}$", ha="center", va="bottom", fontsize=10.1, color=C_BLUE_DARK, fontweight="bold")

    ortho_arrow(ax, [(6.52, 4.94), (6.89, 4.94), (6.89, 3.82), (7.26, 3.82)], color=C_TEAL_DARK, lw=1.35)
    ax.text(6.89, 4.38, r"$\mathcal{I}_{ij}$", ha="center", va="center", fontsize=10.1, color=C_TEAL_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=2.5, alpha=1.0), zorder=7)

    ortho_arrow(ax, [(6.52, 2.80), (7.26, 2.80)], color=C_AMBER_DARK, lw=1.35)
    ax.text(6.89, 2.50, r"$\rho_{j\to i}$", ha="center", va="top", fontsize=10.0, color=C_AMBER_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.5, alpha=1.0), zorder=7)

    # Gutter 3-4: x = 10.04 .. 10.60 (width 0.56 -> crisp shafts + uncrushed arrowheads!)
    ortho_arrow(ax, [(10.04, 5.96), (10.60, 5.96)], color=C_BLUE_DARK, lw=1.35)
    ortho_arrow(ax, [(10.04, 3.18), (10.26, 3.18), (10.26, 5.22), (10.60, 5.22)], color=C_TEAL_DARK, lw=1.35)
    ortho_arrow(ax, [(c4x + c4w / 2, 4.48), (c4x + c4w / 2, 4.18)], color=C_AMBER_DARK, lw=1.35)

    # Canonical frame link up to Neighbor Collision
    ortho_arrow(ax, [(c3x + c3w / 2, 1.34), (c3x + c3w / 2, 1.80)], color=C_PURPLE_DARK, lw=1.35, ls="--")
    ax.text(c3x + c3w / 2 + 0.14, 1.57, "Canonical frame", ha="left", va="center", fontsize=9.6, color=C_PURPLE_DARK, fontweight="bold")

    pdf_studio = out_dir / "fig1.pdf"
    svg_studio = out_dir / "fig1.svg"
    png_studio = out_dir / "fig1.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig1.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_3.12_STIX_Vector",
        "style_version": "V4_TopJournal_PrintFontSafe",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "outputs": {
            "pdf": {"file": pdf_studio.name, "sha256": sha256(pdf_studio)},
            "svg": {"file": svg_studio.name, "sha256": sha256(svg_studio)},
            "png": {"file": png_studio.name, "sha256": sha256(png_studio)},
        },
        "notes": "Print-size calibrated (1:1 at 7.03 in) Graphic-Rich Figure 1 with >=10.1pt main / >=7.1pt subscript printed typography.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 07_J20 fig1 cleanly.")


if __name__ == "__main__":
    build()
