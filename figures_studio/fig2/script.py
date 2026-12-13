#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 2 for 07_J20_Instrument_Collision (100% vector PDF/SVG + 300 DPI PNG)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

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
C_BLUE_SOFT = "#EAF3FB"
C_TEAL_DARK = "#006D5B"
C_TEAL_SOFT = "#E6F6F2"
C_AMBER_DARK = "#B45309"
C_AMBER_SOFT = "#FEF3C7"
C_RED_DARK = "#B91C1C"
C_RED_SOFT = "#FEE2E2"
C_PURPLE_DARK = "#6D28D9"
C_PURPLE_SOFT = "#F3E8FF"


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


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.35, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.6,head_width=2.7",
                mutation_scale=1.0,
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder + 0.2,
            )
        )


def draw_frame_circle(ax, cx, cy, r=0.58, angle_deg=0, label=r"$F_1$", zorder=4):
    ax.add_patch(Circle((cx, cy), r, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.10, zorder=zorder))
    a = np.deg2rad(angle_deg)
    ocx, ocy = cx, cy + 0.14
    vecs = [
        (a + 0.15, C_TEAL_DARK),
        (a + 1.35, C_INK),
        (a + 2.55, C_AMBER_DARK),
    ]
    for ang, col in vecs:
        ax.add_patch(
            FancyArrowPatch(
                (ocx, ocy),
                (ocx + r * 0.56 * np.cos(ang), ocy + r * 0.56 * np.sin(ang)),
                arrowstyle="-|>,head_length=3.0,head_width=1.8",
                mutation_scale=1.0,
                color=col,
                lw=1.25,
                zorder=zorder + 0.3,
            )
        )
    ax.text(
        cx,
        cy - r * 0.64,
        label,
        ha="center",
        va="center",
        fontsize=10.2,
        color=C_INK,
        fontweight="bold",
        bbox=dict(fc=C_BLUE_SOFT, ec="none", pad=0.35),
        zorder=zorder + 0.4,
    )


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent

    # Target printed width: 0.96 * 516.4 pt = 495.7 pt = 6.885 in (scale ~ 0.995)
    W_DATA, H_DATA = 12.4, 6.05
    W_IN = 6.885
    H_IN = W_IN * (H_DATA / W_DATA)

    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0, W_DATA)
    ax.set_ylim(0, H_DATA)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Oriented Ring, Local Frames & Loop Holonomy
    # =========================================================================
    ax.text(2.42, 5.76, "(a) Oriented ring, frames & holonomy", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_INK)

    c_coords = {
        1: (1.08, 4.42, 0, r"$F_1$"),
        2: (3.76, 4.42, 55, r"$F_2$"),
        3: (3.76, 1.66, 130, r"$F_3$"),
        4: (1.08, 1.66, 220, r"$F_4$"),
    }
    R_C = 0.58
    for k, (cx, cy, ang, lbl) in c_coords.items():
        draw_frame_circle(ax, cx, cy, r=R_C, angle_deg=ang, label=lbl, zorder=4)

    ortho_arrow(ax, [(1.08 + R_C, 4.42), (3.76 - R_C, 4.42)], color=C_BLUE_DARK, lw=1.45)
    ax.text(2.42, 4.58, r"$R_{12}$", ha="center", va="bottom", fontsize=10.3, color=C_BLUE_DARK, fontweight="bold")
    ortho_arrow(ax, [(3.76, 4.42 - R_C), (3.76, 1.66 + R_C)], color=C_BLUE_DARK, lw=1.45)
    ax.text(3.92, 3.04, r"$R_{23}$", ha="left", va="center", fontsize=10.3, color=C_BLUE_DARK, fontweight="bold")
    ortho_arrow(ax, [(3.76 - R_C, 1.66), (1.08 + R_C, 1.66)], color=C_BLUE_DARK, lw=1.45)
    ax.text(2.42, 1.48, r"$R_{34}$", ha="center", va="top", fontsize=10.3, color=C_BLUE_DARK, fontweight="bold")
    ortho_arrow(ax, [(1.08, 1.66 + R_C), (1.08, 4.42 - R_C)], color=C_BLUE_DARK, lw=1.45)
    ax.text(0.92, 3.04, r"$R_{41}$", ha="right", va="center", fontsize=10.3, color=C_BLUE_DARK, fontweight="bold")

    # Center Loop Holonomy card
    rbox(ax, 1.32, 2.58, 2.20, 0.94, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=1.05, r=0.09, zorder=3)
    ax.text(2.42, 3.26, "Loop Holonomy", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_AMBER_DARK)
    ax.text(2.42, 2.82, r"$W_1=R_{12}R_{23}R_{34}R_{41}$", ha="center", va="center", fontsize=10.2, color=C_INK)

    ax.text(2.42, 0.48, r"Triad $F_i=[\mathbf{e}_{1,i}\;\mathbf{e}_{2,i}\;\mathbf{e}_{3,i}]\in SO(3)$, state $\mathbf{r}_i$", ha="center", va="center", fontsize=10.1, color=C_INK)

    # =========================================================================
    # PANEL (b): Gauge Covariance vs. Transport-Free Obstruction
    # =========================================================================
    bx = 4.86
    bw = 7.42
    ax.text(bx + bw / 2, 5.76, "(b) Gauge covariance vs. transport-free obstruction", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_INK)

    # Top Header Box: Local Gauge Transformation Q_i in SO(3)
    rbox(ax, bx, 3.74, bw, 1.66, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, lw=1.10, r=0.11, zorder=2)
    ax.text(bx + bw / 2, 5.12, r"Local Gauge Transformation $Q_i\in SO(3)$ (Theorem 2)", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_PURPLE_DARK)
    ax.text(bx + bw / 2, 4.58, r"Site state & frame: $\mathbf{r}_i'=Q_i\mathbf{r}_i,\;F_i'=Q_iF_i \Rightarrow \widetilde{\mathbf{r}}_i'=\widetilde{\mathbf{r}}_i$", ha="center", va="center", fontsize=10.2, color=C_INK)
    ax.text(bx + bw / 2, 4.04, r"Edge & holonomy: $R_{ij}'=Q_iR_{ij}Q_j^\top,\;W_1'=Q_1W_1Q_1^\top$ ($\varphi$ inv.)", ha="center", va="center", fontsize=10.2, color=C_INK)

    # Orthogonal split to bottom cards
    cw = 3.58
    lx = bx
    rx = bx + bw - cw
    lcx = lx + cw / 2
    rcx = rx + cw / 2
    midx = bx + bw / 2
    ortho_arrow(ax, [(midx, 3.74), (midx, 3.44), (lcx, 3.44), (lcx, 3.14)], color=C_TEAL_DARK, lw=1.40)
    ortho_arrow(ax, [(midx, 3.74), (midx, 3.44), (rcx, 3.44), (rcx, 3.14)], color=C_RED_DARK, lw=1.40)

    # Bottom-Left Card: GQIN (With Link Transport)
    rbox(ax, lx, 0.16, cw, 2.98, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.15, r=0.11, zorder=2)
    ax.text(lcx, 2.86, "GQIN (With Link Transport)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_TEAL_DARK)
    ax.text(lcx, 2.42, r"Canonical $\widetilde{R}_{ij}=F_i^\top R_{ij}F_j$", ha="center", va="center", fontsize=10.2, color=C_INK)
    ax.text(lcx, 1.98, r"Equivariance err. $5.5\times 10^{-15}$", ha="center", va="center", fontsize=10.1, color=C_BLUE_DARK)

    # Visual flux-shift meter bar inside GQIN card (71.5% of exact)
    rbox(ax, lx + 0.18, 0.96, cw - 0.36, 0.76, fc="white", ec=C_TEAL_DARK, lw=0.85, r=0.06, zorder=3)
    bar_w = cw - 0.62
    rbox(ax, lx + 0.31, 1.07, bar_w * 0.715, 0.22, fc=C_TEAL_DARK, ec="none", r=0.03, zorder=4)
    ax.plot([lx + 0.31 + bar_w, lx + 0.31 + bar_w], [1.03, 1.33], color=C_INK, lw=1.1, ls="--", zorder=5)
    ax.text(lcx, 1.50, "Tracks 71.5% of flux shift", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEAL_DARK, zorder=5)
    ax.text(lcx, 0.66, r"$\varphi=\pi:\;D=0.04405$", ha="center", va="center", fontsize=10.1, color=C_INK, fontweight="bold")
    ax.text(lcx, 0.34, r"(Exact $D=0.06162$)", ha="center", va="center", fontsize=9.8, color=C_SLATE)

    # Bottom-Right Card: GQIN-noT (Transport-Free)
    rbox(ax, rx, 0.16, cw, 2.98, fc=C_RED_SOFT, ec=C_RED_DARK, lw=1.15, ls="--", r=0.11, zorder=2)
    ax.text(rcx, 2.86, "GQIN-noT (Transport-Free)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_RED_DARK)
    ax.text(rcx, 2.42, r"Discards $R_{ij}$ and $\widetilde{R}_{ij}$", ha="center", va="center", fontsize=10.2, color=C_INK)
    ax.text(rcx, 1.98, r"Blind to loop holonomy $W_1$", ha="center", va="center", fontsize=10.1, color=C_RED_DARK)

    # Visual 0% response bar inside GQIN-noT card
    rbox(ax, rx + 0.18, 0.96, cw - 0.36, 0.76, fc="white", ec=C_RED_DARK, lw=0.85, r=0.06, zorder=3)
    ax.plot([rx + 0.34, rx + 0.34], [1.06, 1.32], color=C_RED_DARK, lw=2.4, zorder=4)
    ax.text(rcx, 1.50, "Zero flux response (Prop. 7)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_RED_DARK, zorder=5)
    ax.text(rcx, 0.52, r"Error $\geq \frac{1}{2}D(\mathbf{\rho}^{(a)},\mathbf{\rho}^{(b)})$", ha="center", va="center", fontsize=10.2, color=C_INK, fontweight="bold")

    pdf_studio = out_dir / "fig2.pdf"
    svg_studio = out_dir / "fig2.svg"
    png_studio = out_dir / "fig2.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig2.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig2",
        "renderer": "Matplotlib_3.12_STIX_Vector",
        "style_version": "V4_TopJournal_PrintFontSafe",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "outputs": {
            "pdf": {"file": pdf_studio.name, "sha256": sha256(pdf_studio)},
            "svg": {"file": svg_studio.name, "sha256": sha256(svg_studio)},
            "png": {"file": png_studio.name, "sha256": sha256(png_studio)},
        },
        "notes": "Print-size calibrated (1:1 at 6.885 in) Graphic-Rich Figure 2 with >=10.0pt main / >=7.1pt subscript printed typography.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 07_J20 fig2 cleanly.")


if __name__ == "__main__":
    build()
