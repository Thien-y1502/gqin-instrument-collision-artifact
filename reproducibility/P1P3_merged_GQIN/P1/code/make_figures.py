"""Figures from plot-ready CSVs in results/analysis (PDF + PNG)."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A, FIG = "../results/analysis", "../figures"
STYLE = {  # color, marker, linestyle
    "QIN": ("#1f4e9c", "o", "-"), "QIN-fixed": ("#6a9fd8", "s", "--"), "QIN-free": ("#9b59b6", "^", ":"),
    "QIN-herald": ("#2a9d8f", "D", "-."), "QIN-value": ("#8ecae6", "v", "--"), "LocalKraus": ("#7f7f7f", "x", ":"),
    "MPNN": ("#d62728", "P", "-"), "MPNN-proj": ("#ff7f0e", "*", "--"), "GRU-MPNN": ("#8c564b", "h", "-."),
    "NODE-MPNN": ("#e377c2", "<", ":"), "Transformer": ("#bcbd22", ">", "-"), "Persistence": ("#333333", ".", ":"),
}
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3})


def curves(ds, split, models, fname, ktr):
    df = pd.read_csv(f"{A}/curve_{ds}_{split}.csv")
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for m in models:
        d = df[df.model == m]
        if d.empty:
            continue
        c, mk, ls = STYLE[m]
        ax.plot(d.k, d.mean_td, color=c, marker=mk, ls=ls, markevery=max(1, len(d) // 8), label=m)
        ax.fill_between(d.k, d.mean_td - d.ci95, d.mean_td + d.ci95, color=c, alpha=0.15, lw=0)
    ax.axvline(ktr, color="k", lw=0.6, ls=":")
    ax.set_xlabel("rollout step k")
    ax.set_ylabel("mean trace distance")
    ax.legend(fontsize=6, ncol=2, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/{fname}.{ext}", dpi=300)
    plt.close(fig)


def certificate(ds, fname):
    df = pd.read_csv(f"{A}/certificate_curves.csv")
    d = df[(df.dataset == ds) & (df.model == "QIN")].groupby("k").mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(d.k, d.mean_dinf_error, "o-", color="#1f4e9c", label="realised error $e_T$")
    ax.plot(d.k, d.mean_bound_Lup, "s--", color="#d62728", label="certified bound ($L_{up}$)")
    ax.plot(d.k, d.mean_bound_Lest, "d-.", color="#2a9d8f", label="bound with estimated $L$")
    ax.plot(d.k, d.mean_bound_Lemp, "^:", color="#ff7f0e", label="bound with empirical $L$")
    ax.set_yscale("log")
    ax.set_xlabel("rollout step T")
    ax.set_ylabel(r"$d_\infty$ error")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/{fname}.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    s = json.load(open(f"{A}/summary.json"))
    main = ["QIN", "QIN-fixed", "LocalKraus", "MPNN", "MPNN-proj", "GRU-MPNN", "NODE-MPNN", "Transformer"]
    abl = ["QIN", "QIN-fixed", "QIN-value", "QIN-free", "QIN-herald", "LocalKraus"]
    for key, v in s.items():
        ds, split = key.split("/")
        curves(ds, split, main, f"curves_{ds}_{split}", v["K_train"])
        curves(ds, split, abl, f"ablation_{ds}_{split}", v["K_train"])
    if os.path.exists(f"{A}/certificate_curves.csv"):
        for ds in ["spin_R1", "device_lagos"]:
            certificate(ds, f"certificate_{ds}")
