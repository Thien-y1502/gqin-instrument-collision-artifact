"""Aggregate test metrics, seed-level CIs, paired bootstrap vs QIN with Holm correction, plot-ready CSVs."""
import glob
import sys
import json
import os
import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
RES, DATA, OUT = "../results", "../data", "../results/analysis"
MODELS = ["QIN", "QIN-herald", "QIN-fixed", "QIN-value", "QIN-free", "LocalKraus",
          "MPNN", "MPNN-proj", "GRU-MPNN", "NODE-MPNN", "Transformer", "Persistence", "MeanField"]
COMPARATORS = ["QIN-herald", "QIN-fixed", "QIN-value", "QIN-free", "LocalKraus",
               "MPNN", "MPNN-proj", "GRU-MPNN", "NODE-MPNN", "Transformer", "Persistence", "MeanField"]


def tci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def per_traj_metrics(pred, true, Ktr):
    td = 0.5 * np.linalg.norm(pred - true, axis=-1)  # [B, K+1, n]
    norms = np.linalg.norm(pred[:, 1:], axis=-1)
    with np.errstate(invalid="ignore"):
        return dict(
            extrap=td[:, Ktr + 1:].mean((1, 2)),
            inhor=td[:, 1:Ktr + 1].mean((1, 2)),
            final=td[:, -1].mean(1),
            zmae=np.abs(pred[:, 1:, :, 2] - true[:, 1:, :, 2]).mean((1, 2)),
            invalid=(norms > 1 + 1e-6).mean((1, 2)),
            excess=np.clip(norms - 1, 0, None).mean((1, 2)),
            curve=td.mean(2),  # [B, K+1]
        )


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def paired_bootstrap(a, b, n=10000, seed=0):
    """a, b: per-trajectory metrics (seed-averaged). Returns mean diff (a-b), CI, two-sided p, relative effect."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), (n, len(d)))
    bm = d[idx].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    p = 2 * min((bm >= 0).mean(), (bm <= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(max(p, 1.0 / n)), float(d.mean() / b.mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for ds in ["spin_R1", "device_lagos"]:
        meta = json.load(open(f"{DATA}/{ds}.json"))
        Ktr = meta["K_train"]
        truth = np.load(f"{DATA}/{ds}.npz")
        splits = [k for k in truth.files if k.startswith("test")]
        for split in splits:
            true = truth[split]
            key = f"{ds}/{split}"
            rows, pertraj, curves = {}, {}, {}
            for m in MODELS:
                files = sorted(glob.glob(f"{RES}/{ds}/{m}/seed*.npz"))
                if not files:
                    continue
                seed_vals, trajs, cs = {}, [], []
                fails = 0
                for f in files:
                    P = np.load(f)[split]
                    if not np.all(np.isfinite(P)):
                        fails += 1
                    mt = per_traj_metrics(P, true, Ktr)
                    for k in ["extrap", "inhor", "final", "zmae", "invalid", "excess"]:
                        seed_vals.setdefault(k, []).append(np.nanmean(mt[k]))
                    trajs.append(mt["extrap"])
                    cs.append(np.nanmean(mt["curve"], 0))
                js = [json.load(open(f.replace(".npz", ".json"))) for f in files]
                rows[m] = {k: tci(v) for k, v in seed_vals.items()}
                rows[m]["n_seeds"] = len(files)
                rows[m]["nonfinite_runs"] = fails
                rows[m]["n_params"] = js[0]["n_params"]
                rows[m]["lr"] = js[0]["lr"]
                rows[m]["train_time_s"] = tci([j["train_time_s"] for j in js])
                rows[m]["rollout_time_s"] = tci([j[f"{split}_rollout_time_s"] for j in js])
                pertraj[m] = np.nanmean(np.stack(trajs), 0)
                curves[m] = np.stack(cs)
            # paired comparisons vs QIN (primary metric)
            comps = []
            if "QIN" in pertraj:
                names = [c for c in COMPARATORS if c in pertraj]
                res = [paired_bootstrap(pertraj["QIN"], pertraj[c]) for c in names]
                adj = holm([r[3] for r in res])
                comps = [dict(comparator=c, diff_QIN_minus=r[0], ci_lo=r[1], ci_hi=r[2], p=r[3], p_holm=float(a), rel_effect=r[4])
                         for c, r, a in zip(names, res, adj)]
            summary[key] = dict(rows=rows, comparisons=comps, K_train=Ktr)
            # plot-ready CSV of error curves (mean and t-CI over seeds)
            with open(f"{OUT}/curve_{ds}_{split}.csv", "w") as fh:
                fh.write("model,k,mean_td,ci95\n")
                for m, c in curves.items():
                    for k in range(c.shape[1]):
                        mu, ci = tci(c[:, k])
                        fh.write(f"{m},{k},{mu:.6g},{ci:.6g}\n")
    json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
    # human-readable tables
    lines = []
    for key, s in summary.items():
        lines.append(f"\n## {key}  (K_train={s['K_train']})\n")
        lines.append("| model | params | lr | extrap TD | in-horizon TD | final TD | <Z> MAE | invalid frac | seeds |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m, r in sorted(s["rows"].items(), key=lambda kv: kv[1]["extrap"][0]):
            f = lambda k: f"{r[k][0]:.4f} ± {r[k][1]:.4f}"
            lines.append(f"| {m} | {r['n_params']} | {r['lr']:g} | {f('extrap')} | {f('inhor')} | {f('final')} | {f('zmae')} | "
                         f"{r['invalid'][0]:.3f} | {r['n_seeds']} (nonfinite {r['nonfinite_runs']}) |")
        if s["comparisons"]:
            lines.append("\n| QIN vs | mean diff (QIN−comp) | 95% CI | rel. effect | p (Holm) |")
            lines.append("|---|---|---|---|---|")
            for c in s["comparisons"]:
                lines.append(f"| {c['comparator']} | {c['diff_QIN_minus']:+.4f} | [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] | "
                             f"{100*c['rel_effect']:+.1f}% | {c['p_holm']:.4f} |")
    open(f"{OUT}/tables.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
