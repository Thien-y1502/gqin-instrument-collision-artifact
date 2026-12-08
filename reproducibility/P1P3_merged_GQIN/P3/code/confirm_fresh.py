"""DEV1 independent confirmation: a fresh test draw (80 systems, seed 20261027, same distribution and gauge
randomisation as the frozen test split), generated after the DEV1 entry and evaluated once with every frozen model
(including the post-hoc augmentation models). Usage: python confirm_fresh.py --run RUN_DIR --out CONF_DIR [--workers 4]"""
import argparse
import hashlib
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import p3gqin as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "data.npz")
    if not os.path.exists(path):
        rng = np.random.default_rng(20261027)
        systems = [P.sample_system(rng, 6) for _ in range(80)]
        r0s = [P.unit(rng, P.STATES * 6).reshape(P.STATES, 6, 3) for _ in range(80)]
        Qs = np.array([[P.haar_so3(rng) for _ in range(6)] for _ in range(80)])
        with Pool(a.workers) as pool:
            res = {k: arr for k, arr, _ in pool.imap_unordered(P.simulate, [(i, systems[i], r0s[i]) for i in range(80)])}
        D = {f"test_{k}": v for k, v in P.stack(systems).items()}
        D["test_r0"], D["test_traj"] = np.array(r0s), np.array([res[i] for i in range(80)])
        gs = [P.gauge(systems[i], np.concatenate([r0s[i][:, None], res[i]], 1), Qs[i]) for i in range(80)]
        for k in "R h n J g".split():
            D[f"testg_{k}"] = np.array([g[0][k] for g in gs])
        D["testg_r0"], D["testg_traj"] = np.array([g[1][:, 0] for g in gs]), np.array([g[1][:, 1:] for g in gs])
        np.savez_compressed(path, **D)
        json.dump(dict(sha256=hashlib.sha256(open(path, "rb").read()).hexdigest(), seed=20261027), open(os.path.join(a.out, "data_meta.json"), "w"))
    torch.set_num_threads(4)
    data = {p: P.load(a.out, p) for p in ("test", "testg")}
    models = [(m, s) for m in P.MODELS for s in P.SEEDS] + [("MeanField", 0)] + [(m + "+aug", s) for m in ("QIN-noneq", "MPNN") for s in P.SEEDS]
    TE = {}
    for name, s in models:
        base = name.replace("+aug", "")
        m = P.build(base)
        if base != "MeanField":
            m.load_state_dict(torch.load(os.path.join(a.run, "models", f"{name}_{s}.pt"), map_location=P.DEV))
        for part, d in data.items():
            TE[(name, s, part)] = P.errors(P.predict(m, d), d).cpu().numpy()[:, 1:].mean(1)

    def ps(name, part):
        return np.mean([v for (n, s, p), v in TE.items() if n == name and p == part], 0)

    rows = []
    names = [n for n in dict.fromkeys(n for n, _ in models) if n != "GQIN"]
    for part, label in (("test", "fresh ID test"), ("testg", "fresh gauge-randomised test")):
        ours, fr = ps("GQIN", part), []
        for nm in names:
            b = ps(nm, part)
            mu, lo, hi, p = P.paired_boot(b - ours)
            fr.append(dict(family=label, comparator=nm, ours=ours.mean(), comp=b.mean(), diff_comp_minus_ours=mu, ci_lo=lo, ci_hi=hi, rel=mu / b.mean(), p=p))
        f = pd.DataFrame(fr)
        f["p_holm"] = P.holm(f.p.values)
        rows.append(f)
    F = pd.concat(rows)
    F.to_csv(os.path.join(a.out, "confirm_stats.csv"), index=False)
    pd.set_option("display.width", 250)
    print(F.round(5).to_string())


if __name__ == "__main__":
    main()
