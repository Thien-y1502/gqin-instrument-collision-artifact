"""Post-hoc reviewer checks for Paper 3 (logged as DEV1 in ledgers/iteration_log.json).

1. flux tracking: trace distance between each model's predictions at flux f and at flux 0 (same base, same
   initial states), compared with the same quantity for the exact dynamics.
2. augmentation baseline: non-equivariant models (QIN-noneq, MPNN) retrained with a fresh Haar-random local
   gauge applied to every training sample (same steps, LR from the frozen pilot, seeds 0-2); evaluated on test,
   gauge-randomised test and N=8, paired against GQIN.
Usage: python posthoc_checks.py --out RUN_DIR [--stage flux|aug|augeval]  (aug: --models NAME --seeds 0,1,2)
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import p3gqin as P


def random_gauge(B, N, g):
    q = torch.randn(B, N, 4, generator=g, dtype=torch.float64)
    q = (q / q.norm(dim=-1, keepdim=True)).to(torch.float32)
    w, x, y, z = q.unbind(-1)
    Q = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(B, N, 3, 3)
    return Q.to(P.DEV)


def apply_gauge(Q, sysb, r0, tgt):
    Qn = torch.roll(Q, -1, 1)
    sysg = dict(sysb, R=Q @ sysb["R"] @ Qn.transpose(-1, -2), h=torch.einsum("znxy,zny->znx", Q, sysb["h"]),
                n=torch.einsum("znxy,zny->znx", Q, sysb["n"]))
    return sysg, torch.einsum("znxy,zny->znx", Q, r0), torch.einsum("znxy,ztny->ztnx", Q, tgt)


def train_aug(name, seed, lr, steps, tr, va, batch=64):
    """identical to p3gqin.train except that each sampled training trajectory is gauge-transformed."""
    torch.manual_seed(seed)
    model = P.build(name)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    gq = torch.Generator(device="cpu").manual_seed(1000 + seed)
    M, S = tr["r0"].shape[:2]
    best, best_state, t0 = float("inf"), None, time.time()
    for it in range(1, steps + 1):
        i_sys = torch.randint(0, M, (batch,), generator=g).to(P.DEV)
        i_st = torch.randint(0, S, (batch,), generator=g).to(P.DEV)
        sysb, r0, tgt = P.expand(tr, i_sys, i_st)
        sysb, r0, tgt = apply_gauge(random_gauge(batch, r0.shape[1], gq), sysb, r0, tgt)
        pred = P.rollout(model, sysb, r0)
        loss = ((pred[:, 1:] - tgt[:, 1:]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 100 == 0 or it == steps:
            v = P.errors(P.predict(model, va), va)[:, 1:].mean().item()  # validation in the training gauge family
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, dict(model=name + "+aug", seed=seed, lr=lr, val=best, train_s=time.time() - t0)


def per_sys(TE, name, part, seeds=(0, 1, 2)):
    ss = seeds if name != "MeanField" else (0,)
    return np.mean([TE[f"{name}|{s}|{part}"] for s in ss], 0)[:, 1:].mean(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--models", default="QIN-noneq")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    torch.set_num_threads(1)
    out = a.out
    if a.stage == "flux":
        fl = P.load(out, "flux")
        nf = len(P.FLUXES)
        rows = []
        for name in P.ALL_MODELS:
            for s in ((0, 1, 2) if name != "MeanField" else (0,)):
                pred = P.predict(P.load_model(out, name, s), fl)  # [M, S, T+1, N, 3], base-major, flux inner
                pr = pred.reshape(-1, nf, *pred.shape[1:])
                ch = (0.5 * (pr - pr[:, :1]).norm(dim=-1))[:, :, :, 1:].mean((2, 3, 4)).cpu().numpy()  # [bases, nf]
                rows += [dict(model=name, seed=s, flux=f, pred_change=ch[:, k].mean()) for k, f in enumerate(P.FLUXES)]
        ex = fl["traj"].reshape(-1, nf, *fl["traj"].shape[1:])
        exc = (0.5 * (ex - ex[:, :1]).norm(dim=-1))[:, :, :, 1:].mean((2, 3, 4)).cpu().numpy().mean(0)
        df = pd.DataFrame(rows).groupby(["model", "flux"]).pred_change.mean().unstack()
        df.loc["Exact"] = exc
        df.to_csv(os.path.join(out, "posthoc_flux_tracking.csv"))
        print(df.round(4).to_string())
    elif a.stage == "aug":
        st = json.load(open(os.path.join(out, "state.json")))
        tr, va = P.load(out, "train"), P.load(out, "val")
        for name in a.models.split(","):
            for s in map(int, a.seeds.split(",")):
                path = os.path.join(out, "models", f"{name}+aug_{s}.pt")
                if os.path.exists(path):
                    continue
                m, info = train_aug(name, s, P.best_lr(st, name), P.STEPS, tr, va)
                torch.save(m.state_dict(), path)
                json.dump(info, open(path + ".json", "w"))
                print("aug", info, flush=True)
    elif a.stage == "augeval":
        TE = dict(np.load(os.path.join(out, "traj_errors.npz")))
        data = {p: P.load(out, p) for p in ("test", "testg", "n8")}
        rows, fams = [], []
        for name in ("QIN-noneq", "MPNN"):
            for s in (0, 1, 2):
                m = P.build(name)
                m.load_state_dict(torch.load(os.path.join(out, "models", f"{name}+aug_{s}.pt"), map_location=P.DEV))
                for part, d in data.items():
                    pred = P.predict(m, d)
                    TE[f"{name}+aug|{s}|{part}"] = P.errors(pred, d).cpu().numpy()
                    rows.append(dict(model=name + "+aug", seed=s, split=part, td=TE[f"{name}+aug|{s}|{part}"][:, 1:].mean(),
                                     invalid_frac=(pred[:, :, 1:].norm(dim=-1) > 1 + 1e-5).float().mean().item()))
        for part, label in (("test", "ID test"), ("testg", "Gauge-randomised test"), ("n8", "N=8")):
            ours, fr = per_sys(TE, "GQIN", part), []
            for nm in ("QIN-noneq+aug", "MPNN+aug"):
                b = per_sys(TE, nm, part)
                mu, lo, hi, p = P.paired_boot(b - ours)
                fr.append(dict(family=label, comparator=nm, ours=ours.mean(), comp=b.mean(), diff_comp_minus_ours=mu, ci_lo=lo, ci_hi=hi, rel=mu / b.mean(), p=p))
            f = pd.DataFrame(fr)
            f["p_holm"] = P.holm(f.p.values)
            fams.append(f)
        for nm in ("QIN-noneq+aug", "MPNN+aug"):
            dgr = per_sys(TE, nm, "testg") - per_sys(TE, nm, "test")
            mu, lo, hi, p = P.paired_boot(dgr)
            fams.append(pd.DataFrame([dict(family="Gauge degradation", comparator=nm, comp=per_sys(TE, nm, "test").mean(), diff_comp_minus_ours=mu, ci_lo=lo, ci_hi=hi, p=p)]))
        pd.DataFrame(rows).groupby(["model", "split"])[["td", "invalid_frac"]].mean().to_csv(os.path.join(out, "posthoc_aug_rows.csv"))
        F = pd.concat(fams)
        F.to_csv(os.path.join(out, "posthoc_aug_stats.csv"), index=False)
        pd.set_option("display.width", 250)
        print(pd.DataFrame(rows).groupby(["model", "split"])[["td", "invalid_frac"]].mean().round(5).to_string())
        print(F.round(5).to_string())


if __name__ == "__main__":
    main()
