"""RQ4: contraction certificate (Theorem 1 / Corollary 1) on trained models + empirical Lipschitz for all models."""
import glob
import json
import os
import numpy as np
import torch
from models import build_model, QIN
from train import load_dataset
from certify import model_certificate, empirical_lipschitz

RES, DATA, OUT = "../results", "../data", "../results/analysis"
CERT_MODELS = ["QIN", "QIN-fixed", "QIN-value", "LocalKraus"]
ALL_MODELS = ["QIN", "QIN-herald", "QIN-fixed", "QIN-value", "QIN-free", "LocalKraus",
              "MPNN", "MPNN-proj", "GRU-MPNN", "NODE-MPNN", "Transformer"]


def dinf(a, b):
    return 0.5 * np.linalg.norm(a - b, axis=-1).max(-1)


@torch.no_grad()
def main():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    curves_rows = []
    for ds in ["spin_R1", "device_lagos"]:
        D, graphs, info, meta = load_dataset(ds, DATA)
        test, g = D["test"], graphs["test"]
        true = test.numpy()
        T = true.shape[1] - 1
        for m in ALL_MODELS:
            for f in sorted(glob.glob(f"{RES}/{ds}/{m}/seed*.pt")):
                seed = int(os.path.basename(f)[4:-3])
                model = build_model(m, info, meta["dt"])
                model.load_state_dict(torch.load(f))
                model.eval()
                states = test[:, : meta["K_train"] + 1].reshape(-1, *test.shape[2:])
                rec = dict(emp_lip=empirical_lipschitz(model, g, states))
                if m in CERT_MODELS:
                    c = model_certificate(model, g)
                    L = c["L_up"]
                    # one-step defects along the true test trajectories
                    x = test[:, :-1].reshape(-1, *test.shape[2:])
                    gx, _ = model(x, g)
                    delta = dinf(gx.numpy().reshape(true.shape[0], T, *true.shape[2:]), true[:, 1:])  # [B, T]
                    pred = np.load(f.replace(".pt", ".npz"))["test"]
                    e = dinf(pred, true)  # [B, T+1]
                    Bnd = np.zeros_like(e)
                    for t in range(1, T + 1):
                        Bnd[:, t] = L * Bnd[:, t - 1] + delta[:, t - 1]
                    viol = float((e[:, 1:] > Bnd[:, 1:] + 1e-5).mean())
                    # estimated (non-rigorous) constant: lower bound of kappa_R plus grid-rigorous kappa_S, per layer
                    Lest = float(np.prod([lc["kR_lo"] + lc["kS_up"] for lc in c["layers"]]))
                    Best = np.zeros_like(e)
                    for t in range(1, T + 1):
                        Best[:, t] = Lest * Best[:, t - 1] + delta[:, t - 1]
                    Lemp = rec["emp_lip"]["max"]
                    Bemp = np.zeros_like(e)
                    for t in range(1, T + 1):
                        Bemp[:, t] = Lemp * Bemp[:, t - 1] + delta[:, t - 1]
                    rec.update(L_up=L, L_est=Lest, est_bound_violation_frac=float((e[:, 1:] > Best[:, 1:] + 1e-5).mean()),
                               tight_ratio_final_median_est=float(np.median(Best[:, -1] / np.maximum(e[:, -1], 1e-9))),
                               layer_L_lo=c["L_lo_layer"], layers=c["layers"], violation_frac=viol,
                               tight_ratio_final_median=float(np.median(Bnd[:, -1] / np.maximum(e[:, -1], 1e-9))),
                               tight_ratio_Ktr_median=float(np.median(Bnd[:, meta["K_train"]] / np.maximum(e[:, meta["K_train"]], 1e-9))),
                               emp_bound_violation_frac=float((e[:, 1:] > Bemp[:, 1:] + 1e-5).mean()))
                    for t in range(T + 1):
                        curves_rows.append((ds, m, seed, t, float(e[:, t].mean()), float(Bnd[:, t].mean()), float(Best[:, t].mean()), float(Bemp[:, t].mean())))
                out[f"{ds}|{m}|{seed}"] = rec
                print(ds, m, seed, {k: v for k, v in rec.items() if k not in ("layers",)}, flush=True)
    json.dump(out, open(f"{OUT}/certificates.json", "w"), indent=1)
    with open(f"{OUT}/certificate_curves.csv", "w") as fh:
        fh.write("dataset,model,seed,k,mean_dinf_error,mean_bound_Lup,mean_bound_Lest,mean_bound_Lemp\n")
        for r in curves_rows:
            fh.write(",".join(map(str, r)) + "\n")


if __name__ == "__main__":
    main()
