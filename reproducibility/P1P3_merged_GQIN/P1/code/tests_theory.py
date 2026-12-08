"""Numerical red-team for Proposition 1 (validity) and Theorem 1 (contraction bound).

For random (far-from-identity) QIN layers and random field pairs, checks:
  * outputs are Hermitian, unit trace and PSD for constrained variants;
  * d_inf(Phi(rho),Phi(sigma)) / d_inf(rho,sigma) <= kappa_R^up + kappa_S^up;
  * the free (unconstrained) variant can produce non-PSD outputs (negative control).
"""
import json
import torch
from models import QINLayer
from train import ring_graph, edge_graph
from certify import layer_certificate
from qutils import bloch_to_rho, rho_to_bloch

torch.manual_seed(0)


def rand_field(B, n, pure_frac=0.5):
    v = torch.randn(B, n, 3)
    v = v / v.norm(dim=-1, keepdim=True)
    rad = torch.where(torch.rand(B, n, 1) < pure_frac, torch.ones(B, n, 1), torch.rand(B, n, 1))
    return v * rad


def check(variant, graph, info, trials=6, B=4000):
    worst_ratio_gap, min_eig, max_tr_err, max_herm = -1e9, 1e9, 0.0, 0.0
    rows = []
    for t in range(trials):
        L = QINLayer(info["n_groups"], info["m_max"], info["n_btypes"], variant)
        with torch.no_grad():
            for p in L.parameters():
                p.add_(torch.randn_like(p) * 1.0)  # push far from identity init
        n = graph["nb"].shape[0]
        x = rand_field(B, n)
        # small and large perturbations
        eps = torch.where(torch.rand(B, 1, 1) < 0.5, torch.full((B, 1, 1), 0.02), torch.full((B, 1, 1), 1.0))
        y = x + eps * torch.randn(B, n, 3)
        y = y / torch.clamp(y.norm(dim=-1, keepdim=True), min=1.0)
        with torch.no_grad():
            ox = L(bloch_to_rho(x), graph)
            oy = L(bloch_to_rho(y), graph)
        ev = torch.linalg.eigvalsh(0.5 * (ox + ox.conj().transpose(-1, -2)))
        min_eig = min(min_eig, ev.min().item())
        max_tr_err = max(max_tr_err, (torch.real(torch.diagonal(ox, dim1=-2, dim2=-1).sum(-1)) - 1).abs().max().item())
        max_herm = max(max_herm, (ox - ox.conj().transpose(-1, -2)).abs().max().item())
        rec = dict(variant=variant, trial=t, min_eig=ev.min().item())
        if variant in ("full", "fixed", "value", "local"):
            c = layer_certificate(L, graph)
            rx, ry = rho_to_bloch(ox), rho_to_bloch(oy)
            ratio = (0.5 * (rx - ry).norm(dim=-1).amax(-1)) / (0.5 * (x - y).norm(dim=-1).amax(-1))
            rec.update(ratio_max=ratio.max().item(), **c)
            worst_ratio_gap = max(worst_ratio_gap, ratio.max().item() - c["L_up"])
        rows.append(rec)
    return dict(variant=variant, min_eig=min_eig, max_trace_err=max_tr_err, max_herm_err=max_herm,
                worst_ratio_minus_bound=worst_ratio_gap, rows=rows)


if __name__ == "__main__":
    out = {}
    g = ring_graph(6)
    info = dict(n_groups=1, m_max=3, n_btypes=2)
    for v in ["full", "fixed", "value", "local", "herald", "free"]:
        out[f"ring_{v}"] = check(v, g, info)
    edges = [[0, 1], [1, 2], [1, 3], [3, 5], [4, 5], [5, 6]]
    gd, nbt = edge_graph(7, edges)
    info_d = dict(n_groups=7, m_max=int(gd["nb"].shape[1]), n_btypes=nbt)
    for v in ["full", "fixed"]:
        out[f"device_{v}"] = check(v, gd, info_d, trials=3)
    for k, r in out.items():
        print(f"{k:16s} min_eig={r['min_eig']:+.2e} tr_err={r['max_trace_err']:.1e} herm={r['max_herm_err']:.1e} "
              f"max(ratio-bound)={r['worst_ratio_minus_bound']:+.3f}")
    json.dump(out, open("../results/tests_theory.json", "w"), indent=1)
