"""Contraction certificates for QIN layers on qubits (Theorem 1) and empirical Lipschitz estimates for any model."""
import numpy as np
import torch
from models import QIN, QINLayer, kraus_apply, kron2, CDT
from qutils import pauli_t

P = pauli_t(CDT)
I2 = torch.eye(2, dtype=CDT)


def _bloch_mat(f_in_out):
    """f maps a 2x2 operator to a 2x2 operator (linear). Returns T[l,k] = 1/2 Tr(sigma_l f(sigma_k))."""
    T = torch.zeros(3, 3)
    for k in range(3):
        y = f_in_out(P[k])
        for l in range(3):
            T[l, k] = 0.5 * torch.real(torch.trace(P[l] @ y))
    return T


def _layer_parts(layer: QINLayer, graph, g):
    """Return (inst_maps, psi_self, [(psi_j, b_j)]) for receiver group g, as python callables on operators."""
    rg, nb, bt, mask = graph["rgroup"], graph["nb"], graph["btype"], graph["mask"]
    R = (rg == g).nonzero(as_tuple=True)[0]
    m_eff = int(mask[R[0]].sum().item())
    v = layer.variant
    if v == "fixed":
        w = torch.softmax(layer.inst_logits[g, :m_eff], 0)
        inst = [(lambda X, wj=w[j]: wj.to(CDT) * X) for j in range(m_eff)]
    else:
        K = layer.inst_kraus(g, m_eff)
        inst = [(lambda X, Kj=K[j]: kraus_apply(Kj, X)) for j in range(m_eff)]
    Kl = layer.local_kraus(g)
    psi_self = lambda X: kraus_apply(Kl, X)
    psis = []
    for j in range(1, m_eff):
        b = int(bt[R[0], j].item())
        if v in ("full", "fixed"):
            Kc = layer.coll_kraus(b)
            psis.append(lambda tau, Kc=Kc: kraus_apply(Kc, tau))
        elif v == "value":
            Kv = layer.val_kraus(b)
            psis.append(lambda tau, Kv=Kv: kraus_apply(Kv, torch.einsum("abad->bd", tau.reshape(2, 2, 2, 2))))
        else:
            raise ValueError("certificate defined for full/fixed/value/local variants")
    return inst, psi_self, psis


def fib_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


_GRID = fib_sphere(4000)
_rng = np.random.default_rng(0)
_test = _rng.normal(size=(20000, 3))
_test /= np.linalg.norm(_test, axis=1, keepdims=True)
_COVER = None  # empirical covering radius of the grid, computed lazily with safety factor 1.2


def covering_radius():
    global _COVER
    if _COVER is None:
        best = np.full(len(_test), np.inf)
        for s in range(0, len(_GRID), 500):
            d = np.linalg.norm(_test[:, None, :] - _GRID[None, s:s + 500, :], axis=-1).min(1)
            best = np.minimum(best, d)
        _COVER = 1.2 * float(best.max())
    return _COVER


@torch.no_grad()
def layer_certificate(layer: QINLayer, graph):
    """Return dict with kappa_R (lower, upper), kappa_S (grid-rigorous upper), per Theorem 1."""
    if layer.variant == "local":
        out = []
        for g in torch.unique(graph["rgroup"]).tolist():
            K = layer.inst_kraus(g)
            Kl = layer.local_kraus(g)
            T = _bloch_mat(lambda X: kraus_apply(Kl, sum(kraus_apply(K[j], X) for j in range(layer.m))))
            out.append(torch.linalg.matrix_norm(T, 2).item())
        k = max(out)
        return dict(kR_lo=k, kR_up=k, kS_up=0.0, L_lo=k, L_up=k)
    kR_lo, kR_up, kS_up = 0.0, 0.0, 0.0
    cov = covering_radius()
    U = torch.tensor(_GRID, dtype=torch.float32)
    for g in torch.unique(graph["rgroup"]).tolist():
        inst, psi_self, psis = _layer_parts(layer, graph, g)
        # A and B_j for the receiver map M
        # T_M(s) = A + sum_j B_j s_j, with sender rho_j = (I + s_j.sigma)/2
        def M_mixed(X):
            y = psi_self(inst[0](X))
            for j, psi in enumerate(psis, start=1):
                y = y + psi(kron2(inst[j](X), 0.5 * I2))
            return y
        A = _bloch_mat(M_mixed)
        Bs = [torch.stack([_bloch_mat(lambda X, j=j, m=m: psis[j - 1](kron2(inst[j](X), 0.5 * P[m]))) for m in range(3)], -1)
              for j in range(1, len(inst))]  # each [3,3,3] indexed (l,k,m)
        up = torch.linalg.matrix_norm(A, 2).item() + sum(torch.linalg.svdvals(B.reshape(9, 3))[0].item() for B in Bs)
        # lower bound: random search + gradient ascent over sender Bloch vectors
        lo = torch.linalg.matrix_norm(A, 2).item()
        if Bs:
            S = torch.randn(256, len(Bs), 3)
            S = S / S.norm(dim=-1, keepdim=True)
            S.requires_grad_(True)
            optim = torch.optim.Adam([S], lr=0.05)
            with torch.enable_grad():
                for _ in range(150):
                    Sn = S / S.norm(dim=-1, keepdim=True)
                    T = A + sum(torch.einsum("lkm,bm->blk", Bs[j], Sn[:, j]) for j in range(len(Bs)))
                    val = torch.linalg.matrix_norm(T, 2)
                    optim.zero_grad()
                    (-val.sum()).backward()
                    optim.step()
            lo = max(lo, val.max().item())
        kR_lo, kR_up = max(kR_lo, lo), max(kR_up, up)
        # sender maps N_tau
        for psi in psis:
            C0 = _bloch_mat(lambda Y: psi(kron2(0.5 * I2, Y)))
            Ck = torch.stack([_bloch_mat(lambda Y, k=k: psi(kron2(0.5 * P[k], Y))) for k in range(3)], -1)  # [3,3,3]
            T = C0 + torch.einsum("lmk,nk->nlm", Ck, U)
            grid_max = torch.linalg.matrix_norm(T, 2).max().item()
            lip = torch.linalg.svdvals(Ck.reshape(9, 3))[0].item()
            kS_up = max(kS_up, grid_max + cov * lip)
    return dict(kR_lo=kR_lo, kR_up=kR_up, kS_up=kS_up, L_lo=kR_lo, L_up=kR_up + kS_up)


def model_certificate(model: QIN, graph):
    cs = [layer_certificate(L, graph) for L in model.layers]
    return dict(layers=cs, L_up=float(np.prod([c["L_up"] for c in cs])), L_lo_layer=[c["L_lo"] for c in cs])


@torch.no_grad()
def empirical_lipschitz(model, graph, states, n_pairs=2000, eps=0.05, seed=0):
    """Max ratio d_inf(G(x),G(y))/d_inf(x,y) over random small perturbations y of data states x (Bloch ball kept)."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, states.shape[0], (n_pairs,), generator=g)
    x = states[idx]
    dlt = torch.randn(x.shape, generator=g) * eps
    y = x + dlt
    n = y.norm(dim=-1, keepdim=True)
    y = y / torch.clamp(n, min=1.0)
    gx, _ = model(x, graph)
    gy, _ = model(y, graph)
    num = 0.5 * (gx - gy).norm(dim=-1).amax(-1)
    den = 0.5 * (x - y).norm(dim=-1).amax(-1)
    ratio = num / den.clamp_min(1e-9)
    return dict(max=ratio.max().item(), q95=ratio.quantile(0.95).item(), mean=ratio.mean().item())
