"""Paper 3: gauge-covariant Quantum Instrument Neurons (GQIN) on dissipative spin rings.

Contract: ledgers/experiment_contract.json (QIN-P3-v2). Stages: gen, tests, pilot, train, eval, report.
Usage: python p3gqin.py --out OUT [--stage all|gen|tests|pilot|train|eval|report] [--quick] [--workers 2]

Physics (spin-1/2 ring, S = sigma/2, sites i = 0..N-1, link i joins i and i+1):
  H = sum_i J_i S_i . R_i S_{i+1} + sum_i h_i . S_i,   L_i = sqrt(gamma_i) |down_{n_i}><up_{n_i}|
Local gauge Q_i in SO(3): R_i -> Q_i R_i Q_{i+1}^T, h_i -> Q_i h_i, n_i -> Q_i n_i, r_i -> Q_i r_i (Bloch vectors).
"""
import argparse
import copy
import hashlib
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT, T = 0.25, 40
SPLITS = dict(train=160, val=40, test=80)
N_FLUX_BASE, FLUXES = 10, (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi)
N8_SYS, N8_STATES = 10, 2
STATES = 4
RANK = 4
LRS = (1e-3, 3e-3)
PILOT_STEPS, STEPS, SEEDS = 200, 600, (0, 1, 2)
MODELS = ("GQIN", "GQIN-noT", "QIN-noneq", "CanonGNN", "MPNN")
ALL_MODELS = MODELS + ("MeanField",)
LABEL = {"GQIN": "GQIN (ours)", "GQIN-noT": "GQIN without transport", "QIN-noneq": "QIN, non-equivariant",
         "CanonGNN": "Canonicalised GNN, unconstrained", "MPNN": "MPNN, unconstrained", "MeanField": "Mean-field Lindblad"}


# ============================================================================ geometry (numpy)
def rodrigues(k, a):
    k = np.asarray(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rz(a):
    return rodrigues([0, 0, 1], a)


def haar_so3(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def unit(rng, n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def cone(rng, axis, max_tilt):
    """unit vector within max_tilt of axis (uniform tilt and azimuth)."""
    t, a = rng.uniform(0, max_tilt), rng.uniform(0, 2 * np.pi)
    loc = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
    z = np.array([0, 0, 1.0])
    axis = np.asarray(axis, float)
    if np.allclose(axis, z):
        return loc
    k = np.cross(z, axis)
    return rodrigues(k, np.arccos(np.clip(axis @ z, -1, 1))) @ loc


def sample_system(rng, N, flux=None):
    deg = np.pi / 180
    n = np.array([cone(rng, [0, 0, 1], 20 * deg) for _ in range(N)])
    h = np.array([cone(rng, [1, 0, 0], 20 * deg) * rng.uniform(0.5, 1.5) for _ in range(N)])
    if flux is None:
        R = np.array([rz(rng.uniform(-np.pi / 2, np.pi / 2)) @ rodrigues(unit(rng, 1)[0], rng.uniform(0, 0.2)) for _ in range(N)])
    else:
        R = np.array([rz(flux / N) for _ in range(N)])
    return dict(R=R, h=h, n=n, J=rng.uniform(0.5, 1.5, N), g=rng.uniform(0.05, 0.3, N))


def gauge(sysd, r, Q):
    """apply local gauge Q [N,3,3] to system data and Bloch arrays r [..., N, 3]."""
    Qn = np.roll(Q, -1, 0)
    out = dict(R=np.einsum("iab,ibc,idc->iad", Q, sysd["R"], Qn), h=np.einsum("iab,ib->ia", Q, sysd["h"]),
               n=np.einsum("iab,ib->ia", Q, sysd["n"]), J=sysd["J"].copy(), g=sysd["g"].copy())
    return out, np.einsum("iab,...ib->...ia", Q, r)


# ============================================================================ exact Lindblad (QuTiP)
def simulate(job):
    import qutip as qt
    key, sysd, r0s = job
    t0 = time.time()
    N = len(sysd["J"])
    P = [qt.sigmax(), qt.sigmay(), qt.sigmaz()]
    I2 = qt.qeye(2)

    def site(op, i):
        return qt.tensor([op if k == i else I2 for k in range(N)])

    S = [[0.5 * site(p, i) for p in P] for i in range(N)]
    H = 0
    for i in range(N):
        j = (i + 1) % N
        for a in range(3):
            H += sysd["h"][i][a] * S[i][a]
            for b in range(3):
                if abs(sysd["R"][i][a, b]) > 1e-14:
                    H += sysd["J"][i] * sysd["R"][i][a, b] * S[i][a] * S[j][b]
    c_ops = []
    for i in range(N):
        nm = sum(sysd["n"][i][a] * P[a].full() for a in range(3))
        w, v = np.linalg.eigh(nm)  # w = (-1, +1)
        lower = np.outer(v[:, 0], v[:, 1].conj())
        c_ops.append(np.sqrt(sysd["g"][i]) * site(qt.Qobj(lower), i))
    L = qt.liouvillian(H, c_ops)
    e_ops = [site(p, i) for i in range(N) for p in P]
    tl = np.arange(T + 1) * DT
    out = []
    for r0 in r0s:
        rho = qt.tensor([qt.Qobj(0.5 * (np.eye(2) + sum(r0[i][a] * P[a].full() for a in range(3)))) for i in range(N)])
        res = qt.mesolve(L, rho, tl, e_ops=e_ops, options={"atol": 1e-9, "rtol": 1e-7, "nsteps": 100000, "progress_bar": False})
        out.append(np.array(res.expect).reshape(N, 3, T + 1).transpose(2, 0, 1))
    return key, np.array(out), time.time() - t0


def stack(systems):
    return {k: np.array([s[k] for s in systems]) for k in systems[0]}


def stage_gen(out, quick, workers):
    path = os.path.join(out, "data.npz")
    if os.path.exists(path):
        print("gen: data exists")
        return
    t0 = time.time()
    rng = np.random.default_rng(20261025)
    sizes = dict(train=16, val=4, test=8) if quick else SPLITS
    nflux, n8 = (2, 1) if quick else (N_FLUX_BASE, N8_SYS)
    systems, jobs = {}, []
    for part, m in sizes.items():
        systems[part] = [sample_system(rng, 6) for _ in range(m)]
        systems[part + "_r0"] = [unit(rng, STATES * 6).reshape(STATES, 6, 3) for _ in range(m)]
        jobs += [((part, i), systems[part][i], systems[part + "_r0"][i]) for i in range(m)]
    systems["flux"], systems["flux_r0"], flux_val = [], [], []
    for b in range(nflux):
        base = sample_system(rng, 6)
        r0 = unit(rng, STATES * 6).reshape(STATES, 6, 3)
        for f in FLUXES:
            s = dict(base, R=np.array([rz(f / 6) for _ in range(6)]))
            systems["flux"].append(s)
            systems["flux_r0"].append(r0)
            flux_val.append((b, f))
    jobs += [(("flux", i), systems["flux"][i], systems["flux_r0"][i]) for i in range(len(systems["flux"]))]
    systems["n8"] = [sample_system(rng, 8) for _ in range(n8)]
    systems["n8_r0"] = [unit(rng, N8_STATES * 8).reshape(N8_STATES, 8, 3) for _ in range(n8)]
    jobs += [(("n8", i), systems["n8"][i], systems["n8_r0"][i]) for i in range(n8)]
    # gauge-randomised test copies (one Haar gauge per site per system); targets by exact symmetry, checked in stage tests
    Qs = np.array([[haar_so3(rng) for _ in range(6)] for _ in range(sizes["test"])])
    jobs.sort(key=lambda j: -len(j[1]["J"]))  # N=8 first
    res = {}
    with Pool(workers) as pool:
        for k, (key, arr, el) in enumerate(pool.imap_unordered(simulate, jobs)):
            res[key] = (arr, el)
            if k % 50 == 0:
                print(f"gen {k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    D = {}
    for part in list(sizes) + ["flux", "n8"]:
        st = stack(systems[part])
        for k, v in st.items():
            D[f"{part}_{k}"] = v
        D[f"{part}_r0"] = np.array(systems[part + "_r0"])
        D[f"{part}_traj"] = np.array([res[(part, i)][0] for i in range(len(systems[part]))])
        D[f"{part}_sim_s"] = np.array([res[(part, i)][1] for i in range(len(systems[part]))])
    gs = [gauge({k: D[f"test_{k}"][i] for k in "R h n J g".split()}, np.concatenate([D["test_r0"][i][:, None], D["test_traj"][i]], 1), Qs[i]) for i in range(sizes["test"])]
    for k in "R h n J g".split():
        D[f"testg_{k}"] = np.array([g[0][k] for g in gs])
    D["testg_r0"] = np.array([g[1][:, 0] for g in gs])
    D["testg_traj"] = np.array([g[1][:, 1:] for g in gs])
    D["testg_Q"] = Qs
    D["flux_index"] = np.array(flux_val)
    np.savez_compressed(path, **D)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    json.dump(dict(sha256=h, seconds=time.time() - t0, counts={p: len(systems[p]) for p in list(sizes) + ["flux", "n8"]},
                   sim_seconds_total=float(sum(v[1] for v in res.values()))), open(os.path.join(out, "data_meta.json"), "w"), indent=1)
    print(f"gen done {time.time() - t0:.0f}s sha {h[:12]}")


def load(out, part, dtype=torch.float32):
    Z = np.load(os.path.join(out, "data.npz"))
    d = {k: torch.tensor(Z[f"{part}_{k}"], dtype=dtype, device=DEV) for k in "R h n J g r0 traj".split()}
    return d


# ============================================================================ models (torch)
def cdt(x):
    return torch.complex128 if x.dtype == torch.float64 else torch.complex64


def pauli(dtype):
    return torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=dtype, device=DEV)


def from_bloch(r):
    c = cdt(r)
    return 0.5 * (torch.eye(2, dtype=c, device=DEV) + torch.einsum("...k,kab->...ab", r.to(c), pauli(c)))


def bloch(rho):
    return torch.real(torch.einsum("...ab,kba->...k", rho, pauli(rho.dtype)))


def frames(h, n):
    e3 = n / n.norm(dim=-1, keepdim=True)
    hp = h - (h * e3).sum(-1, keepdim=True) * e3
    e1 = hp / hp.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    e2 = torch.cross(e3, e1, dim=-1)
    return torch.stack([e1, e2, e3], -1)  # columns


def ring(sysb):
    """neighbour data for site i: right = i+1 via R_i, left = i-1 via R_{i-1}^T."""
    R, J = sysb["R"], sysb["J"]
    return dict(Rr=R, Rl=torch.roll(R, 1, 1).transpose(-1, -2), Jr=J, Jl=torch.roll(J, 1, 1))


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def iso(M):
    """unique isometry from QR with positive real diagonal of R (smooth in M)."""
    Q, Rr = torch.linalg.qr(M)
    d = torch.diagonal(Rr, dim1=-2, dim2=-1)
    return Q * (d / d.abs().clamp_min(1e-12)).unsqueeze(-2)


def pvec(A):
    """Pauli vector: vec(A)_a = Re Tr(sigma_a A), sigma_0 = I (a density matrix maps to (1, r))."""
    P4 = torch.cat([torch.eye(2, dtype=A.dtype, device=DEV)[None], pauli(A.dtype)])
    return torch.real(torch.einsum("...xy,ayx->...a", A, P4))


def transfer(L, c):
    """Pauli-transfer tensors of one QIN layer: out = Lin u + CR(u, w_r) + CL(u, w_l), u = (1, r_i), w = (1, r_nb)."""
    E = 0.5 * torch.cat([torch.eye(2, dtype=c, device=DEV)[None], pauli(c)])  # sigma_j / 2
    EE = torch.einsum("aik,bjl->abijkl", E, E).reshape(4, 4, 4, 4)
    M = pvec(torch.einsum("...kxy,jyz,...kwz->...kjxw", L["K"], E, L["K"].conj())).transpose(-1, -2)  # [..., 3, a, j]
    Ts = pvec(torch.einsum("...rxy,jyz,...rwz->...jxw", L["Ps"], E, L["Ps"].conj())).transpose(-1, -2)  # [..., c, j]
    out = dict(Lin=Ts @ M[..., 0, :, :])
    for key, Pk, k in (("CR", L["Pr"], 1), ("CL", L["Pl"], 2)):
        Tb = pvec(torch.einsum("...rxy,abyz,...rwz->...abxw", Pk, EE, Pk.conj()))  # [..., a, b, c]
        out[key] = torch.einsum("...abc,...aj->...cjb", Tb, M[..., k, :, :])
    out["C2"] = torch.stack([out.pop("CR"), out.pop("CL")], -4)  # [..., 2 (right, left), c, j, b]
    return out


def feats(sysb, mode):
    """per-site features; canonical (gauge-invariant) for equivariant models, raw global otherwise."""
    h, n, g = sysb["h"], sysb["n"], sysb["g"]
    nb = ring(sysb)
    if mode == "raw":
        node = torch.cat([h, n, g[..., None]], -1)
        er = torch.cat([nb["Jr"][..., None], nb["Rr"].flatten(-2), torch.roll(node, -1, 1)], -1)
        el = torch.cat([nb["Jl"][..., None], nb["Rl"].flatten(-2), torch.roll(node, 1, 1)], -1)
        return torch.cat([node, er, el], -1), None
    O = frames(h, n)
    e3 = O[..., 2]
    node = torch.stack([h.norm(dim=-1), (h * e3).sum(-1), g], -1)
    Rlr = O.transpose(-1, -2) @ nb["Rr"] @ torch.roll(O, -1, 1)
    Rll = O.transpose(-1, -2) @ nb["Rl"] @ torch.roll(O, 1, 1)
    if mode == "canon":
        er = torch.cat([nb["Jr"][..., None], Rlr.flatten(-2), torch.roll(node, -1, 1)], -1)
        el = torch.cat([nb["Jl"][..., None], Rll.flatten(-2), torch.roll(node, 1, 1)], -1)
    else:  # transport-free: no link rotation information at all
        er = torch.cat([nb["Jr"][..., None], torch.roll(node, -1, 1)], -1)
        el = torch.cat([nb["Jl"][..., None], torch.roll(node, 1, 1)], -1)
    return torch.cat([node, er, el], -1), O


FDIM = {"canon": 29, "notransport": 11, "raw": 41}


def neighbour_states(r, O, sysb, mode):
    """Bloch vectors of right/left neighbours expressed in the frame used at site i."""
    nb = ring(sysb)
    rr, rl = torch.roll(r, -1, 1), torch.roll(r, 1, 1)
    if mode == "raw":
        return torch.einsum("znxy,zny->znx", nb["Rr"], rr), torch.einsum("znxy,zny->znx", nb["Rl"], rl)
    Ot = O.transpose(-1, -2)
    if mode == "canon":
        return (torch.einsum("znxy,zny->znx", Ot @ nb["Rr"], rr), torch.einsum("znxy,zny->znx", Ot @ nb["Rl"], rl))
    rloc = torch.einsum("znxy,zny->znx", Ot, r)  # neighbour in its own frame
    return torch.roll(rloc, -1, 1), torch.roll(rloc, 1, 1)


def transports(sysb, O, mode):
    """per-site 3x3 maps taking (r_i, r_{i+1}, r_{i-1}) into the frame used at site i; precomputed once per system."""
    nb = ring(sysb)
    if mode == "raw":
        I = torch.eye(3, dtype=nb["Rr"].dtype, device=DEV).expand_as(nb["Rr"])
        return torch.stack([I, nb["Rr"], nb["Rl"]], 2)
    Ot = O.transpose(-1, -2)
    if mode == "canon":
        return torch.stack([Ot, Ot @ nb["Rr"], Ot @ nb["Rl"]], 2)
    return torch.stack([Ot, torch.roll(Ot, -1, 1), torch.roll(Ot, 1, 1)], 2)  # neighbours in their own frames


def local_view(Rs, r):
    """[B, N, 3 (self, right, left), 3] Bloch vectors seen at site i."""
    return torch.einsum("znkab,znkb->znka", Rs, torch.stack([r, torch.roll(r, -1, 1), torch.roll(r, 1, 1)], 2))


class QIN(nn.Module):
    """Instrument-routed CPTP collision layer: rho_i' = Psi_s(I_s(rho_i)) + sum_{j in {r,l}} Psi_j(I_j(rho_i) (x) rho_{j->i}),
    I = {K_s, K_r, K_l} with sum K^dag K = 1, Psi_* CPTP (Stinespring isometries). Computed in the canonical frame
    (equivariant modes) or in the global frame (raw mode)."""

    def __init__(self, mode, depth=2, hidden=128):
        super().__init__()
        self.mode, self.depth = mode, depth
        self.sizes = dict(K=(6, 2), Ps=(2 * RANK, 2), Pr=(2 * RANK, 4), Pl=(2 * RANK, 4))
        self.P = sum(2 * a * b for a, b in self.sizes.values())
        self.net = mlp(FDIM[mode], hidden, self.P * depth)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.copy_(self.base().repeat(depth))

    def base(self):
        K = torch.cat([torch.eye(2), 0.3 * torch.eye(2), 0.3 * torch.eye(2)])
        Ps = torch.zeros(2 * RANK, 2)
        Ps[:2] = torch.eye(2)
        keep = torch.zeros(2 * RANK, 4)  # keep-receiver: A_a = I (x) <a|
        for a in range(2):
            for c in range(2):
                keep[2 * a + c, 2 * c + a] = 1.0
        parts = []
        for M in (K, Ps, keep, keep):
            parts += [M.flatten(), torch.zeros(M.numel())]
        return torch.cat(parts)

    def prepare(self, sysb):
        f, O = feats(sysb, self.mode)
        raw = self.net(f)
        c = cdt(raw)
        layers = []
        for d in range(self.depth):
            x, k, L = raw[..., d * self.P:(d + 1) * self.P], 0, {}
            for name, (a, b) in self.sizes.items():
                re, im = x[..., k:k + a * b], x[..., k + a * b:k + 2 * a * b]
                k += 2 * a * b
                V = iso(torch.complex(re, im).reshape(*x.shape[:-1], a, b).to(c))
                L[name] = V.reshape(*x.shape[:-1], a // 2, 2, b)
            L.update(transfer(L, c))
            layers.append(L)
        return dict(O=O, layers=layers, sys=sysb, Rs=transports(sysb, O, self.mode))

    def step(self, p, r):
        """exact Pauli-transfer form of the Kraus layer (real arithmetic; identical map to step_kraus)."""
        O = p["O"]
        for L in p["layers"]:
            loc = local_view(p["Rs"], r)
            U = torch.cat([torch.ones_like(loc[..., :1]), loc], -1)  # [B, N, 3, 4]
            Lt = L["Lin"] + torch.einsum("znscjb,znsb->zncj", L["C2"], U[:, :, 1:])
            rn = torch.einsum("zncj,znj->znc", Lt, U[:, :, 0])[..., 1:]
            r = rn if O is None else torch.einsum("znxy,zny->znx", O, rn)
        return r

    def step_kraus(self, p, r):
        """reference implementation with explicit Kraus operators (used in stage_tests)."""
        O = p["O"]
        for L in p["layers"]:
            ri = r if O is None else torch.einsum("znyx,zny->znx", O, r)
            rr, rl = neighbour_states(r, O, p["sys"], self.mode)
            rho, pr, pl = from_bloch(ri), from_bloch(rr), from_bloch(rl)
            sig = torch.einsum("bnkxy,bnyz,bnkwz->bnkxw", L["K"], rho, L["K"].conj())
            out = torch.einsum("bnaxy,bnyz,bnawz->bnxw", L["Ps"], sig[:, :, 0], L["Ps"].conj())
            for kk, nbr, A in ((1, pr, L["Pr"]), (2, pl, L["Pl"])):
                X = torch.einsum("znac,znbd->znabcd", sig[:, :, kk], nbr).reshape(*nbr.shape[:2], 4, 4)
                out = out + torch.einsum("bnaxy,bnyz,bnawz->bnxw", A, X, A.conj())
            rn = bloch(out)
            r = rn if O is None else torch.einsum("znxy,zny->znx", O, rn)
        return r


class Unconstrained(nn.Module):
    """residual Bloch-vector update by an MLP; canonical frame (equivariant) or global frame."""

    def __init__(self, mode, depth=2, hidden=128):
        super().__init__()
        self.mode = mode
        self.nets = nn.ModuleList([mlp(FDIM[mode] + 9, hidden, 3) for _ in range(depth)])
        with torch.no_grad():
            for m in self.nets:
                m[-1].weight.mul_(0.01)
                m[-1].bias.zero_()

    def prepare(self, sysb):
        f, O = feats(sysb, self.mode)
        return dict(f=f, O=O, sys=sysb, Rs=transports(sysb, O, self.mode))

    def step(self, p, r):
        O = p["O"]
        for net in self.nets:
            loc = local_view(p["Rs"], r)
            rn = loc[:, :, 0] + net(torch.cat([p["f"], loc.flatten(-2)], -1))
            r = rn if O is None else torch.einsum("znxy,zny->znx", O, rn)
        return r


class MeanField(nn.Module):
    """product-state mean-field Lindblad equations, RK4 with 10 substeps per DT (no learning)."""

    def prepare(self, sysb):
        return dict(sys=sysb, nb=ring(sysb))

    def rhs(self, p, r):
        s, nb = p["sys"], p["nb"]
        b = s["h"] + 0.5 * nb["Jr"][..., None] * torch.einsum("znxy,zny->znx", nb["Rr"], torch.roll(r, -1, 1)) \
            + 0.5 * nb["Jl"][..., None] * torch.einsum("znxy,zny->znx", nb["Rl"], torch.roll(r, 1, 1))
        n = s["n"] / s["n"].norm(dim=-1, keepdim=True)
        g = s["g"][..., None]
        rn = (r * n).sum(-1, keepdim=True)
        return torch.cross(b, r, dim=-1) - 0.5 * g * (r - rn * n) - g * (rn + 1) * n

    def step(self, p, r, sub=10):
        h = DT / sub
        for _ in range(sub):
            k1 = self.rhs(p, r)
            k2 = self.rhs(p, r + 0.5 * h * k1)
            k3 = self.rhs(p, r + 0.5 * h * k2)
            k4 = self.rhs(p, r + h * k3)
            r = r + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return r


def build(name):
    return {"GQIN": lambda: QIN("canon"), "GQIN-noT": lambda: QIN("notransport"), "QIN-noneq": lambda: QIN("raw"),
            "CanonGNN": lambda: Unconstrained("canon"), "MPNN": lambda: Unconstrained("raw"), "MeanField": MeanField}[name]().to(DEV)


def rollout(model, sysb, r0, steps=T):
    p = model.prepare(sysb)
    rs, r = [r0], r0
    for _ in range(steps):
        r = model.step(p, r)
        rs.append(r)
    return torch.stack(rs, 1)  # [B, T+1, N, 3]


def expand(d, idx_sys, idx_state):
    sysb = {k: d[k][idx_sys] for k in "R h n J g".split()}
    return sysb, d["r0"][idx_sys, idx_state], d["traj"][idx_sys, idx_state]


def all_pairs(d):
    M, S = d["r0"].shape[:2]
    return torch.arange(M, device=DEV).repeat_interleave(S), torch.arange(S, device=DEV).repeat(M)


def predict(model, d, chunk=256):
    """predicted trajectories [M, S, T+1, N, 3] (target traj has T steps after r0; prediction includes t=0)."""
    i_sys, i_st = all_pairs(d)
    outs = []
    with torch.no_grad():
        for a in range(0, len(i_sys), chunk):
            sysb, r0, _ = expand(d, i_sys[a:a + chunk], i_st[a:a + chunk])
            outs.append(rollout(model, sysb, r0))
    M, S = d["r0"].shape[:2]
    return torch.cat(outs).reshape(M, S, T + 1, *d["r0"].shape[2:])


def errors(pred, d):
    """trace distance per system and step, mean over states and sites: [M, T+1] (t=0 is exact)."""
    tgt = torch.cat([d["r0"][:, :, None], d["traj"][:, :, 1:]], 2)
    return (0.5 * (pred - tgt).norm(dim=-1)).mean((1, 3))


# ============================================================================ stages
def save_state(out, st, sfile="state.json"):
    tmp = os.path.join(out, sfile + ".tmp")
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(out, sfile))


def stage_merge(out):
    """merge worker state files state_*.json into state.json."""
    st = {"pilot": {}, "runs": {}}
    for fn in sorted(os.listdir(out)):
        if fn.startswith("state_") and fn.endswith(".json"):
            w = json.load(open(os.path.join(out, fn)))
            for k in st:
                st[k].update(w.get(k, {}))
    save_state(out, st)


def train(name, seed, lr, steps, tr, va, batch=64):
    torch.manual_seed(seed)
    model = build(name)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    M, S = tr["r0"].shape[:2]
    best, best_state, t0, hist = float("inf"), None, time.time(), []
    for it in range(1, steps + 1):
        i_sys = torch.randint(0, M, (batch,), generator=g).to(DEV)
        i_st = torch.randint(0, S, (batch,), generator=g).to(DEV)
        sysb, r0, tgt = expand(tr, i_sys, i_st)
        pred = rollout(model, sysb, r0)
        loss = ((pred[:, 1:] - tgt[:, 1:]) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % 100 == 0 or it == steps:
            v = errors(predict(model, va), va)[:, 1:].mean().item()
            hist.append((it, loss.item(), v))
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, dict(model=name, seed=seed, lr=lr, steps=steps, val=best, hist=hist, train_s=time.time() - t0,
                       n_params=sum(p.numel() for p in model.parameters()))


def stage_tests(out):
    """data gauge symmetry, mean-field exactness at J=0, model equivariance and validity at random init."""
    import qutip  # noqa: F401
    res = {}
    Z = np.load(os.path.join(out, "data.npz"))
    k = min(3, len(Z["test_J"]))
    diffs = []
    for i in range(k):
        sysd = {q: Z[f"testg_{q}"][i] for q in "R h n J g".split()}
        _, arr, _ = simulate((None, sysd, Z["testg_r0"][i][:2]))
        diffs.append(np.abs(arr[:, 1:] - Z["testg_traj"][i][:2, 1:]).max())
    res["data_gauge_symmetry_max_abs"] = float(max(diffs))
    te = load(out, "test", torch.float64)
    sysb = {q: te[q][:4] for q in "R h n J g".split()}
    sysb0 = dict(sysb, J=torch.zeros_like(sysb["J"]))
    sysd = {q: sysb0[q][0].cpu().numpy() for q in sysb0}
    _, ex, _ = simulate((None, sysd, te["r0"][0, :1].cpu().numpy()))
    mf = rollout(build("MeanField").double(), {q: v[:1] for q, v in sysb0.items()}, te["r0"][0, :1])
    res["meanfield_vs_exact_J0_max_abs"] = float(np.abs(mf[0, 1:].cpu().numpy() - ex[0, 1:]).max())
    rng = np.random.default_rng(7)
    Q = torch.tensor(np.array([[haar_so3(rng) for _ in range(6)] for _ in range(4)]), dtype=torch.float64, device=DEV)
    Qn = torch.roll(Q, -1, 1)
    sysg = dict(sysb, R=Q @ sysb["R"] @ Qn.transpose(-1, -2), h=torch.einsum("znxy,zny->znx", Q, sysb["h"]),
                n=torch.einsum("znxy,zny->znx", Q, sysb["n"]))
    r0 = te["r0"][:4, 0]
    r0g = torch.einsum("znxy,zny->znx", Q, r0)
    for name in ALL_MODELS:
        torch.manual_seed(0)
        m = build(name).double()
        if isinstance(m, (QIN, Unconstrained)):  # perturb away from the near-identity init (smaller for unconstrained, which can diverge)
            with torch.no_grad():
                for prm in m.parameters():
                    prm.add_((0.3 if isinstance(m, QIN) else 0.02) * torch.randn_like(prm))
        with torch.no_grad():
            a = rollout(m, sysb, r0)
            b = rollout(m, sysg, r0g)
        eq = ((0.5 * (b - torch.einsum("bnac,btnc->btna", Q, a)).norm(dim=-1)).max() / a.norm(dim=-1).max().clamp_min(1.0)).item()
        res[f"equivariance_{name}"] = eq
        res[f"max_norm_{name}"] = a.norm(dim=-1).max().item()
    # Pauli-transfer step equals explicit Kraus step
    for name in ("GQIN", "QIN-noneq"):
        torch.manual_seed(1)
        m = build(name).double()
        with torch.no_grad():
            for prm in m.parameters():
                prm.add_(0.3 * torch.randn_like(prm))
            p = m.prepare(sysb)
            res[f"ptm_vs_kraus_{name}"] = (m.step(p, r0) - m.step_kraus(p, r0)).abs().max().item()
    # transport-free model cannot distinguish fluxes: identical predictions across the flux sweep
    fl = load(out, "flux", torch.float64)
    nf = len(FLUXES)
    torch.manual_seed(0)
    m = build("GQIN-noT").double()
    with torch.no_grad():
        for prm in m.parameters():
            prm.add_(0.3 * torch.randn_like(prm))
        sb = {q: fl[q][:nf] for q in "R h n J g".split()}
        p = rollout(m, sb, fl["r0"][:nf, 0])
    res["transport_free_flux_spread"] = (p - p[:1]).abs().max().item()
    ok = (res["data_gauge_symmetry_max_abs"] < 1e-5 and res["meanfield_vs_exact_J0_max_abs"] < 1e-5
          and all(res[f"equivariance_{m}"] < 1e-10 for m in ("GQIN", "GQIN-noT", "CanonGNN", "MeanField"))
          and res["equivariance_QIN-noneq"] > 1e-3 and res["equivariance_MPNN"] > 1e-3
          and all(res[f"max_norm_{m}"] <= 1 + 1e-9 for m in ("GQIN", "GQIN-noT", "QIN-noneq"))
          and res["transport_free_flux_spread"] < 1e-12 and res["ptm_vs_kraus_GQIN"] < 1e-12 and res["ptm_vs_kraus_QIN-noneq"] < 1e-12)
    res["PASS"] = bool(ok)
    json.dump(res, open(os.path.join(out, "tests.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    if not ok:
        raise SystemExit("tests FAILED")


def stage_pilot(out, st, steps, models=MODELS, sfile="state.json"):
    tr, va = load(out, "train"), load(out, "val")
    st.setdefault("pilot", {})
    for name in models:
        for lr in LRS:
            key = f"{name}|{lr}"
            if key in st["pilot"]:
                continue
            _, info = train(name, 0, lr, steps, tr, va)
            st["pilot"][key] = info["val"]
            save_state(out, st, sfile)
            print(f"pilot {key} val {info['val']:.4f} {info['train_s']:.0f}s", flush=True)


def best_lr(st, name):
    return min(LRS, key=lambda lr: st["pilot"][f"{name}|{lr}"])


def stage_train(out, st, steps, seeds, models=MODELS, sfile="state.json"):
    tr, va = load(out, "train"), load(out, "val")
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    st.setdefault("runs", {})
    for s in seeds:
        for name in models:
            key = f"{name}|{s}"
            if key in st["runs"]:
                continue
            model, info = train(name, s, best_lr(st, name), steps, tr, va)
            torch.save(model.state_dict(), os.path.join(out, "models", f"{name}_{s}.pt"))
            st["runs"][key] = info
            save_state(out, st, sfile)
            print(f"train {key} val {info['val']:.4f} {info['train_s']:.0f}s", flush=True)


def load_model(out, name, s):
    m = build(name)
    if name != "MeanField":
        m.load_state_dict(torch.load(os.path.join(out, "models", f"{name}_{s}.pt"), map_location=DEV))
    return m


def stage_eval(out, seeds):
    data = {p: load(out, p) for p in ("test", "testg", "flux", "n8")}
    te64 = load(out, "test", torch.float64)
    Z = np.load(os.path.join(out, "data.npz"))
    rng = np.random.default_rng(11)
    M = te64["r0"].shape[0]
    Qs = torch.tensor(np.array([[[haar_so3(rng) for _ in range(6)] for _ in range(M)] for _ in range(8)]), dtype=torch.float64, device=DEV)
    rows, TE, eqrows = [], {}, []
    for name in ALL_MODELS:
        for s in (seeds if name != "MeanField" else (0,)):
            m = load_model(out, name, s)
            t0 = time.time()
            for part, d in data.items():
                pred = predict(m, d)
                e = errors(pred, d).cpu().numpy()
                TE[f"{name}|{s}|{part}"] = e
                norms = pred[:, :, 1:].norm(dim=-1)
                rows.append(dict(model=name, seed=s, split=part, td=e[:, 1:].mean(), td_last10=e[:, -10:].mean(),
                                 invalid_frac=(norms > 1 + 1e-5).float().mean().item(), max_norm=norms.max().item()))
            rows[-1]["eval_s"] = time.time() - t0
            # equivariance on all test systems x 8 random gauges, complex128
            m64 = copy.deepcopy(m).double()
            sysb = {q: te64[q] for q in "R h n J g".split()}
            r0 = te64["r0"][:, 0]
            with torch.no_grad():
                a = rollout(m64, sysb, r0)
                worst = []
                for Q in Qs:
                    Qn = torch.roll(Q, -1, 1)
                    sysg = dict(sysb, R=Q @ sysb["R"] @ Qn.transpose(-1, -2), h=torch.einsum("znxy,zny->znx", Q, sysb["h"]),
                                n=torch.einsum("znxy,zny->znx", Q, sysb["n"]))
                    b = rollout(m64, sysg, torch.einsum("znxy,zny->znx", Q, r0))
                    worst.append((0.5 * (b - torch.einsum("bnac,btnc->btna", Q, a)).norm(dim=-1)).amax((1, 2)))
                w = torch.stack(worst)
            eqrows.append(dict(model=name, seed=s, equiv_err_mean=w.mean().item(), equiv_err_max=w.max().item()))
            print(f"eval {name}|{s} {time.time() - t0:.0f}s", flush=True)
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(out, "eval_rows.csv"), index=False)
    pd.DataFrame(eqrows).to_csv(os.path.join(out, "equivariance.csv"), index=False)
    np.savez_compressed(os.path.join(out, "traj_errors.npz"), **TE)
    # exact flux sensitivity: trace distance between exact dynamics at flux f and at flux 0 (same base)
    fi = Z["flux_index"]
    ft = Z["flux_traj"]
    sens = [dict(base=int(b), flux=float(f), exact_change=float((0.5 * np.linalg.norm(ft[k][:, 1:] - ft[k - list(FLUXES).index(f)][:, 1:], axis=-1)).mean()))
            for k, (b, f) in enumerate(fi)]
    pd.DataFrame(sens).to_csv(os.path.join(out, "flux_sensitivity.csv"), index=False)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def paired_boot(d, n=10000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float(max(2 * min((bm <= 0).mean(), (bm >= 0).mean()), 1 / n))


def md(df, f=".4g"):
    cols = list(df.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        L.append("| " + " | ".join(format(v, f) if isinstance(v, (float, np.floating)) else str(v) for v in r.values) + " |")
    return "\n".join(L)


def stage_report(out, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    ev = pd.read_csv(os.path.join(out, "eval_rows.csv"))
    eq = pd.read_csv(os.path.join(out, "equivariance.csv"))
    TE = dict(np.load(os.path.join(out, "traj_errors.npz")))
    Z = np.load(os.path.join(out, "data.npz"))
    st = json.load(open(os.path.join(out, "state.json")))
    L = ["# Paper 3 (GQIN) results\n", "## Tests\n```", open(os.path.join(out, "tests.json")).read(), "```"]
    agg = ev.groupby(["split", "model"])[["td", "td_last10", "invalid_frac", "max_norm"]].agg(["mean", "std"]).reset_index()
    agg.columns = [" ".join(c).strip() for c in agg.columns]
    agg.to_csv(os.path.join(out, "table_main.csv"), index=False)
    L += ["\n## Trace-distance error by split (mean over seeds)\n", md(agg)]
    L += ["\n## Equivariance error (complex128, 80 test systems x 8 gauges)\n", md(eq.groupby("model")[["equiv_err_mean", "equiv_err_max"]].max().reset_index())]
    runs = pd.DataFrame(st["runs"].values())
    L += ["\n## Training (best LR from pilot)\n", md(runs.groupby("model")[["lr", "val", "train_s", "n_params"]].mean().reset_index())]

    def per_sys(name, part, window=slice(1, None)):
        ss = seeds if name != "MeanField" else (0,)
        return np.mean([TE[f"{name}|{s}|{part}"] for s in ss], 0)[:, window].mean(1)

    fams = []
    for part, label in (("test", "ID test"), ("testg", "Gauge-randomised test"), ("n8", "N=8 size transfer (exploratory)")):
        ours, rows = per_sys("GQIN", part), []
        for nm in ALL_MODELS[1:]:
            b = per_sys(nm, part)
            mu, lo, hi, p = paired_boot(b - ours)
            rows.append(dict(family=label, comparator=nm, ours=ours.mean(), comp=b.mean(), diff_comp_minus_ours=mu, ci_lo=lo, ci_hi=hi, rel=mu / b.mean(), p=p))
        f = pd.DataFrame(rows)
        f["p_holm"] = holm(f.p.values)
        fams.append(f)
    rows = []
    for nm in ALL_MODELS:
        dgr = per_sys(nm, "testg") - per_sys(nm, "test")
        mu, lo, hi, p = paired_boot(dgr)
        rows.append(dict(family="Gauge degradation (testg - test)", comparator=nm, ours=np.nan, comp=per_sys(nm, "test").mean(), diff_comp_minus_ours=mu, ci_lo=lo, ci_hi=hi, rel=mu / per_sys(nm, "test").mean(), p=p))
    f = pd.DataFrame(rows)
    f["p_holm"] = holm(f.p.values)
    fams.append(f)
    fi = Z["flux_index"]
    rows = []
    for fv in FLUXES:
        mask = np.isclose(fi[:, 1], fv)
        ours = per_sys("GQIN", "flux")[mask]
        b = per_sys("GQIN-noT", "flux")[mask]
        mu, lo, hi, p = paired_boot(b - ours)
        rows.append(dict(family="Flux sweep: transport-free vs GQIN", comparator=f"flux={fv:.3f}", ours=ours.mean(), comp=b.mean(), diff_comp_minus_ours=mu, ci_lo=lo, ci_hi=hi, rel=mu / b.mean(), p=p))
    f = pd.DataFrame(rows)
    f["p_holm"] = holm(f.p.values)
    fams.append(f)
    F = pd.concat(fams)
    F.to_csv(os.path.join(out, "stats_paired.csv"), index=False)
    L += ["\n## Paired bootstrap over systems (>0 favours GQIN; Holm within family)\n", md(F)]
    sens = pd.read_csv(os.path.join(out, "flux_sensitivity.csv"))
    fx = []
    for nm in ALL_MODELS:
        e = per_sys(nm, "flux")
        fx.append({"model": nm, **{f"flux={fv:.2f}": e[np.isclose(fi[:, 1], fv)].mean() for fv in FLUXES}})
    fx = pd.DataFrame(fx)
    fx.to_csv(os.path.join(out, "flux.csv"), index=False)
    L += ["\n## Flux sweep error (mean over bases)\n", md(fx), "\n## Exact flux sensitivity (TD to flux-0 dynamics)\n", md(sens.groupby("flux").exact_change.mean().reset_index())]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    tt = np.arange(T + 1) * DT
    for nm in ALL_MODELS:
        ss = seeds if nm != "MeanField" else (0,)
        for k, part in enumerate(("test", "testg")):
            ax[k].plot(tt, np.mean([TE[f"{nm}|{s}|{part}"].mean(0) for s in ss], 0), label=LABEL[nm])
        ax[2].plot(FLUXES, fx[fx.model == nm].values[0, 1:].astype(float), marker="o", label=LABEL[nm])
    ax[2].plot(FLUXES, sens.groupby("flux").exact_change.mean().values, "k--", label="exact change vs flux 0")
    for a, tl in zip(ax, ("ID test", "Gauge-randomised test", "Flux sweep")):
        a.set_title(tl)
        a.set_ylabel("trace distance")
    ax[0].set_xlabel("t")
    ax[1].set_xlabel("t")
    ax[2].set_xlabel("flux")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_main.pdf"))
    fig.savefig(os.path.join(out, "fig_main.png"), dpi=150)
    open(os.path.join(out, "report.md"), "w").write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--models", default=",".join(MODELS), help="subset for pilot/train (parallel workers)")
    ap.add_argument("--state", default="state.json", help="state file for pilot/train (parallel workers)")
    a = ap.parse_args()
    models = tuple(a.models.split(","))
    assert set(models) <= set(MODELS)
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    seeds = (0,) if a.quick else SEEDS
    steps, psteps = (30, 10) if a.quick else (STEPS, PILOT_STEPS)
    code = open(os.path.abspath(__file__), "rb").read()
    json.dump(dict(device=str(DEV), torch=torch.__version__, cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   code_sha256=hashlib.sha256(code).hexdigest(), quick=a.quick), open(os.path.join(a.out, "environment.json"), "w"), indent=1)
    sp = os.path.join(a.out, a.state)
    st = json.load(open(sp)) if os.path.exists(sp) else {}
    stages = ["gen", "tests", "pilot", "train", "eval", "report"] if a.stage == "all" else [a.stage]
    for s in stages:
        t0 = time.time()
        if s == "gen":
            stage_gen(a.out, a.quick, a.workers)
        elif s == "tests":
            stage_tests(a.out)
        elif s == "pilot":
            stage_pilot(a.out, st, psteps, models, a.state)
        elif s == "train":
            stage_train(a.out, st, steps, seeds, models, a.state)
        elif s == "merge":
            stage_merge(a.out)
        elif s == "eval":
            stage_eval(a.out, seeds)
        elif s == "report":
            stage_report(a.out, seeds)
        print(f"stage {s} done {time.time() - t0:.1f}s", flush=True)
    print("PIPELINE FINISHED")


if __name__ == "__main__":
    main()
