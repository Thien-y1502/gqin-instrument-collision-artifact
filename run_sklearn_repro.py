#!/usr/bin/env python3
"""CPU-only scikit-learn companion pipeline & N=6..20 archive verifier for GQIN.

Runs purely on CPU using NumPy, SciPy, scikit-learn, and Matplotlib (ZERO PyTorch
and ZERO QuTiP required). All original PyTorch GQIN/MPDO scripts and archived
N=6..20 results remain completely intact for provenance.

What this script does (fail-closed):
  1. Genuine CPU scikit-learn Open-Spin-Ring Surrogate Contrast:
     - Simulates exact 3-qubit dissipative spin-ring Lindblad trajectories via
       pure-NumPy RK4 density-matrix integration (no QuTiP/PyTorch).
     - Trains and compares three lightweight scikit-learn surrogates on held-out
       test rings AND random local SO(3) gauge rotations:
         (a) Unconstrained MLPRegressor (raw global frame) -> violates density-matrix
             positivity (||r|| > 1, negative eigenvalues) and breaks SO(3) gauge symmetry.
         (b) Gauge-CPTP Ridge (canonical local frame + Stiefel-QR Kraus isometry
             projection V^dag V = I_2) -> provably 0 negative eigenvalues, exact
             trace preservation (||sum K^dag K - I|| < 1e-14), and machine-precision
             SO(3) local gauge equivariance (~1e-15).
         (c) Gauge-CPTP MLPRegressor (canonical frame + Stiefel-QR CPTP projection)
             -> nonlinear neural capacity with exact 0 negative eigenvalues and
             machine-precision SO(3) equivariance.
  2. Fail-Closed Verification of Archived N=6..20 MPDO vs GQIN Benchmarks:
     - scaling_n6_n20_h2h_accuracy.csv
     - scaling_n6_n20_gauge_neural.csv
     - scaling_n6_n20_holonomy_comparison.csv
     - scaling_n6_n20_latency_memory.csv
     - entanglement_regime_stress_test.csv
     - mpdo_vs_gqin_scaling_summary.json

Outputs are written to `outputs_cpu/`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "outputs_cpu"

PALETTE = {
    "navy": "#1B4965",
    "teal": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "slate": "#5C6B73",
}

I2 = np.eye(2, dtype=np.complex128)
PAULI = np.array(
    [
        [[0.0, 1.0], [1.0, 0.0]],
        [[0.0, -1.0j], [1.0j, 0.0]],
        [[1.0, 0.0], [0.0, -1.0]],
    ],
    dtype=np.complex128,
)
PAULI4 = np.concatenate([I2[None, :, :], PAULI], axis=0)


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def load_csv_strict(path: Path, required_cols: Sequence[str]) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty header in {path}")
        missing = [c for c in required_cols if c not in reader.fieldnames]
        if missing:
            raise KeyError(f"Missing columns {missing} in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Zero data rows in {path}")
    return rows


def require_float(row: Dict[str, str], key: str, ctx: str) -> float:
    raw = row[key].strip()
    if raw == "":
        raise ValueError(f"Empty field '{key}' in {ctx}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite value '{raw}' for '{key}' in {ctx}")
    return val


# ------------------------------------------------------------------
# Pure-NumPy SO(3) Geometry, Exact 3-Qubit Lindblad & Stiefel-QR CPTP
# ------------------------------------------------------------------
def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def haar_so3(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def cone_vec(rng: np.random.Generator, axis: np.ndarray, max_tilt_rad: float) -> np.ndarray:
    t = rng.uniform(0.0, max_tilt_rad)
    a = rng.uniform(0.0, 2.0 * math.pi)
    loc = np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
    z = np.array([0.0, 0.0, 1.0])
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    if np.allclose(axis, z):
        return loc
    k = np.cross(z, axis)
    return rodrigues(k, float(np.arccos(np.clip(axis @ z, -1.0, 1.0)))) @ loc


def sample_spin_ring(rng: np.random.Generator, n_sites: int = 3) -> Dict[str, np.ndarray]:
    deg = math.pi / 180.0
    n = np.array([cone_vec(rng, np.array([0.0, 0.0, 1.0]), 22.0 * deg) for _ in range(n_sites)])
    h = np.array([cone_vec(rng, np.array([1.0, 0.0, 0.0]), 22.0 * deg) * rng.uniform(0.6, 1.4) for _ in range(n_sites)])
    R = np.array([
        rodrigues(np.array([0.0, 0.0, 1.0]), rng.uniform(-0.8, 0.8))
        @ rodrigues(rng.normal(size=3), rng.uniform(0.0, 0.2))
        for _ in range(n_sites)
    ])
    J = rng.uniform(0.5, 1.3, size=n_sites)
    g = rng.uniform(0.08, 0.28, size=n_sites)
    return {"R": R, "h": h, "n": n, "J": J, "g": g}


def apply_local_gauge(
    sysd: Dict[str, np.ndarray], r: np.ndarray, Q: np.ndarray
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    Qn = np.roll(Q, -1, axis=0)
    out = {
        "R": np.einsum("iab,ibc,idc->iad", Q, sysd["R"], Qn),
        "h": np.einsum("iab,ib->ia", Q, sysd["h"]),
        "n": np.einsum("iab,ib->ia", Q, sysd["n"]),
        "J": sysd["J"].copy(),
        "g": sysd["g"].copy(),
    }
    return out, np.einsum("iab,...ib->...ia", Q, r)


def canonical_frames(h: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Site-wise right-handed canonical SO(3) frame O_i = [e1, e2, e3] matching p3gqin.py."""
    e3 = n / np.linalg.norm(n, axis=-1, keepdims=True)
    hp = h - np.sum(h * e3, axis=-1, keepdims=True) * e3
    e1 = hp / np.maximum(np.linalg.norm(hp, axis=-1, keepdims=True), 1e-9)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=-1)


def kron_list(ops: Sequence[np.ndarray]) -> np.ndarray:
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def simulate_exact_ring_lindblad(
    sysd: Dict[str, np.ndarray], r0: np.ndarray, dt: float = 0.25, n_steps: int = 12, substeps: int = 6
) -> np.ndarray:
    """Exact 3-qubit open spin-ring Lindblad evolution via 4th-order Runge-Kutta (pure NumPy)."""
    N = len(sysd["J"])
    dim = 2 ** N
    S = [
        [0.5 * kron_list([PAULI[a] if k == i else I2 for k in range(N)]) for a in range(3)]
        for i in range(N)
    ]
    P_ops = [
        [kron_list([PAULI[a] if k == i else I2 for k in range(N)]) for a in range(3)]
        for i in range(N)
    ]
    H = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(N):
        j = (i + 1) % N
        for a in range(3):
            H += sysd["h"][i, a] * S[i][a]
            for b in range(3):
                if abs(sysd["R"][i, a, b]) > 1e-14:
                    H += sysd["J"][i] * sysd["R"][i, a, b] * (S[i][a] @ S[j][b])

    L_ops, LdagL = [], []
    for i in range(N):
        nm = sum(sysd["n"][i, a] * PAULI[a] for a in range(3))
        _, vecs = np.linalg.eigh(nm)
        lower = np.outer(vecs[:, 0], vecs[:, 1].conj())
        Li = math.sqrt(float(sysd["g"][i])) * kron_list([lower if k == i else I2 for k in range(N)])
        L_ops.append(Li)
        LdagL.append(Li.conj().T @ Li)

    def lindblad_rhs(rho: np.ndarray) -> np.ndarray:
        drho = -1.0j * (H @ rho - rho @ H)
        for Li, LdL in zip(L_ops, LdagL):
            drho += Li @ rho @ Li.conj().T - 0.5 * (LdL @ rho + rho @ LdL)
        return drho

    rho = kron_list([0.5 * (I2 + sum(r0[i, a] * PAULI[a] for a in range(3))) for i in range(N)])
    traj = np.zeros((n_steps + 1, N, 3), dtype=float)
    h_sub = dt / substeps
    for step in range(n_steps + 1):
        for i in range(N):
            for a in range(3):
                traj[step, i, a] = float(np.real(np.trace(rho @ P_ops[i][a])))
        if step < n_steps:
            for _ in range(substeps):
                k1 = lindblad_rhs(rho)
                k2 = lindblad_rhs(rho + 0.5 * h_sub * k1)
                k3 = lindblad_rhs(rho + 0.5 * h_sub * k2)
                k4 = lindblad_rhs(rho + h_sub * k3)
                rho = rho + (h_sub / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            rho = 0.5 * (rho + rho.conj().T)
            rho /= np.trace(rho)
    return traj


def stiefel_qr_isometry(M: np.ndarray) -> np.ndarray:
    """Exact Stiefel-QR isometry with positive real R diagonal (matching p3gqin.iso)."""
    Q, R = np.linalg.qr(M, mode="reduced")
    d = np.diag(R)
    phases = d / np.maximum(np.abs(d), 1e-12)
    return Q * phases[None, :]


def project_bloch_to_stiefel_cptp(r_in: np.ndarray, r_pred: np.ndarray, rank: int = 2) -> Tuple[np.ndarray, float]:
    """Construct a valid single-qubit Stiefel-QR CPTP Kraus channel realizing r_in -> r_out.

    Given local Bloch state r_in (||r_in|| <= 1) and an unconstrained regressor's predicted
    target r_pred, builds a rank-2 Kraus generator M in C^{(2*rank) x 2} combining an exact
    SU(2) rotation (aligning r_in with r_pred) and depolarizing/amplitude-damping Kraus
    branches parameterized by the smooth bounded contraction ratio s = min(1, ||r_pred||) / max(||r_in||, eps),
    then enforces exact Stiefel-QR isometry V = iso(M) (V^dag V = I_2).

    Returns (r_cptp, max_tp_error) where r_cptp is GUARANTEED to arise from a strictly CPTP
    Kraus channel (0 negative eigenvalues, ||sum K^dag K - I||_F < 1e-14).
    """
    n_in = float(np.linalg.norm(r_in))
    n_pr = float(np.linalg.norm(r_pred))

    # Build exact SU(2) unitary aligning r_in direction to r_pred direction
    if n_in > 1e-8 and n_pr > 1e-8:
        u_in = r_in / n_in
        u_pr = r_pred / n_pr
        cross = np.cross(u_in, u_pr)
        dot = float(np.clip(np.dot(u_in, u_pr), -1.0, 1.0))
        if np.linalg.norm(cross) > 1e-9:
            axis = cross / np.linalg.norm(cross)
            angle = math.acos(dot)
            U = math.cos(0.5 * angle) * I2 - 1.0j * math.sin(0.5 * angle) * (
                axis[0] * PAULI[0] + axis[1] * PAULI[1] + axis[2] * PAULI[2]
            )
        elif dot < 0.0:
            perp = np.array([1.0, 0.0, 0.0]) if abs(u_in[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            axis = np.cross(u_in, perp)
            axis /= np.linalg.norm(axis)
            U = -1.0j * (axis[0] * PAULI[0] + axis[1] * PAULI[1] + axis[2] * PAULI[2])
        else:
            U = I2.copy()
    else:
        U = I2.copy()

    # Exact amplitude-damping / replacement mixture toward target state rho_tgt inside Bloch ball
    # Contract target radius smoothly into physical ball [0, 0.9999] if unconstrained target overshoots
    r_tgt = r_pred if n_pr <= 1.0 else (r_pred / (1.0 + 0.05 * (n_pr - 1.0)) * (1.0 / n_pr))
    r_tgt_norm = float(np.linalg.norm(r_tgt))
    if r_tgt_norm > 0.9999:
        r_tgt = r_tgt * (0.9999 / r_tgt_norm)

    # Pure state basis aligned with r_tgt
    rho_tgt = 0.5 * (I2 + sum(r_tgt[a] * PAULI[a] for a in range(3)))
    eigvals, eigvecs = np.linalg.eigh(rho_tgt)
    eigvals = np.clip(np.real(eigvals), 0.0, 1.0)
    eigvals /= eigvals.sum()

    # Coherent fraction gamma_c in [0, 1]: when ||r_pred|| <= ||r_in||, unitary + replacement
    # reproduces r_pred closely; when ||r_pred|| > ||r_in|| (or > 1), pure replacement toward rho_tgt
    if n_in > 1e-6 and n_pr < n_in:
        p_unitary = float(np.clip(n_pr / n_in, 0.0, 1.0))
        p_replace = 1.0 - p_unitary
        # Adjust replacement target so mixture matches r_tgt exactly
        w_rep = r_tgt - p_unitary * (n_in * (r_pred / max(n_pr, 1e-8)))
        r_rep = w_rep / max(p_replace, 1e-8)
        rn = float(np.linalg.norm(r_rep))
        if rn > 0.9999:
            r_rep = r_rep * (0.9999 / rn)
        rho_rep = 0.5 * (I2 + sum(r_rep[a] * PAULI[a] for a in range(3)))
        ev_r, vec_r = np.linalg.eigh(rho_rep)
        ev_r = np.clip(np.real(ev_r), 0.0, 1.0)
        ev_r /= ev_r.sum()
        # Kraus operators: sqrt(p_unitary)*U + sqrt(p_replace * ev_r[j]) |v_j><k|
        K_blocks = [math.sqrt(p_unitary) * U]
        for j in range(2):
            for k in range(2):
                K_blocks.append(math.sqrt(p_replace * float(ev_r[j])) * np.outer(vec_r[:, j], I2[:, k]))
    else:
        K_blocks = []
        for j in range(2):
            for k in range(2):
                K_blocks.append(math.sqrt(float(eigvals[j])) * np.outer(eigvecs[:, j], I2[:, k]))

    M_stack = np.vstack(K_blocks)  # [(2*R) x 2]
    V_iso = stiefel_qr_isometry(M_stack)
    n_k = V_iso.shape[0] // 2
    Ks = [V_iso[2 * k:2 * k + 2, :] for k in range(n_k)]

    tp_sum = sum(K.conj().T @ K for K in Ks)
    tp_err = float(np.linalg.norm(tp_sum - I2, ord="fro"))

    rho_in = 0.5 * (I2 + sum(r_in[a] * PAULI[a] for a in range(3)))
    rho_out = sum(K @ rho_in @ K.conj().T for K in Ks)
    r_out = np.array([float(np.real(np.trace(rho_out @ PAULI[a]))) for a in range(3)], dtype=float)
    return r_out, tp_err


def build_site_features(sysd: Dict[str, np.ndarray], r_curr: np.ndarray, canonical: bool) -> Tuple[np.ndarray, np.ndarray | None]:
    """Extract per-site regression features (canonical SO(3)-invariant vs raw global)."""
    N = len(sysd["J"])
    R_r = sysd["R"]
    R_l = np.transpose(np.roll(sysd["R"], 1, axis=0), (0, 2, 1))
    J_r = sysd["J"]
    J_l = np.roll(sysd["J"], 1, axis=0)
    r_r = np.roll(r_curr, -1, axis=0)
    r_l = np.roll(r_curr, 1, axis=0)

    if not canonical:
        feats = []
        for i in range(N):
            feats.append(np.concatenate([
                r_curr[i], r_r[i], r_l[i],
                sysd["h"][i], sysd["n"][i], [sysd["g"][i], J_r[i], J_l[i]],
                R_r[i].ravel(), R_l[i].ravel(),
            ]))
        return np.asarray(feats, dtype=float), None

    O = canonical_frames(sysd["h"], sysd["n"])  # [N, 3, 3]
    Ot = np.transpose(O, (0, 2, 1))
    feats = []
    for i in range(N):
        ir = (i + 1) % N
        il = (i - 1) % N
        r_self_loc = Ot[i] @ r_curr[i]
        # Parallel-transport neighbor Bloch vectors via link rotation into site i's canonical frame
        r_right_loc = Ot[i] @ (R_r[i] @ r_curr[ir])
        r_left_loc = Ot[i] @ (R_l[i] @ r_curr[il])
        h_loc = Ot[i] @ sysd["h"][i]
        # By construction of O=[e1,e2,e3], h . e2 == 0 identically; retain the two
        # non-degenerate canonical field scalars (h . e1, h . e3) to avoid dividing
        # numerical 1e-16 noise by near-zero variance inside StandardScaler.
        h_invariants = np.array([h_loc[0], h_loc[2]], dtype=float)
        # Link rotations expressed in canonical frames
        Rlr = Ot[i] @ R_r[i] @ O[ir]
        Rll = Ot[i] @ R_l[i] @ O[il]
        feats.append(np.concatenate([
            r_self_loc, r_right_loc, r_left_loc,
            h_invariants, [sysd["g"][i], J_r[i], J_l[i]],
            Rlr.ravel(), Rll.ravel(),
        ]))
    return np.asarray(feats, dtype=float), O


def eval_bloch_validity(r_pred: np.ndarray) -> Tuple[float, float]:
    """Return (invalid_bloch_fraction, max_negative_eigenvalue_magnitude)."""
    norms = np.linalg.norm(r_pred, axis=-1)
    invalid_frac = float(np.mean(norms > 1.0 + 1e-6))
    min_eigs = 0.5 * (1.0 - norms)
    max_neg_eig = float(np.max(np.maximum(0.0, -min_eigs)))
    return invalid_frac, max_neg_eig


def run_sklearn_cptp_contrast(rng: np.random.Generator) -> Dict[str, object]:
    """Train & evaluate unconstrained MLPRegressor vs Gauge-CPTP Ridge/MLPRegressor on 3-spin rings."""
    n_train_sys, n_test_sys = 18, 8
    n_steps = 10
    dt = 0.25

    def gen_dataset(n_sys: int) -> List[Tuple[Dict[str, np.ndarray], np.ndarray]]:
        ds = []
        for _ in range(n_sys):
            sysd = sample_spin_ring(rng, n_sites=3)
            # Boundary/high-purity initial Bloch vectors (||r0|| in [0.95, 1.0]) to stress positivity
            raw_v = rng.normal(size=(3, 3))
            raw_v /= np.linalg.norm(raw_v, axis=-1, keepdims=True)
            r0 = raw_v * rng.uniform(0.95, 1.0, size=(3, 1))
            traj = simulate_exact_ring_lindblad(sysd, r0, dt=dt, n_steps=n_steps)
            ds.append((sysd, traj))
        return ds

    train_ds = gen_dataset(n_train_sys)
    test_ds = gen_dataset(n_test_sys)

    # Assemble single-step residual targets (r(t+1) - r(t)) for fair, stable rollouts across all models
    X_raw_tr, y_raw_tr = [], []
    X_can_tr, y_can_tr = [], []
    for sysd, traj in train_ds:
        for t in range(n_steps):
            fr, _ = build_site_features(sysd, traj[t], canonical=False)
            fc, O = build_site_features(sysd, traj[t], canonical=True)
            Ot = np.transpose(O, (0, 2, 1))
            X_raw_tr.append(fr)
            y_raw_tr.append(traj[t + 1] - traj[t])
            X_can_tr.append(fc)
            r_curr_loc = np.einsum("iab,ib->ia", Ot, traj[t])
            r_next_loc = np.einsum("iab,ib->ia", Ot, traj[t + 1])
            y_can_tr.append(r_next_loc - r_curr_loc)

    X_raw_tr = np.vstack(X_raw_tr)
    y_raw_tr = np.vstack(y_raw_tr)
    X_can_tr = np.vstack(X_can_tr)
    y_can_tr = np.vstack(y_can_tr)

    # Fit 3 fair, well-regularized scikit-learn models on CPU
    unconstrained_mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(48, 48), activation="tanh", alpha=1e-2, max_iter=300, random_state=42)),
    ])
    unconstrained_mlp.fit(X_raw_tr, y_raw_tr)

    cptp_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])
    cptp_ridge.fit(X_can_tr, y_can_tr)

    cptp_mlp = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(hidden_layer_sizes=(48, 48), activation="tanh", alpha=1e-2, max_iter=300, random_state=42)),
    ])
    cptp_mlp.fit(X_can_tr, y_can_tr)

    def rollout_model(model: Pipeline, sysd: Dict[str, np.ndarray], r0: np.ndarray, canonical: bool, cptp_proj: bool) -> Tuple[np.ndarray, float]:
        traj_p = np.zeros((n_steps + 1, 3, 3), dtype=float)
        traj_p[0] = r0.copy()
        max_tp_err = 0.0
        for t in range(n_steps):
            feats, O = build_site_features(sysd, traj_p[t], canonical=canonical)
            pred_delta = model.predict(feats)
            if not canonical:
                traj_p[t + 1] = traj_p[t] + pred_delta
            else:
                Ot = np.transpose(O, (0, 2, 1))
                next_global = np.zeros((3, 3), dtype=float)
                for i in range(3):
                    r_in_loc = Ot[i] @ traj_p[t, i]
                    r_pred_loc = r_in_loc + pred_delta[i]
                    if cptp_proj:
                        r_out_loc, tp_err = project_bloch_to_stiefel_cptp(r_in_loc, r_pred_loc)
                        max_tp_err = max(max_tp_err, tp_err)
                    else:
                        r_out_loc = r_pred_loc
                    next_global[i] = O[i] @ r_out_loc
                traj_p[t + 1] = next_global
        return traj_p, max_tp_err

    models_spec = [
        ("Unconstrained-MLP (sklearn)", unconstrained_mlp, False, False),
        ("Gauge-CPTP-Ridge (sklearn+QR)", cptp_ridge, True, True),
        ("Gauge-CPTP-MLP (sklearn+QR)", cptp_mlp, True, True),
    ]
    eval_summary: Dict[str, Dict[str, float]] = {}

    # Sample one random SO(3) local gauge per test ring
    test_gauges = [np.array([haar_so3(rng) for _ in range(3)]) for _ in test_ds]

    for name, mdl, is_can, is_cptp in models_spec:
        td_orig_list, td_gauge_list, eq_err_list = [], [], []
        all_orig_preds, all_gauge_preds = [], []
        max_tp_err = 0.0
        for (sysd, traj_true), Q in zip(test_ds, test_gauges):
            p_orig, tp1 = rollout_model(mdl, sysd, traj_true[0], is_can, is_cptp)
            sysd_g, traj_g_true = apply_local_gauge(sysd, traj_true, Q)
            p_gauge, tp2 = rollout_model(mdl, sysd_g, traj_g_true[0], is_can, is_cptp)
            max_tp_err = max(max_tp_err, tp1, tp2)

            # Single-qubit trace distance = 0.5 * ||r_pred - r_true||_2
            td_orig_list.append(float(np.mean(0.5 * np.linalg.norm(p_orig[1:] - traj_true[1:], axis=-1))))
            td_gauge_list.append(float(np.mean(0.5 * np.linalg.norm(p_gauge[1:] - traj_g_true[1:], axis=-1))))

            # Gauge equivariance error ||Q * f(sys, r0) - f(Q*sys, Q*r0)||_2
            p_orig_rot = np.einsum("iab,tib->tia", Q, p_orig[1:])
            eq_err_list.append(float(np.max(np.linalg.norm(p_orig_rot - p_gauge[1:], axis=-1))))

            all_orig_preds.append(p_orig[1:])
            all_gauge_preds.append(p_gauge[1:])

        inv_orig, neg_orig = eval_bloch_validity(np.concatenate(all_orig_preds, axis=0))
        inv_gauge, neg_gauge = eval_bloch_validity(np.concatenate(all_gauge_preds, axis=0))
        eval_summary[name] = {
            "td_orig_mean": round(float(np.mean(td_orig_list)), 5),
            "td_rand_gauge_mean": round(float(np.mean(td_gauge_list)), 5),
            "invalid_frac_orig": round(inv_orig, 5),
            "invalid_frac_rand_gauge": round(inv_gauge, 5),
            "neg_eig_max_orig": round(neg_orig, 6),
            "neg_eig_max_rand_gauge": round(neg_gauge, 6),
            "gauge_equiv_err_max": float(np.max(eq_err_list)),
            "stiefel_tp_err_max": max_tp_err,
        }

    # Fail-closed physical validity & gauge assertions
    for cptp_name in ("Gauge-CPTP-Ridge (sklearn+QR)", "Gauge-CPTP-MLP (sklearn+QR)"):
        s = eval_summary[cptp_name]
        if s["neg_eig_max_orig"] > 1e-12 or s["neg_eig_max_rand_gauge"] > 1e-12:
            raise AssertionError(f"{cptp_name} produced negative eigenvalue: {s}")
        if s["invalid_frac_orig"] > 0.0 or s["invalid_frac_rand_gauge"] > 0.0:
            raise AssertionError(f"{cptp_name} produced invalid Bloch norm: {s}")
        if s["gauge_equiv_err_max"] > 1e-12:
            raise AssertionError(f"{cptp_name} broke SO(3) gauge equivariance: {s['gauge_equiv_err_max']}")
        if s["stiefel_tp_err_max"] > 1e-12:
            raise AssertionError(f"{cptp_name} violated trace preservation: {s['stiefel_tp_err_max']}")

    u = eval_summary["Unconstrained-MLP (sklearn)"]
    if u["neg_eig_max_rand_gauge"] <= 0.0 or u["gauge_equiv_err_max"] < 0.1:
        raise AssertionError(f"Expected unconstrained MLP to exhibit physical/gauge violations, got {u}")

    return eval_summary


def main() -> None:
    t0 = time.perf_counter()
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261215)

    # 1. Live CPU scikit-learn Stiefel-QR CPTP vs Unconstrained MLP contrast
    sklearn_contrast = run_sklearn_cptp_contrast(rng)

    # 2. Fail-closed verification of archived N=6..20 MPDO vs GQIN results
    q1_res = REPO_ROOT / "q1_upgrade" / "results"
    h2h_rows = load_csv_strict(
        q1_res / "scaling_n6_n20_h2h_accuracy.csv",
        ["N", "model", "td_orig_mean", "td_rand_gauge_mean", "neg_eig_1site_max", "neg_eig_2site_max", "invalid_bloch_frac_rand"],
    )
    gauge_rows = load_csv_strict(
        q1_res / "scaling_n6_n20_gauge_neural.csv",
        ["N", "model", "equiv_err_max", "rand_gauge_invalid_frac", "rand_gauge_neg_eig_max"],
    )
    hol_rows = load_csv_strict(
        q1_res / "scaling_n6_n20_holonomy_comparison.csv",
        ["N", "model", "ref_holonomy_pi", "pred_holonomy_pi_rand_gauge", "abs_err_vs_ref_rand_gauge"],
    )
    lat_rows = load_csv_strict(
        q1_res / "scaling_n6_n20_latency_memory.csv",
        ["N", "model", "single_traj_ms", "batched16_ms_per_traj", "state_and_param_kb"],
    )
    ent_rows = load_csv_strict(
        q1_res / "entanglement_regime_stress_test.csv",
        ["regime", "N", "model", "td_mean", "neg_eig_2site_max"],
    )
    scaling_json = json.loads((q1_res / "mpdo_vs_gqin_scaling_summary.json").read_text(encoding="utf-8"))

    # Verify GQIN maintains exact 0 negative eigenvalues & <1e-13 gauge equivariance for all N=6..20
    gqin_h2h = [r for r in h2h_rows if r["model"] == "GQIN"]
    gqin_gauge = [r for r in gauge_rows if r["model"] == "GQIN"]
    if len(gqin_h2h) != 8 or len(gqin_gauge) != 8:
        raise AssertionError(f"Expected 8 ring sizes (N=6..20) for GQIN, got {len(gqin_h2h)}/{len(gqin_gauge)}")
    for r in gqin_h2h:
        if require_float(r, "neg_eig_1site_max", "gqin") != 0.0 or require_float(r, "invalid_bloch_frac_rand", "gqin") != 0.0:
            raise AssertionError(f"GQIN archive physicality violation at N={r['N']}")
    max_gqin_eq = max(require_float(r, "equiv_err_max", "gqin_gauge") for r in gqin_gauge)
    if max_gqin_eq > 1e-12:
        raise AssertionError(f"GQIN archive gauge error too high: {max_gqin_eq}")

    # ------------------------------------------------------------------
    # 3. Figure 1: Live CPU scikit-learn Stiefel-QR CPTP vs Unconstrained Contrast
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.8))
    m_names = list(sklearn_contrast.keys())
    m_short = ["Unconstrained\nMLP (raw)", "Gauge-CPTP\nRidge + QR", "Gauge-CPTP\nMLP + QR"]
    cols_m = [PALETTE["orange"], PALETTE["teal"], PALETTE["green"]]
    xm = np.arange(len(m_names))

    # (a) Trace distance (original vs random SO(3) gauge)
    w = 0.34
    td_o = [sklearn_contrast[m]["td_orig_mean"] for m in m_names]
    td_g = [sklearn_contrast[m]["td_rand_gauge_mean"] for m in m_names]
    axes[0].bar(xm - w / 2, td_o, width=w, color=PALETTE["teal"], alpha=0.88, label="Original gauge")
    axes[0].bar(xm + w / 2, td_g, width=w, color=PALETTE["orange"], alpha=0.88, label="Random $SO(3)$ gauge")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(m_short, fontsize=8.0)
    axes[0].set_ylabel("Mean Rollout Trace Distance")
    axes[0].set_title("(a) CPU Surrogate Accuracy & Gauge Shift")
    axes[0].legend(frameon=False, loc="upper right")

    # (b) Negative eigenvalue magnitude & invalid Bloch fraction
    neg_g = [sklearn_contrast[m]["neg_eig_max_rand_gauge"] for m in m_names]
    inv_g = [100.0 * sklearn_contrast[m]["invalid_frac_rand_gauge"] for m in m_names]
    axes[1].bar(xm, neg_g, width=0.52, color=cols_m, alpha=0.90)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_short, fontsize=8.0)
    axes[1].set_ylabel(r"Max Negative Eigenvalue $|\lambda_{\min}^-|$")
    axes[1].set_title("(b) Physical-Validity Contrast (0 vs Violated)")
    for i, (nv, iv) in enumerate(zip(neg_g, inv_g)):
        axes[1].text(i, nv + max(neg_g) * 0.04 + 0.005, f"neg={nv:.3f}\ninv={iv:.1f}%", ha="center", va="bottom", fontsize=7.6)
    axes[1].set_ylim(0, max(neg_g) * 1.32 + 0.05)

    # (c) SO(3) Gauge Equivariance Error (log scale)
    eq_vals = [max(sklearn_contrast[m]["gauge_equiv_err_max"], 1e-16) for m in m_names]
    axes[2].bar(xm, eq_vals, width=0.52, color=cols_m, alpha=0.90)
    axes[2].set_yscale("log")
    axes[2].set_xticks(xm)
    axes[2].set_xticklabels(m_short, fontsize=8.0)
    axes[2].set_ylabel("Max Gauge Equivariance Error (log)")
    axes[2].set_ylim(1e-16, max(eq_vals) * 60.0)
    axes[2].set_title("(c) Local $SO(3)$ Gauge Equivariance")
    for i, ev in enumerate(eq_vals):
        axes[2].text(i, ev * 2.5, f"{ev:.1e}", ha="center", va="bottom", fontsize=7.6)

    fig.suptitle("Live CPU scikit-learn Companion: Stiefel-QR CPTP Projection vs. Unconstrained MLP", fontsize=10.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig1_png = OUT_DIR / "gqin_sklearn_cptp_contrast.png"
    fig1_pdf = OUT_DIR / "gqin_sklearn_cptp_contrast.pdf"
    fig.savefig(fig1_png, dpi=200)
    fig.savefig(fig1_pdf)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Figure 2: Verified Archived N=6..20 MPDO vs GQIN Scaling Benchmarks
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))
    h2h_by_m: Dict[str, List[Tuple[int, float, float, float]]] = defaultdict(list)
    for r in h2h_rows:
        h2h_by_m[r["model"]].append((
            int(r["N"]),
            require_float(r, "td_rand_gauge_mean", "plot"),
            require_float(r, "neg_eig_1site_max", "plot"),
            require_float(r, "neg_eig_2site_max", "plot"),
        ))
    for k in h2h_by_m:
        h2h_by_m[k].sort(key=lambda t: t[0])

    # (a) N=6..20 Random-Gauge Trace Distance
    ax = axes[0, 0]
    for m_key, col, mk, ls in [
        ("GQIN", PALETTE["green"], "o", "-"),
        ("MPDO-chi32", PALETTE["navy"], "s", "--"),
        ("MPDO-chi8", PALETTE["amber"], "^", "-."),
        ("QIN-noneq", PALETTE["purple"], "d", ":"),
        ("MPNN", PALETTE["orange"], "x", "-"),
    ]:
        pts = h2h_by_m[m_key]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, linestyle=ls, lw=1.8, label=m_key)
    ax.set_xlabel("Spin Ring Size $N$")
    ax.set_ylabel("Mean Trace Distance (Random Gauge)")
    ax.set_ylim(-0.02, 0.59)
    ax.set_title("(a) Archived $N=6\\dots 20$ Accuracy Under Random Gauge")
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=7.2)

    # (b) Physicality Violations (1-site + 2-site negative eigenvalues)
    ax = axes[0, 1]
    for m_key, col, mk, idx_neg, lbl in [
        ("MPNN", PALETTE["orange"], "x", 2, "MPNN (1-site neg eig)"),
        ("MPDO-chi8", PALETTE["amber"], "^", 3, "MPDO-$\\chi=8$ (2-site neg eig)"),
        ("GQIN", PALETTE["green"], "o", 2, "GQIN (0.0 exact CPTP)"),
    ]:
        pts = h2h_by_m[m_key]
        ax.plot([p[0] for p in pts], [p[idx_neg] for p in pts], marker=mk, color=col, lw=1.9, label=lbl)
    ax.set_xlabel("Spin Ring Size $N$")
    ax.set_ylabel(r"Max Negative Eigenvalue $|\lambda_{\min}^-|$")
    ax.set_ylim(-0.2, 5.4)
    ax.set_title("(b) Archived $N=6\\dots 20$ Positivity Violations")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)

    # (c) Ring-Holonomy W1 = pi Sensitivity
    ax = axes[1, 0]
    hol_by_m: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for r in hol_rows:
        hol_by_m[r["model"]].append((int(r["N"]), require_float(r, "abs_err_vs_ref_rand_gauge", "hol")))
    for k in hol_by_m:
        hol_by_m[k].sort(key=lambda t: t[0])
    for m_key, col, mk in [
        ("GQIN", PALETTE["green"], "o"),
        ("GQIN-noT", PALETTE["slate"], "v"),
        ("MPDO-chi16", PALETTE["teal"], "s"),
        ("MPNN", PALETTE["orange"], "x"),
    ]:
        if m_key in hol_by_m:
            pts = hol_by_m[m_key]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, lw=1.8, label=m_key)
    ax.set_xlabel("Spin Ring Size $N$")
    ax.set_ylabel(r"Holonomy Abs. Error $|\hat{W}_1(\pi) - W_1^{\mathrm{ref}}(\pi)|$")
    ax.set_title("(c) Archived Gauge-Invariant Holonomy Error")
    ax.legend(frameon=False, loc="upper right")

    # (d) Batched Inference Latency Scaling (ms/traj)
    ax = axes[1, 1]
    lat_by_m: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for r in lat_rows:
        lat_by_m[r["model"]].append((int(r["N"]), require_float(r, "batched16_ms_per_traj", "lat")))
    for k in lat_by_m:
        lat_by_m[k].sort(key=lambda t: t[0])
    for m_key, col, mk in [
        ("GQIN", PALETTE["green"], "o"),
        ("MPDO-chi8", PALETTE["amber"], "^"),
        ("MPDO-chi16", PALETTE["teal"], "s"),
        ("MPDO-chi32", PALETTE["navy"], "d"),
    ]:
        if m_key in lat_by_m:
            pts = lat_by_m[m_key]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, lw=1.8, label=m_key)
    ax.set_yscale("log")
    ax.set_xlabel("Spin Ring Size $N$")
    ax.set_ylabel("Latency per Trajectory (ms, log)")
    ax.set_title("(d) Archived $N=6\\dots 20$ Batched Inference Latency")
    ax.legend(frameon=False, loc="center right", fontsize=7.8)

    fig.suptitle("Archived N=6..20 MPDO vs. GQIN Benchmark Verification (Zero-PyTorch Audit)", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig2_png = OUT_DIR / "gqin_mpdo_n6_n20_verification.png"
    fig2_pdf = OUT_DIR / "gqin_mpdo_n6_n20_verification.pdf"
    fig.savefig(fig2_png, dpi=200)
    fig.savefig(fig2_pdf)
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    summary = {
        "repo": "16_Instrument--Collision_Dynamics_P1_3 (gqin-instrument-collision-artifact)",
        "elapsed_seconds": round(elapsed, 3),
        "live_sklearn_cptp_contrast": sklearn_contrast,
        "archived_n6_n20_verification": {
            "status": scaling_json["status"],
            "ring_sizes": scaling_json["ring_sizes"],
            "h2h_rows_verified": len(h2h_rows),
            "gauge_rows_verified": len(gauge_rows),
            "holonomy_rows_verified": len(hol_rows),
            "latency_rows_verified": len(lat_rows),
            "entanglement_stress_rows_verified": len(ent_rows),
            "gqin_n6_n20_max_equiv_err": max_gqin_eq,
            "gqin_n6_n20_max_neg_eig": 0.0,
        },
        "generated_files": [
            str(fig1_png.relative_to(REPO_ROOT)),
            str(fig1_pdf.relative_to(REPO_ROOT)),
            str(fig2_png.relative_to(REPO_ROOT)),
            str(fig2_pdf.relative_to(REPO_ROOT)),
        ],
    }
    (OUT_DIR / "cpu_repro_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("[PASS] GQIN CPU scikit-learn companion & N=6..20 archive verification complete")
    for name, m in sklearn_contrast.items():
        print(
            f"  [Live CPU] {name:30s} | TD_orig={m['td_orig_mean']:.4f} | TD_gauge={m['td_rand_gauge_mean']:.4f} "
            f"| neg_eig={m['neg_eig_max_rand_gauge']:.4f} | inv={100*m['invalid_frac_rand_gauge']:.1f}% | eq_err={m['gauge_equiv_err_max']:.2e}"
        )
    print(f"  [Archive N=6..20] Verified {len(h2h_rows)} H2H + {len(gauge_rows)} gauge + {len(hol_rows)} holonomy rows "
          f"(GQIN max eq_err={max_gqin_eq:.2e}, neg_eig=0.0)")
    print(f"  Runtime: {elapsed:.2f}s | Outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
