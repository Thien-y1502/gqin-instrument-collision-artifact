"""E1 data: exact Lindblad dynamics of a dissipative XXZ ring (QuTiP), recorded as single-site Bloch vectors.

Ground truth is the full many-body density matrix; models only see single-site marginals,
so every model faces the same irreducible mean-field/Markov closure error.
"""
import argparse
import json
import time
import numpy as np
import qutip as qt
from scipy.sparse.linalg import expm_multiply
from qutils import bloch_to_rho_np, rho_to_bloch_np, random_pure_bloch

REGIMES = {
    # name: (J, Delta, hx, gamma_1 (amplitude damping), gamma_phi (dephasing))
    "R1": dict(J=1.0, Delta=0.5, hx=0.6, g1=0.10, gphi=0.05),
    "R2": dict(J=1.0, Delta=0.5, hx=0.6, g1=0.03, gphi=0.01),
}


def build_liouvillian(N, J, Delta, hx, g1, gphi):
    sx, sy, sz, sm = qt.sigmax(), qt.sigmay(), qt.sigmaz(), qt.sigmam()

    def op(o, k):
        ops = [qt.qeye(2)] * N
        ops[k] = o
        return qt.tensor(ops)

    H = 0
    for i in range(N):
        j = (i + 1) % N
        H += J * (op(sx, i) * op(sx, j) + op(sy, i) * op(sy, j) + Delta * op(sz, i) * op(sz, j))
        H += hx * op(sx, i)
    c_ops = [np.sqrt(g1) * op(sm, i) for i in range(N)] + [np.sqrt(gphi / 2.0) * op(sz, i) for i in range(N)]
    L = qt.liouvillian(H, c_ops)
    return H, c_ops, L


def product_rho_vec(bloch):
    """bloch [N,3] -> column-stacked vec of the product density matrix."""
    rho = np.array([[1.0]], dtype=np.complex128)
    for r in bloch:
        rho = np.kron(rho, bloch_to_rho_np(r))
    return rho.flatten(order="F")


def marginals_from_vecs(V, N):
    """V [D*D, B] column-stacked vecs -> Bloch [B, N, 3] single-site marginals."""
    D = 2 ** N
    B = V.shape[1]
    rho = V.T.reshape(B, D, D).transpose(0, 2, 1)  # undo column stacking
    rho = rho.reshape((B,) + (2,) * (2 * N))
    out = np.zeros((B, N, 3))
    letters = "abcdefghijklmnopqrstuvwxyz"
    for k in range(N):
        row = list(letters[:N])
        col = list(letters[:N])
        col_k = "Z"
        for m in range(N):
            if m != k:
                col[m] = row[m]
        row[k] = "Y"
        col[k] = col_k
        expr = "B" + "".join(row) + "".join(col) + "->BYZ"
        red = np.einsum(expr, rho)
        out[:, k] = rho_to_bloch_np(red)
    return out


def simulate(N, regime, n_traj, dt, K, seed, batch=64):
    p = REGIMES[regime]
    _, _, L = build_liouvillian(N, **p)
    Ls = L.data.as_scipy().tocsc()
    rng = np.random.default_rng(seed)
    init = random_pure_bloch(rng, (n_traj, N))
    traj = np.zeros((n_traj, K + 1, N, 3))
    for s in range(0, n_traj, batch):
        e = min(n_traj, s + batch)
        V0 = np.stack([product_rho_vec(init[b]) for b in range(s, e)], axis=1)
        Vs = expm_multiply(Ls, V0, start=0.0, stop=K * dt, num=K + 1, endpoint=True)
        for k in range(K + 1):
            traj[s:e, k] = marginals_from_vecs(Vs[k], N)
    return traj


def crosscheck_mesolve(N, regime, dt, K, seed):
    """Validate the expm_multiply pipeline against qutip.mesolve on one trajectory."""
    p = REGIMES[regime]
    H, c_ops, _ = build_liouvillian(N, **p)
    rng = np.random.default_rng(seed)
    b0 = random_pure_bloch(rng, (N,))
    rho0 = qt.tensor([qt.Qobj(bloch_to_rho_np(r)) for r in b0])
    tl = np.arange(K + 1) * dt
    res = qt.mesolve(H, rho0, tl, c_ops)
    ref = np.array([[rho_to_bloch_np(st.ptrace(k).full()) for k in range(N)] for st in res.states])
    _, _, L = build_liouvillian(N, **p)
    Vs = expm_multiply(L.data.as_scipy().tocsc(), product_rho_vec(b0)[:, None], start=0.0, stop=K * dt, num=K + 1, endpoint=True)
    mine = np.array([marginals_from_vecs(Vs[k], N)[0] for k in range(K + 1)])
    return float(np.abs(ref - mine).max())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="R1")
    ap.add_argument("--out", default="../data")
    args = ap.parse_args()
    dt, K = 0.25, 40
    t0 = time.time()
    err = crosscheck_mesolve(5, args.regime, dt, 12, seed=123)
    print("mesolve cross-check max |dr| =", err)
    assert err < 1e-5
    splits = {"train": (6, 256, 1), "val": (6, 64, 2), "test": (6, 128, 3), "test_N8": (8, 64, 4)}
    meta = {"regime": args.regime, "params": REGIMES[args.regime], "dt": dt, "K": K, "K_train": 10,
            "splits": {k: {"N": v[0], "n_traj": v[1], "seed": v[2]} for k, v in splits.items()},
            "mesolve_crosscheck_max_abs_bloch_err": err}
    arrays = {}
    for name, (N, n, sd) in splits.items():
        arrays[name] = simulate(N, args.regime, n, dt, K, seed=1000 * sd + (0 if args.regime == "R1" else 7))
        print(name, arrays[name].shape, f"{time.time()-t0:.1f}s")
    np.savez_compressed(f"{args.out}/spin_{args.regime}.npz", **arrays)
    json.dump(meta, open(f"{args.out}/spin_{args.regime}.json", "w"), indent=2)
