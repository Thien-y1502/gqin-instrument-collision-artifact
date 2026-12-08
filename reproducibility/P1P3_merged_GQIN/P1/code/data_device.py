"""E2 data: repeated noisy Trotter layers on a 7-qubit IBM heavy-hex device model (Qiskit Aer, FakeLagosV2 noise).

Each trajectory: random pure product input, then K layers of [RX(theta) on all qubits, RZZ(phi) on every coupled pair],
transpiled to the device basis with the device noise model; exact per-qubit reduced density matrices after every layer.
Train/validation targets are corrupted with finite-shot Pauli-tomography noise (shots per basis), test targets are exact.
"""
import argparse
import json
import time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeLagosV2
from qutils import rho_to_bloch_np, random_pure_bloch

THETA, PHI = 0.6, 0.4


def coupling_edges(backend):
    es = set()
    for a, b in backend.coupling_map.get_edges():
        es.add((min(a, b), max(a, b)))
    return sorted(es)


def bloch_to_angles(r):
    th = np.arccos(np.clip(r[2], -1, 1))
    ph = np.arctan2(r[1], r[0])
    return th, ph


def _tp(qc):
    """Transpile a save-free block to the device basis with the trivial layout (all 2q gates are on coupled pairs)."""
    return transpile(qc, basis_gates=BASIS, coupling_map=COUPLING, optimization_level=0,
                     initial_layout=list(range(qc.num_qubits)), seed_transpiler=0)


def build_circuit(n, edges, init, K):
    prep = QuantumCircuit(n)
    for q in range(n):
        th, ph = bloch_to_angles(init[q])
        prep.u(th, ph, 0.0, q)
    layer = QuantumCircuit(n)
    for q in range(n):
        layer.rx(THETA, q)
    for a, b in edges:
        layer.rzz(PHI, a, b)
    prep_t, layer_t = _tp(prep), _tp(layer)
    qc = QuantumCircuit(n)
    qc.compose(prep_t, inplace=True)
    qc.save_density_matrix(label="k0")
    for k in range(1, K + 1):
        qc.compose(layer_t, inplace=True)
        qc.save_density_matrix(label=f"k{k}")
    return qc, layer_t


def marginals(dm, n):
    rho = np.asarray(dm).reshape((2,) * (2 * n))
    out = np.zeros((n, 3))
    for q in range(n):
        ax = n - 1 - q  # little-endian: qubit q is tensor axis n-1-q
        letters = "abcdefghijklmn"
        row = [letters[i] for i in range(n)]
        col = [letters[i] for i in range(n)]
        row[ax], col[ax] = "Y", "Z"
        red = np.einsum("".join(row) + "".join(col) + "->YZ", rho)
        out[q] = rho_to_bloch_np(red)
    return out


def tomography_noise(r, shots, rng):
    p = np.clip((1 + r) / 2, 0, 1)
    return 2 * rng.binomial(shots, p) / shots - 1


COUPLING, BASIS = None, None


def make_sim(backend):
    global COUPLING, BASIS
    COUPLING = backend.coupling_map
    nm = NoiseModel.from_backend(backend)
    BASIS = [g for g in nm.basis_gates if g in ("cx", "ecr", "rz", "sx", "x", "id")]
    return AerSimulator(method="density_matrix", noise_model=nm)


def simulate(n_traj, K, seed, sim, edges, n):
    rng = np.random.default_rng(seed)
    init = random_pure_bloch(rng, (n_traj, n))
    built = [build_circuit(n, edges, init[i], K) for i in range(n_traj)]
    tc = [b[0] for b in built]
    res = sim.run(tc, shots=1).result()
    traj = np.zeros((n_traj, K + 1, n, 3))
    for i in range(n_traj):
        data = res.data(i)
        for k in range(K + 1):
            traj[i, k] = marginals(data[f"k{k}"], n)
    return traj, built[0][1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data")
    ap.add_argument("--shots", type=int, default=2000)
    a = ap.parse_args()
    backend = FakeLagosV2()
    sim = make_sim(backend)
    n = backend.num_qubits
    edges = coupling_edges(backend)
    K, K_train = 16, 5
    t0 = time.time()
    arrays, ops = {}, None
    for name, cnt, sd in [("train", 256, 11), ("val", 64, 12), ("test", 128, 13)]:
        traj, c0 = simulate(cnt, K, sd, sim, edges, n)
        if name in ("train", "val"):
            arrays[name + "_exact"] = traj
            traj = tomography_noise(traj, a.shots, np.random.default_rng(100 + sd))
        arrays[name] = traj
        ops = dict(c0.count_ops())
        print(name, traj.shape, f"{time.time()-t0:.1f}s")
    # data audit: tomography noise level and validity of noisy targets
    nz = np.linalg.norm(arrays["train"], axis=-1)
    meta = dict(backend=backend.name, n_qubits=n, edges=edges, theta=THETA, phi=PHI, K=K, K_train=K_train, dt=1.0,
                shots_per_basis=a.shots, transpiled_ops_per_circuit=ops,
                noisy_train_invalid_fraction=float((nz > 1).mean()),
                noisy_train_mean_abs_err=float(np.abs(arrays["train"] - arrays["train_exact"]).mean()))
    np.savez_compressed(f"{a.out}/device_lagos.npz", **{k: v for k, v in arrays.items() if not k.endswith("_exact")})
    np.savez_compressed(f"{a.out}/device_lagos_exact_trainval.npz", **{k: v for k, v in arrays.items() if k.endswith("_exact")})
    json.dump(meta, open(f"{a.out}/device_lagos.json", "w"), indent=2)
    print(json.dumps(meta, indent=1))
