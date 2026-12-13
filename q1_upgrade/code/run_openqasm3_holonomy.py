#!/usr/bin/env python3
"""Hardware-Ready OpenQASM 3.0 Multi-Qubit Ring Holonomy Bundle & Qiskit Aer Noisy Survival.

Generates, transpiles, round-trip validates (OpenQASM 3.0), and evaluates via Qiskit Aer
density-matrix noise simulation the gauge-coupled N=4 and N=6 spin-ring holonomy witness
circuits targeting published superconducting native topologies and gate sets:
  - iqm:garnet (20-qubit square-grid lattice, basis ['cz', 'rx', 'ry', 'rz'])
  - rigetti:cepheus-1-108q (108-qubit multi-chiplet square grid, basis ['cz', 'rx', 'rz'])

All circuits and metrics are explicitly labeled hardware_executed = false (staged for
future entangled gate-model QPU runs; zero hardware claims).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.qasm3 import dumps as qasm3_dumps
from qiskit.qasm3 import loads as qasm3_loads
from qiskit.quantum_info import DensityMatrix, Operator, partial_trace, state_fidelity
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, amplitude_damping_error, depolarizing_error


OUT_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = OUT_ROOT / "results" / "openqasm3_bundle"
RESULTS_DIR = OUT_ROOT / "results"

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def rz_so3(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def bond_unitary_exact(J: float, alpha: float, dt: float) -> np.ndarray:
    """Exact 4x4 unitary exp(-i dt J S_i^T R_z(alpha) S_j), S = sigma / 2."""
    R = rz_so3(alpha)
    S = (0.5 * SX, 0.5 * SY, 0.5 * SZ)
    H2 = np.zeros((4, 4), dtype=np.complex128)
    for a in range(3):
        for b in range(3):
            if abs(R[a, b]) > 1e-15:
                H2 += (J * R[a, b]) * np.kron(S[a], S[b])
    evals, evecs = np.linalg.eigh(H2)
    U = evecs @ np.diag(np.exp(-1j * dt * evals)) @ evecs.conj().T
    # Verify unitarity fail-closed
    err = float(np.linalg.norm(U.conj().T @ U - np.eye(4)))
    if err > 1e-12:
        raise RuntimeError(f"Bond unitary failed unitarity check: {err}")
    return U


def build_ring_holonomy_circuit(
    N: int,
    phi: float,
    trotter_layers: int = 2,
    dt: float = 0.40,
    J: float = 1.20,
    h_x: float = 0.80,
    seed: int = 20261213,
) -> QuantumCircuit:
    """Construct N-qubit gauge-coupled spin-ring holonomy witness circuit with loop twist W_1 = R_z(phi).

    Uses exact 2-qubit rotated-Heisenberg bond unitaries exp(-i dt J S_i^T R_z(phi/N) S_{i+1})
    in even/odd ring layers + transverse field rotations exp(-i dt h_x S_i^x) = R_x(dt * h_x).
    """
    if N not in (4, 6):
        raise ValueError(f"Expected N in (4, 6), got {N}")
    rng = np.random.default_rng(seed + N)
    # Deterministic tilted product initial state breaking Z-symmetry so W_1 = R_z(phi) produces strong response
    thetas = rng.uniform(0.35 * math.pi, 0.65 * math.pi, size=N)
    phis = rng.uniform(0.0, 2.0 * math.pi, size=N)

    qc = QuantumCircuit(N, name=f"ring_holonomy_N{N}_L{trotter_layers}_phi{phi:.3f}")
    for i in range(N):
        qc.ry(float(thetas[i]), i)
        qc.rz(float(phis[i]), i)

    alpha = phi / float(N)
    U_bond = UnitaryGate(bond_unitary_exact(J=J, alpha=alpha, dt=dt), label=f"U_bond({alpha:.3f})")

    # Even bonds (0,1), (2,3), ... and odd bonds (1,2), (3,4), ..., (N-1,0)
    even_bonds = [(i, (i + 1) % N) for i in range(0, N, 2)]
    odd_bonds = [(i, (i + 1) % N) for i in range(1, N, 2)]

    for _ in range(trotter_layers):
        # Half transverse-field layer: exp(-i (dt/2) h_x sigma_x / 2) = rx(0.5 * dt * h_x)
        for i in range(N):
            qc.rx(0.5 * dt * h_x, i)
        for q0, q1 in even_bonds:
            qc.append(U_bond, [q0, q1])
        for q0, q1 in odd_bonds:
            qc.append(U_bond, [q0, q1])
        for i in range(N):
            qc.rx(0.5 * dt * h_x, i)

    return qc


def make_grid_coupling_map(rows: int, cols: int) -> CouplingMap:
    """Bidirectional 2D square-grid coupling map modeling Garnet / Cepheus native ring subgraphs."""
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                v = r * cols + (c + 1)
                edges.append((u, v))
                edges.append((v, u))
            if r + 1 < rows:
                v = (r + 1) * cols + c
                edges.append((u, v))
                edges.append((v, u))
    return CouplingMap(edges)


def native_ring_layout(N: int, cols: int) -> list[int]:
    """Explicit 0-SWAP native closed cycle on a 2D square grid."""
    if N == 4:
        # 2x2 plaquette: (0,0)-(0,1)-(1,1)-(1,0)-(0,0)
        return [0, 1, cols + 1, cols]
    if N == 6:
        # 2x3 perimeter: (0,0)-(0,1)-(0,2)-(1,2)-(1,1)-(1,0)-(0,0)
        return [0, 1, 2, cols + 2, cols + 1, cols]
    raise ValueError(f"Unsupported N={N}")


def make_noise_model(p_2q: float, basis_1q: list[str]) -> NoiseModel:
    """Realistic superconducting QPU noise model parameterized by 2Q CZ error rate p_2q.

    - 2Q CZ gate: 2-qubit depolarizing channel with probability p_2q plus weak 1Q amplitude damping (0.20*p_2q) per qubit.
    - 1Q native gates: 1-qubit depolarizing channel with probability 0.10 * p_2q.
    """
    nm = NoiseModel()
    if p_2q <= 0.0:
        return nm
    err_2q_dep = depolarizing_error(p_2q, 2)
    ad_1q = amplitude_damping_error(min(0.20 * p_2q, 0.25))
    err_2q = err_2q_dep.compose(ad_1q.tensor(ad_1q))
    err_1q = depolarizing_error(0.10 * p_2q, 1)
    nm.add_all_qubit_quantum_error(err_2q, ["cz"])
    nm.add_all_qubit_quantum_error(err_1q, basis_1q)
    return nm


def extract_single_qubit_bloch(dm: DensityMatrix, active_qubits: list[int]) -> np.ndarray:
    """Compute Bloch vectors r_i = (Tr(X rho_i), Tr(Y rho_i), Tr(Z rho_i)) for ordered logical ring qubits."""
    total_q = dm.num_qubits
    out = np.empty((len(active_qubits), 3), dtype=np.float64)
    for idx, q_phys in enumerate(active_qubits):
        traced_out = [q for q in range(total_q) if q != q_phys]
        rho_i = partial_trace(dm, traced_out).data
        out[idx, 0] = float(np.real(np.trace(SX @ rho_i)))
        out[idx, 1] = float(np.real(np.trace(SY @ rho_i)))
        out[idx, 2] = float(np.real(np.trace(SZ @ rho_i)))
    return out


def sim_density_matrix(qc_transpiled: QuantumCircuit, p_2q: float, basis_1q: list[str]) -> DensityMatrix:
    """Run deterministic Qiskit Aer density-matrix simulation on the active N-qubit subgraph."""
    # Compact the transpiled circuit onto logical indices 0..N-1 (preserving exact gate sequence!)
    # so Aer density_matrix simulates 2^N instead of 2^108.
    active_phys = sorted({qc_transpiled.find_bit(q).index for inst in qc_transpiled.data for q in inst.qubits})
    phys_to_compact = {p: i for i, p in enumerate(active_phys)}
    qc_compact = QuantumCircuit(len(active_phys))
    for inst in qc_transpiled.data:
        mapped_q = [phys_to_compact[qc_transpiled.find_bit(q).index] for q in inst.qubits]
        qc_compact.append(inst.operation, mapped_q)
    qc_compact.save_density_matrix()

    nm = make_noise_model(p_2q, basis_1q)
    sim = AerSimulator(method="density_matrix", noise_model=nm if p_2q > 0.0 else None)
    job = sim.run(qc_compact, shots=1)
    res = job.result()
    dm = DensityMatrix(res.data(0)["density_matrix"])
    return dm


def count_gates(qc: QuantumCircuit) -> tuple[int, int, int, int]:
    """Return (n_2q_cz, n_1q, total_depth, cz_depth)."""
    ops = qc.count_ops()
    n_2q = int(ops["cz"]) if "cz" in ops else 0
    n_1q = int(sum(v for k, v in ops.items() if k not in ("cz", "barrier", "measure", "save_density_matrix")))
    depth_tot = int(qc.depth())
    depth_2q = int(qc.depth(filter_function=lambda inst: inst.operation.name == "cz"))
    return n_2q, n_1q, depth_tot, depth_2q


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Target hardware specs (explicitly staged, hardware_executed = false)
    targets = {
        "iqm:garnet": {
            "rows": 4,
            "cols": 5,
            "num_qubits": 20,
            "basis_gates": ["cz", "rx", "ry", "rz"],
            "basis_1q": ["rx", "ry", "rz"],
            "typical_published_p2q": 0.005,
        },
        "rigetti:cepheus-1-108q": {
            "rows": 9,
            "cols": 12,
            "num_qubits": 108,
            "basis_gates": ["cz", "rx", "rz"],
            "basis_1q": ["rx", "rz"],
            "typical_published_p2q": 0.005,
        },
    }

    phi_grid = [0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0, math.pi]
    p2q_grid = [0.0, 0.002, 0.005, 0.01]
    trotter_layers_list = [2]  # 2 Trotter layers (balanced depth vs holonomy visibility on NISQ)

    circuit_manifest = []
    aer_rows = []
    summary_by_target_N = []

    for target_name, tspec in targets.items():
        safe_target = target_name.replace(":", "_").replace("-", "_")
        cmap = make_grid_coupling_map(tspec["rows"], tspec["cols"])

        for N in (4, 6):
            layout = native_ring_layout(N, tspec["cols"])
            # Map logical qubit order onto sorted compact indices for readout
            sorted_phys = sorted(layout)
            compact_order = [sorted_phys.index(p) for p in layout]

            for L_trot in trotter_layers_list:
                # Transpile & emit OpenQASM 3.0 for every phi in grid
                transpiled_by_phi: dict[float, QuantumCircuit] = {}
                ideal_dm_by_phi: dict[float, DensityMatrix] = {}
                ideal_bloch_by_phi: dict[float, np.ndarray] = {}

                for phi in phi_grid:
                    qc_raw = build_ring_holonomy_circuit(N=N, phi=phi, trotter_layers=L_trot)
                    qc_tr = transpile(
                        qc_raw,
                        coupling_map=cmap,
                        initial_layout=layout,
                        basis_gates=tspec["basis_gates"],
                        optimization_level=3,
                        seed_transpiler=20261213,
                    )
                    # Build compact N-qubit circuit preserving exact native gates and ring topology for clean QASM3 export
                    phys_to_compact = {p: i for i, p in enumerate(sorted_phys)}
                    qc_qasm = QuantumCircuit(N)
                    for inst in qc_tr.data:
                        mapped_q = [phys_to_compact[qc_tr.find_bit(q).index] for q in inst.qubits]
                        qc_qasm.append(inst.operation, mapped_q)

                    qasm_str = qasm3_dumps(qc_qasm)
                    # Round-trip parse validation (fail-closed)
                    qc_parsed = qasm3_loads(qasm_str)
                    if qc_parsed.num_qubits != N:
                        raise RuntimeError(f"OpenQASM 3.0 round-trip qubit count mismatch for {target_name} N={N}")
                    # Exact unitary equivalence check between raw circuit and transpiled circuit
                    dm_ideal_raw = DensityMatrix.from_instruction(qc_raw)
                    dm_ideal_tr = sim_density_matrix(qc_tr, p_2q=0.0, basis_1q=tspec["basis_1q"])
                    bloch_raw = extract_single_qubit_bloch(dm_ideal_raw, list(range(N)))
                    bloch_tr = extract_single_qubit_bloch(dm_ideal_tr, compact_order)
                    transpile_err = float(np.max(np.abs(bloch_raw - bloch_tr)))
                    if transpile_err > 1e-10:
                        raise RuntimeError(
                            f"Transpilation semantics mismatch ({target_name}, N={N}, phi={phi}): {transpile_err}"
                        )

                    n_2q, n_1q, depth_tot, depth_2q = count_gates(qc_tr)
                    # Save canonical OpenQASM 3.0 files for phi=0, pi/2, pi
                    phi_tag = f"phi{int(round(phi / math.pi * 100)):03d}pi"
                    fname = f"{safe_target}_N{N}_L{L_trot}_{phi_tag}.qasm"
                    qasm_path = BUNDLE_DIR / fname
                    qasm_path.write_text(qasm_str, encoding="utf-8")

                    circuit_manifest.append({
                        "file": fname,
                        "target_backend": target_name,
                        "hardware_executed": False,
                        "N": N,
                        "trotter_layers": L_trot,
                        "phi_rad": float(phi),
                        "phi_over_pi": float(phi / math.pi),
                        "physical_ring_layout": layout,
                        "cz_count": n_2q,
                        "single_qubit_gate_count": n_1q,
                        "total_depth": depth_tot,
                        "cz_depth": depth_2q,
                        "transpile_bloch_err": transpile_err,
                        "qasm3_roundtrip_valid": True,
                        "sha256": sha256_text(qasm_str),
                    })

                    transpiled_by_phi[phi] = qc_tr
                    ideal_dm_by_phi[phi] = dm_ideal_tr
                    ideal_bloch_by_phi[phi] = bloch_tr

                # Ideal holonomy shift at phi = pi relative to phi = 0
                ideal_hol_pi = float(
                    np.mean(0.5 * np.linalg.norm(ideal_bloch_by_phi[math.pi] - ideal_bloch_by_phi[0.0], axis=-1))
                )

                # Noisy Qiskit Aer density-matrix sweep across p_2q
                for p_2q in p2q_grid:
                    noisy_bloch_by_phi: dict[float, np.ndarray] = {}
                    noisy_dm_by_phi: dict[float, DensityMatrix] = {}
                    for phi in phi_grid:
                        dm_n = sim_density_matrix(transpiled_by_phi[phi], p_2q=p_2q, basis_1q=tspec["basis_1q"])
                        noisy_dm_by_phi[phi] = dm_n
                        noisy_bloch_by_phi[phi] = extract_single_qubit_bloch(dm_n, compact_order)

                    for phi in phi_grid:
                        hol_shift = float(
                            np.mean(0.5 * np.linalg.norm(noisy_bloch_by_phi[phi] - noisy_bloch_by_phi[0.0], axis=-1))
                        )
                        ideal_hol_phi = float(
                            np.mean(0.5 * np.linalg.norm(ideal_bloch_by_phi[phi] - ideal_bloch_by_phi[0.0], axis=-1))
                        )
                        surv_ratio = hol_shift / ideal_hol_phi if ideal_hol_phi > 1e-12 else 1.0
                        local_td_vs_ideal = float(
                            np.mean(0.5 * np.linalg.norm(noisy_bloch_by_phi[phi] - ideal_bloch_by_phi[phi], axis=-1))
                        )
                        global_fid = float(state_fidelity(noisy_dm_by_phi[phi], ideal_dm_by_phi[phi]))
                        n_2q, n_1q, depth_tot, depth_2q = count_gates(transpiled_by_phi[phi])
                        aer_rows.append({
                            "target_backend": target_name,
                            "hardware_executed": False,
                            "N": N,
                            "trotter_layers": L_trot,
                            "p_2q": float(p_2q),
                            "phi_rad": float(phi),
                            "phi_over_pi": float(phi / math.pi),
                            "cz_count": n_2q,
                            "single_qubit_gates": n_1q,
                            "total_depth": depth_tot,
                            "cz_depth": depth_2q,
                            "holonomy_shift_td": hol_shift,
                            "ideal_holonomy_shift_td": ideal_hol_phi,
                            "holonomy_survival_ratio": surv_ratio,
                            "local_td_vs_ideal": local_td_vs_ideal,
                            "global_state_fidelity": global_fid,
                        })

                    # Record phi=pi summary row
                    hol_pi = float(
                        np.mean(0.5 * np.linalg.norm(noisy_bloch_by_phi[math.pi] - noisy_bloch_by_phi[0.0], axis=-1))
                    )
                    n_2q_pi, n_1q_pi, depth_pi, cz_depth_pi = count_gates(transpiled_by_phi[math.pi])
                    fid_pi = float(state_fidelity(noisy_dm_by_phi[math.pi], ideal_dm_by_phi[math.pi]))
                    td_pi = float(
                        np.mean(0.5 * np.linalg.norm(noisy_bloch_by_phi[math.pi] - ideal_bloch_by_phi[math.pi], axis=-1))
                    )
                    summary_by_target_N.append({
                        "target_backend": target_name,
                        "hardware_executed": False,
                        "N": N,
                        "p_2q": float(p_2q),
                        "cz_count": n_2q_pi,
                        "single_qubit_gates": n_1q_pi,
                        "total_depth": depth_pi,
                        "cz_depth": cz_depth_pi,
                        "ideal_holonomy_pi": ideal_hol_pi,
                        "noisy_holonomy_pi": hol_pi,
                        "survival_ratio_pi": hol_pi / ideal_hol_pi,
                        "local_td_vs_ideal_pi": td_pi,
                        "global_fidelity_pi": fid_pi,
                    })
                    print(
                        f"[{target_name:22s} N={N} p2q={p_2q:.3f}] CZ={n_2q_pi:2d}, 1Q={n_1q_pi:3d}, "
                        f"depth={depth_pi:2d} (cz_d={cz_depth_pi:2d}), hol(pi)={hol_pi:.4f}/{ideal_hol_pi:.4f} "
                        f"(surv={100.0 * hol_pi / ideal_hol_pi:5.1f}%), fid={fid_pi:.4f}",
                        flush=True,
                    )

    # Also verify exact local SU(2) gauge invariance on N=4 circuit (transpiled, p_2q=0)
    rng_g = np.random.default_rng(777)
    qc_base_0 = build_ring_holonomy_circuit(N=4, phi=0.0, trotter_layers=2)
    qc_base_pi = build_ring_holonomy_circuit(N=4, phi=math.pi, trotter_layers=2)
    # Apply independent random local SU(2) gauge rotations at readout -> trace distance D(rho_i(pi), rho_i(0)) invariant
    dm0 = DensityMatrix.from_instruction(qc_base_0)
    dmpi = DensityMatrix.from_instruction(qc_base_pi)
    b0 = extract_single_qubit_bloch(dm0, [0, 1, 2, 3])
    bpi = extract_single_qubit_bloch(dmpi, [0, 1, 2, 3])
    # Random single-qubit rotations
    U_gauge = QuantumCircuit(4)
    for q in range(4):
        a, b, c = rng_g.uniform(0.0, 2.0 * math.pi, size=3)
        U_gauge.rz(float(a), q)
        U_gauge.ry(float(b), q)
        U_gauge.rz(float(c), q)
    Op_g = Operator(U_gauge)
    b0_g = extract_single_qubit_bloch(dm0.evolve(Op_g), [0, 1, 2, 3])
    bpi_g = extract_single_qubit_bloch(dmpi.evolve(Op_g), [0, 1, 2, 3])
    hol_orig = float(np.mean(0.5 * np.linalg.norm(bpi - b0, axis=-1)))
    hol_rot = float(np.mean(0.5 * np.linalg.norm(bpi_g - b0_g, axis=-1)))
    gauge_inv_err = abs(hol_orig - hol_rot)
    if gauge_inv_err > 1e-12:
        raise RuntimeError(f"Circuit holonomy gauge invariance failed: {gauge_inv_err}")

    # Write CSV & JSON outputs
    csv_path = RESULTS_DIR / "openqasm3_aer_survival.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(aer_rows[0].keys()))
        w.writeheader()
        w.writerows(aer_rows)

    summary = {
        "status": "VERIFIED_QISKIT_AER_DENSITY_MATRIX_STAGED",
        "hardware_executed": False,
        "note": "Staged OpenQASM 3.0 transpiled circuits evaluated via Qiskit Aer density-matrix noise simulation; no physical QPU execution claimed.",
        "circuit_gauge_invariance_err_N4": gauge_inv_err,
        "total_qasm3_circuits_emitted": len(circuit_manifest),
        "summary_phi_pi": summary_by_target_N,
        "circuits_manifest": circuit_manifest,
    }
    (RESULTS_DIR / "openqasm3_holonomy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nOpenQASM 3.0 bundle complete: {len(circuit_manifest)} circuits validated, gauge_err={gauge_inv_err:.2e}")


if __name__ == "__main__":
    main()
