# Gauge-Equivariant Quantum Instrument--Collision Networks for Open Spin Dynamics

**Public Reproducibility Code, Tensor-Network Scaling Benchmarks, OpenQASM 3.0 Bundle, and Publication Figures**

Reproducibility code, verified experimental data, folded-ring MPDO tensor-network scaling benchmarks ($N = 6$--$20$), staged OpenQASM 3.0 ring-holonomy circuits (`hardware_executed = false`), and publication vector figures for *Instrument--Collision Message Passing for Open Spin Dynamics: Complete Positivity, Local Gauge Equivariance, and Empirical Boundaries*.

## Repository Structure

- `q1_upgrade/` — **Q1 Upgrade Suite ($N = 6$--$20$ MPDO Challenger & OpenQASM 3.0 Bundle):**
  - `q1_upgrade/code/mpdo_solver.py` — Exact-verified real Pauli-basis folded-ring brickwork TEBD Matrix Product Density Operator (MPDO) solver (verified to $2.54\times 10^{-11}$ at $N=4$ and $2.92\times 10^{-11}$ at $N=6$ against exact full density-matrix Lindblad evolution).
  - `q1_upgrade/code/run_mpdo_vs_gqin_scaling.py` — Large-scale $N \in \{6, 8, 10, 12, 14, 16, 18, 20\}$ benchmark comparing GQIN against MPDO ($\chi \in \{8, 16, 32\}$), unconstrained GNNs (`MPNN`, `CanonGNN`), CPTP-only non-equivariant GNN (`QIN-noneq`), transport-free `GQIN-noT`, and RK4 `MeanField`, plus a three-regime weak-dissipation high-entanglement stress test.
  - `q1_upgrade/code/run_openqasm3_holonomy.py` — Staged 20-circuit OpenQASM 3.0 multi-qubit ring-holonomy generator, zero-SWAP transpiler (`iqm:garnet`, `rigetti:cepheus-1-108q`), round-trip validator, and Qiskit Aer density-matrix noise sweep ($p_{2Q} \in \{0.002, 0.005, 0.010\}$; explicitly `hardware_executed = false`).
  - `q1_upgrade/results/` — Verified CSV/JSON outputs, `openqasm3_bundle/*.qasm` (20 validated circuits), `frozen_baseline_csvs/`, and CPU checkpoints.
  - `q1_upgrade/figures/` — `generate_all_figures.py` and full-width 100% vector PDFs (`fig1.pdf`--`fig8.pdf`).
  - `q1_upgrade/SHA256SUMS.txt` — Cryptographic SHA-256 manifest for `q1_upgrade/`.
- `experiments/` — Original $N = 6$--$12$ CPU ring-scaling ablation and verification records.
- `reproducibility/` — Archived baseline fixed-Hamiltonian ($N=6$ XXZ, $N=7$ `FakeLagosV2`) and heterogeneous $N=6$ benchmark scripts and data.
- `figures_studio/` — Earlier standalone figure studio archive.
- `requirements.txt`, `SHA256SUMS.txt`, `CITATION.cff`, `.zenodo.json` — Dependencies, integrity manifests, and archival metadata.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

To run a lightweight CPU-only `scikit-learn` companion pipeline — simulating exact open spin-ring Lindblad dynamics in pure NumPy, training and comparing `Gauge-CPTP-Ridge` and `Gauge-CPTP-MLP` (with Stiefel-QR CPTP Kraus projection, zero negative eigenvalues, and machine-precision $SO(3)$ gauge equivariance) against an unconstrained `MLPRegressor`, and auditing all archived $N=6\dots 20$ MPDO/GQIN benchmark CSVs without installing PyTorch or QuTiP:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

Verified summary JSON and diagnostic figures are written to `outputs_cpu/`. All original PyTorch GQIN/MPDO training code (`q1_upgrade/code/`, `reproducibility/`) and archived results remain intact for full provenance.

## Reproducing the Q1 Upgrade

```bash
# 1. Exact MPDO cross-check against full density-matrix Lindblad evolution (< 1e-10 at N=4, 6)
python q1_upgrade/code/mpdo_solver.py

# 2. Full N=6..20 MPDO vs GQIN scaling & weak-dissipation high-entanglement stress test
python q1_upgrade/code/run_mpdo_vs_gqin_scaling.py

# 3. Staged OpenQASM 3.0 bundle & Qiskit Aer noisy holonomy survival (hardware_executed = false)
python q1_upgrade/code/run_openqasm3_holonomy.py

# 4. Regenerate all 8 full-width publication vector PDFs
python q1_upgrade/figures/generate_all_figures.py
```

## License & Scope

Released under the [MIT License](LICENSE). All OpenQASM 3.0 circuits and Aer density-matrix noise sweeps are staged simulations (`hardware_executed = false`) with no physical quantum hardware execution.
