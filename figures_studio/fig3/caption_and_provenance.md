# fig3: Fixed-Hamiltonian Extrapolation Accuracy and Parameter Counts

## Caption
Extrapolation-horizon local trace distance for fixed-Hamiltonian tasks over five independent training seeds (error bars denote 95% Student-t intervals; parameter counts shown in parentheses). Panel (a) shows the six-spin dissipative XXZ ring, where wider graph baselines outperform compact QIN (416 vs. 68,827 parameters) and match the exact steady-state baseline (dashed line, 0.0277). Panel (b) shows the seven-qubit FakeLagosV2 circuit noise model, where QIN is statistically indistinguishable from MPNN while trailing NODE-MPNN.

## Provenance
- `plot_data.csv` SHA-256: `a6bdc34fe11f6d467087ba1c0bc085cd88391b9209b547d9e5aa9116d1e94a3e` (18 rows)
- Upstream `P1/results/analysis/summary.json` SHA-256: `2d949f978c7e09752230b226fc09eb78cc0217354f70628a355f9fdb45c086fc`
- Upstream `P1/benchmark_view/p6_results.json` SHA-256: `b8c423940524b95199b1d6651d37c90288bd087b5c3c310f8138493c1b0ef88d`
- Visual QA: Regenerated in pure Okabe-Ito palette with parameter counts and steady-state reference.
