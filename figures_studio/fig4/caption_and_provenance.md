# fig4: Free-Rollout Mean Local Trace Distance Across Horizons

## Caption
Free-running rollout trace distance across prediction steps on (a) the six-spin XXZ ring and (b) the seven-qubit FakeLagosV2 noise circuit. Shaded left regions denote the teacher-forced fitting horizon (k <= 10 for XXZ, k <= 5 for FakeLagosV2); bands on QIN and MPNN show five-seed 95% Student-t intervals. On XXZ, unconstrained graph models track transient dynamics more closely before all models approach steady state, whereas on FakeLagosV2, QIN error turns downward at late steps while MPNN and Transformer drift upward.

## Provenance
- `plot_data.csv` SHA-256: `2b6693882d804ef5a1ed2f1e9a1a838500cd41bdb6f2276eedf370a0d37e5f82` (290 rows)
- Upstream `P1/results/analysis/curve_spin_R1_test.csv` SHA-256: `6d7d02b24e86839edc89d676b2ded3118d126f0d8bfa32bce61815eb92657775`
- Upstream `P1/results/analysis/curve_device_lagos_test.csv` SHA-256: `b6a856ed5e1a1fcf2f026f21229781f17b4cfba31bf66810a5c7e32ac08e9fda`
- Visual QA: Unclipped y-limits for LocalKraus, Okabe-Ito palette, and top shared legend.
