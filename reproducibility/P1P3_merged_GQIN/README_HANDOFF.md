# HANDOFF — Merged paper (programme papers P1 + P3, merge approved by the user)
Working title: "When does physical structure help message passing for open quantum dynamics? Completely positive
instrument-collision layers with and without local gauge symmetry"

Prepared 2026-10-26 for the writing agent. Two experiment campaigns feed one paper: P1 (QIN cell on fixed-
Hamiltonian tasks) and P3 (gauge-covariant GQIN on heterogeneous spin rings). Both are complete and audited.
Read sections 1-6 before choosing claims; section 8 lists allowed/prohibited claims. House rules: AGENTS.md.
P1 material is under P1/, P3 material under P3/.

---------------------------------------------------------------------------------------------------------------
## 0. Summary
Object: a message-passing layer acting on a field of single-site density matrices in which every update is a
completely positive trace-preserving (CPTP) "instrument-collision" channel: a quantum instrument at the receiver
routes probability to its neighbours (Born routing), each branch is followed by a CPTP collision channel acting on
(receiver branch state) (x) (neighbour state). P1 studies this QIN cell and its ablations. P3 makes it exactly
equivariant under local SU(2)/SO(3) frame changes (gauge) by writing the channels in canonical local frames and
transporting neighbour states with the link rotations (GQIN).
Main findings.
* Fixed-Hamiltonian tasks (P1): structure does not buy accuracy. On a dissipative XXZ ring the unconstrained MPNN /
  Transformer are 48-56% more accurate than QIN in the extrapolation horizon; on IBM Lagos noise-model circuits QIN is
  at parity with MPNN. State-dependent instrument routing and CP messages are not shown to help (fixed routing and
  free messages are slightly better). Unconstrained baselines produced no invalid states, so validity was not
  discriminating. QIN uses 165x fewer parameters. A trivial "exact steady state" predictor matches the best learned
  model in the extrapolation window (0.0277 vs 0.0270), so transient-window metrics are required.
* Heterogeneous rings with local frames (P3): structure pays under symmetry shift and heterogeneity. GQIN is exactly
  gauge-equivariant (5.5e-15) and always valid; under random local gauges its error is unchanged while a
  non-equivariant CPTP model degrades 0.055 -> 0.18 and an MPNN 0.086 -> 0.36 (17% invalid states). Random-gauge
  augmentation recovers most of the gap, GQIN remaining 4.7-5% better (confirmed on a fresh test draw). CPTP
  collision models are 33-36% more accurate than unconstrained GNNs on these heterogeneous rings (architecture-
  confounded), GQIN tracks 72% of the flux-induced dynamics change, and transport matters (39-41%). Transient skill
  0.66 vs 0 for the steady-state predictor confirms genuine dynamics learning here.
* Both campaigns: all learned models beat mean-field Lindblad dynamics by 75-91%; the product-state closure leaves an
  error floor (0.03-0.06).

---------------------------------------------------------------------------------------------------------------
## 1. Problem, gap, positioning
Problem. Learned surrogates of the local reduced dynamics of open spin networks: which structural constraints
(complete positivity of messages, instrument routing, exact local-gauge equivariance) improve accuracy, robustness or
efficiency, and under which shifts?
Closest work (P1/ledgers, P3/ledgers literature ledgers; verify metadata before citing):
* Open quantum random walks — Attal et al., J. Stat. Phys. 147 (2012) (instrument routing ancestor; QIN-fixed = OQW
  limit). Quantum-walk neural networks with feature-dependent coins — Dernbach et al., Appl. Netw. Sci. 4 (2019).
* Gradient-descent process tomography with Kraus operators — Ahmed et al., Phys. Rev. Lett. 130, 150402 (2023)
  (LocalKraus baseline style).
* DM-RNN, arXiv 2601.04592 (2026) — density-matrix recurrent model (conceptual).
* Gauge-equivariant GNNs for lattice gauge theories — Rayat, Li, Chern, arXiv 2604.20797 (2026) (closest P3 work: no
  CPTP output, no open dynamics); L-CNN — Favoni et al., Phys. Rev. Lett. 128, 032003 (2022); equivariant QNN theory —
  Nguyen et al., PRX Quantum 5, 020328 (2024).
* SU(2)-covariant channels — Rudnicki et al., Symmetry 18, 1146 (2026); Al Nuwairan (2013) — the 3-dimensional
  covariant-channel lemma of P3 is prior-art level and must be credited.
* Canonicalisation for equivariance — Kaba et al., ICML (2023).
Novelty: P1 SURVIVES at moderate strength; P3 SURVIVES with RESCOPE (T2 demoted to a credited lemma). The merged
paper's contribution is the evaluated combination and the boundary "when structure helps", not new channel theory.

---------------------------------------------------------------------------------------------------------------
## 2. Data
P1 (P1/notes/03_experiment_contract.md; P1/code/data_spin.py, data_device.py; P1/data/):
* E1 dissipative XXZ ring: H = J sum (sx sx + sy sy + Delta sz sz) + hx sum sx (Pauli operators), J = 1, Delta = 0.5,
  hx = 0.6, amplitude damping g1 = 0.10 (sqrt(g1) sigma_minus), dephasing gphi = 0.05 (sqrt(gphi/2) sz); exact many-body
  Lindblad (QuTiP Liouvillian + expm_multiply, cross-checked 4.2e-7); dt = 0.25, K = 40 steps, K_train = 10;
  random pure product initial states; N = 6: 256 train / 64 val / 128 test trajectories; size transfer N = 8: 64.
* E2 IBM Lagos (7 qubits, heavy-hex) noise model (Qiskit Aer density matrix, FakeLagosV2), repeated layer RX(0.6) +
  RZZ(0.4) on coupled pairs, K = 16, K_train = 5; train/val targets with 2000-shot Pauli tomography noise, test exact;
  256 / 64 / 128.
P3 (P3/code/p3gqin.py; P3/ledgers/experiment_contract.json v2):
* Rings N = 6 with H = sum J_i S_i . R_i S_{i+1} + sum h_i . S_i (S = sigma/2), local amplitude damping toward
  axis -n_i (sqrt(gamma_i) |down_n><up_n|); training in one gauge family: damping axes within 20 deg of +z, fields
  within 20 deg of +x with |h| in [0.5, 1.5], links Rz(phi), phi in [-pi/2, pi/2] times a random tilt <= 0.2 rad,
  J in [0.5, 1.5], gamma in [0.05, 0.3]; 4 Haar-random pure product initial states per system; exact Lindblad
  (QuTiP mesolve), dt = 0.25, 40 steps. 160 train / 40 val / 80 test systems; gauge-randomised test copies (one Haar
  SO(3) per site; targets by exact symmetry, verified 2e-8 by direct simulation); flux sweep: 10 bases x flux
  {0, pi/4, pi/2, 3pi/4, pi} (uniform Rz twist); N = 8 transfer: 10 systems x 2 states (exploratory). data.npz sha
  3aeecf26. Fresh confirmation draw: 80 new systems (seed 20261027) in P3/results/confirm/.

---------------------------------------------------------------------------------------------------------------
## 3. Models and baselines
P1 (P1/code/models.py): QIN (2 layers per step, instrument rank 2, collision Kraus rank 4); ablations QIN-fixed
(state-independent routing = open quantum walk limit), QIN-value (value-type collision), QIN-free (unconstrained
messages), QIN-herald (heralded post-selection), LocalKraus (no interaction); baselines MPNN, MPNN-proj (projection
to the Bloch ball), GRU-MPNN (memory), NODE-MPNN (Neural ODE, RK4), Transformer (relative-hop bias), Persistence,
MeanField (exact mean-field Lindblad of the generating model, E1 only; AM1). Training: Bloch MSE on windows of 5
steps within k <= K_train, Adam, cosine schedule, grad clip 1, 1500 steps, batch 32; LR from {1e-3, 3e-3, 1e-2} on
validation (seed 100, 500-step pilot, AM1); 5 seeds (0-4); best-val checkpoint. Run on Colab (4 cost-balanced
independent shards, device chosen per pair).
P3 (P3/code/p3gqin.py): GQIN (canonical frame from (n_i, h_i); instrument + collision Kraus channels from a
hypernetwork on gauge-invariant features; exact Pauli-transfer evaluation, identical to Kraus form to 2e-16);
GQIN-noT (no link transport, neighbours in own frames); QIN-noneq (same CPTP layer in the global frame with raw
features — non-equivariant); CanonGNN (canonicalised unconstrained residual MLP — equivariant, not valid, Rayat-style
role); MPNN (global unconstrained); MeanField (product-state mean-field Lindblad, same inputs + true functional form);
post-hoc (DEV1) QIN-noneq+aug and MPNN+aug (random-gauge augmentation). Training: Bloch MSE over 40-step rollouts,
600 steps, batch 64, LR pilot {1e-3, 3e-3} x 200 steps, seeds 0-2.

---------------------------------------------------------------------------------------------------------------
## 4. Theory
P1 (P1/notes/02_theory.md): Proposition (validity: every QIN layer maps product density fields to valid density
fields; construction-level). Theorem 1 (contraction certificate): Lipschitz constant of a QIN layer in the
d_inf trace metric L <= kappa_R + kappa_S with Bloch 3x3 operator norms; Corollary 1 (rollout bound from one-step
defects). RQ4 (certificate on trained models; P1/results/analysis/certificates.json, certificate_curves.csv, cert_run.log):
the bound holds on every trajectory (0 violations) but is vacuous for interacting QIN layers (certified per-step
Lipschitz L_up 4.2-4.8 on E1, 6.0-6.5 on E2, so the rollout bound grows exponentially; median tightness ratios
1e7-1e17); informative only for the non-interacting LocalKraus layer (L = 0.70 on E1, tightness 1.4-1.6; 0.995 on
E2). Empirical one-step Lipschitz constants: QIN family max 1.00-1.17 vs unconstrained baselines 1.32-1.90 (E1) /
1.20-1.37 (E2) — CP layers are empirically close to non-expansive. Claim C8. Continuum/quadrature statement:
DERIVED, not tested.
P3 (P3/notes/01_direction_novelty_theory.md; P3/code/redteam_covariant2.py):
T1 (equivariance + validity; construction-level): with transports U_ij -> G_i U_ij G_j^dag and canonical frames
F_i -> G_i F_i, the layer satisfies Phi(G.rho; G.data) = G.Phi(rho; data) and maps density fields to density fields.
T2 (lemma, credited): SU(2)-covariant CPTP maps C^2 (x) C^2 -> C^2 form a 3-dimensional convex set (commutant real
dimension 5, trace-preservation rank 2; verified exactly). Consequence: data-free covariant collisions cannot encode a
preferred direction — motivates frames from covariant data.
T3 (flux separation): transport-free models give identical predictions for systems differing only by holonomy
(verified exactly: spread 0.0).
T4 (orbit generalisation): exactly equivariant models have gauge-invariant error.
Programme lemmas (programme/theory): non-expansiveness of CP updates (not discriminating on dissipative tasks).

---------------------------------------------------------------------------------------------------------------
## 5. Results
P1 (P1/results/analysis/tables.md, summary.json, curve_*.csv; P1/ledgers/claim_ledger.json):
E1 test, extrapolation-horizon trace distance (mean over 5 seeds +- 95% t-interval): Transformer 0.0270, MPNN 0.0273,
MPNN-proj 0.0283, NODE-MPNN 0.0284, QIN-free 0.0389, QIN-value 0.0393, QIN-fixed 0.0409, QIN 0.0421, QIN-herald
0.0433, GRU-MPNN 0.0457, LocalKraus 0.0461, MeanField 0.2662, Persistence 0.4951. Paired vs QIN (Holm p = 0.001 unless stated): MPNN 54%,
MPNN-proj 49%, Transformer 56%, NODE-MPNN 48% more accurate than QIN; QIN better than LocalKraus (8.6%), MeanField (84%), GRU (7.9%); QIN-fixed 2.9%,
QIN-value 7.2%, QIN-free 8.3% better than QIN; QIN 2.8% better than QIN-herald.
E1 N = 8 transfer: MPNN 30% better than QIN (p = 0.02); QIN better than GRU (39%), LocalKraus (32%).
E2 test: NODE 0.0548, MPNN-proj 0.0644, QIN 0.0673, QIN-fixed 0.0673, MPNN 0.0690 (parity with QIN, p = 0.10),
QIN-herald 0.0692, QIN-free 0.0692, QIN-value 0.0757, Transformer 0.0759, LocalKraus 0.0805, GRU 0.1012.
Parameters: QIN 416 (E1) / 2,880 (E2) vs MPNN 68,827 / 68,955. Invalid fractions ~0 for every model.
Benchmark view (P6, P1/benchmark_view/p6_results.json, keys T1_*): exact-steady-state predictor extrapolation error
0.0277 (E1) / 0.0717 (E2); transient skill: Transformer 0.65, MPNN 0.65, QIN 0.46, steady state 0.
P3 (P3/results/run/report.md, stats_paired.csv, posthoc_*, transient_skill.csv; P3/results/confirm/):
ID test trace distance: GQIN 0.0549, QIN-noneq 0.0552 (+0.4%, p = 0.03; fresh draw parity p = 0.11), CanonGNN 0.0825,
MPNN 0.0861, GQIN-noT 0.0923, MeanField 0.2215. Gauge-randomised test: GQIN 0.0549 (unchanged, paired diff -4e-10),
QIN-noneq 0.1824, MPNN 0.3629 (17% invalid states), CanonGNN 0.0825, GQIN-noT 0.0923. Augmentation (DEV1):
QIN-noneq+aug 0.0577 (held-out) / 0.0607 (fresh), GQIN 4.7-5.4% better (Holm p < 0.001); MPNN+aug 0.091.
Equivariance error (complex128, 80 systems x 8 gauges): GQIN 5.5e-15, GQIN-noT 4.9e-15, CanonGNN 2.7e-15, QIN-noneq
0.63, MPNN 6.48. Flux sweep: transport-free 29-30% worse at every flux; predicted flux response (TD to flux-0
prediction at flux pi): GQIN 0.044, QIN-noneq 0.044, CanonGNN 0.037, MPNN 0.037, transport-free 0.000, exact 0.062.
Pre-registered "transport-free error grows with flux" NOT observed (flat 0.078-0.080). N = 8 transfer (exploratory):
GQIN 0.0554, still 75% better than mean field. Transient skill (window t <= 5): GQIN 0.66, QIN-noneq 0.66, CanonGNN
0.46, MPNN 0.44, GQIN-noT 0.44, mean field -0.04, steady-state predictor 0 (error 0.13).

---------------------------------------------------------------------------------------------------------------
## 6. Iteration history
P1: contract frozen 2026-10-23; AM1 (before runs): mean-field baseline, 500-step LR pilot, Kraus memoisation
(bitwise identical). All 125 main runs + LR selection on Colab, no failures (P1/results/colab_*.log).
P3: AM1 (before data): one-gauge training family, mean-field baseline, N = 8, flux grid; DEV1 (after test):
augmentation baselines + flux tracking, confirmed on a fresh 80-system draw.
Merge decision approved by the user 2026-10-26 (P3/notes/03_merged_plan_P1_P3.md).

---------------------------------------------------------------------------------------------------------------
## 7. Figures suggested
1. Schematic of the instrument-collision layer and the gauge-covariant version (frames, transport) — TikZ.
2. Accuracy across tasks (E1, E1-N8, E2, rings ID) by model family (forest plot with CIs).
3. Gauge-shift degradation bar chart incl. augmentation (P3 stats_paired.csv, posthoc_aug_stats.csv, confirm).
4. Flux response: predicted vs exact change vs flux (P3 posthoc_flux_tracking.csv).
5. Ablation table (P1 QIN variants; P3 transport).
6. Transient skill vs extrapolation error (P6 T1 keys + P3 transient_skill.csv) showing the steady-state predictor.

---------------------------------------------------------------------------------------------------------------
## 8. Claims (P1/ledgers/claim_ledger.json and P3/ledgers/claim_ledger.json are authoritative)
Allowed (P1): C1-C7 (incl. the NEGATIVE results C1, C3, C4 and the LR-grid-edge limitation C7).
Allowed (P3): C1 (exact equivariance + validity), C2 (gauge robustness; augmentation recovers most; GQIN +5%),
C3 (transport; flux tracking; pre-registered flux-growth signature not observed), C4 (CPTP vs unconstrained on
heterogeneous rings, architecture-confounded), C5 (vs mean field; N = 8 exploratory), C6 (closure floor).
Prohibited: "QIN outperforms neural baselines", "instrument routing is the key mechanism", "complete positivity
improves accuracy", "augmentation cannot achieve gauge robustness", "only GQIN can resolve flux", "scales to large
systems", "quantum advantage", "new covariant-channel theory".
Suggested central claim: "Physical structure in message passing for open spin dynamics is not a free accuracy gain:
on fixed-Hamiltonian tasks unconstrained message passing is as accurate or better, but exact local-gauge equivariance
with completely positive collision channels keeps accuracy and validity under arbitrary local frames, where non-
equivariant models fail and augmentation recovers most but not all of the gap."
Limitations: product-state closure floor; small systems (N <= 8); LR grid edge (P1); single dissipative regimes;
equivariance advantage over augmentation is modest.

---------------------------------------------------------------------------------------------------------------
## 9. Reproduce and index
P1: code/run_all.py (env PAIR_SHARDS/PAIR_SHARD_ID, STEPS, STEPS_LR, DEVICE_MAP), code/run_colab_p1.sh,
code/analyze.py, code/cert_analysis.py. P3: code/p3gqin.py --stage gen|tests|pilot|train|eval|report,
code/run_local.sh (4 workers), code/posthoc_checks.py, code/confirm_fresh.py.
Index: P1/ (code, data, ledgers, notes, results/analysis, results/<dataset>/<model>/seed*.json, chosen_lr.json,
colab logs, benchmark_view/); P3/ (code, ledgers, notes 01-03, results/run, results/confirm); programme/;
AGENTS.md; PROGRAM_STATUS.md. Trained P1 weights and per-trajectory predictions (seed*.pt, seed*.npz) are included.
