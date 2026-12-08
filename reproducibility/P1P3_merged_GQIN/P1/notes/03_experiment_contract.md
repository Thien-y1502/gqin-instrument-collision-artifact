# Paper 1 — Experiment contract (FROZEN 2026-10-23, before any test-set evaluation)

## Central research question
When learning the dynamics of local quantum states with interactions, does constraining message passing to Born-routed quantum instruments followed by CPTP collision channels (QIN) improve long-horizon stability and physical validity relative to same-information unconstrained and validity-projected neural baselines, and is the computable contraction certificate informative about rollout error?

## Research questions → evidence
| RQ | Falsifiable statement | Evidence | Figure/Table |
|---|---|---|---|
| RQ1 accuracy/stability | QIN long-horizon error (k>K_train) is not worse than the best baseline; error growth bounded | E1, E2 primary metric | Table 1, rollout-error curves |
| RQ2 validity | QIN outputs are always valid states; unconstrained baselines produce invalid states | invalid fraction, max Bloch norm excess | Table 1 |
| RQ3 mechanism | (a) instrument routing vs fixed routing (QIN vs QIN-fixed); (b) CPTP vs unconstrained messages (QIN vs QIN-free); (c) receiver memory in collision (QIN vs QIN-value); (d) interaction at all (QIN vs LocalKraus); (e) content attention (QIN-herald) | ablation table | Table 2 |
| RQ4 certificate | Corollary-1 bound B_T upper-bounds the realised error e_T; report tightness and L_up vs empirical Lipschitz for all models | certify.py on trained models | certificate figure |
| RQ5 transfer | Translation-invariant QIN transfers to N=8 ring without retraining | E1 test_N8 | Table 3 |
| RQ6 noisy data | Training on finite-shot tomography targets (2.8% invalid targets) | E2 | Table 1 (E2 rows) |

## Data (all synthetic ground truth from open-source quantum SDKs)
* E1 `spin_R1`: dissipative XXZ ring (J=1, Δ=0.5, h_x=0.6, γ1=0.10, γφ=0.05), exact many-body Lindblad (QuTiP 5.3 Liouvillian + expm_multiply, cross-checked with mesolve, max |Δr| = 4.2e-7). dt=0.25, K=40, K_train=10. Random pure product initial states. N=6: train 256, val 64, test 128 trajectories; size transfer test N=8: 64.
* E2 `device_lagos`: 7-qubit IBM Lagos heavy-hex noise model (Qiskit Aer density-matrix, NoiseModel.from_backend(FakeLagosV2)), repeated layer RX(0.6)+RZZ(0.4) on all coupled pairs, transpiled to {rz, sx, x, cx}; K=16, K_train=5; train/val targets with 2000-shot Pauli tomography noise, test exact. train 256, val 64, test 128.
* Independent unit: trajectory (independent random initial state). Splits use disjoint RNG seeds; no trajectory shared across splits.
* Information budget: every model receives exactly the field of single-site Bloch vectors at time t and the interaction graph; same training windows (length 5, only k ≤ K_train), same loss (Bloch MSE = Hilbert-Schmidt), same optimizer (Adam, cosine decay, grad clip 1.0), same number of steps (1500, batch 32).

## Models
QIN (full), ablations QIN-fixed, QIN-value, QIN-free, QIN-herald, LocalKraus; baselines Persistence, MPNN, MPNN-proj (projection to Bloch ball), GRU-MPNN (recurrent memory), NODE-MPNN (Neural ODE, RK4), Transformer (relative hop bias). QIN: 2 layers per step, instrument rank 2, collision Kraus rank 4. Baselines: hidden 64, 2 message-passing layers. Baselines have 100–300× more parameters (conservative for QIN).

## Tuning (equal opportunity)
Learning rate per (model, dataset) chosen from {1e-3, 3e-3, 1e-2} by validation rollout error (k ≤ K_train) at selection seed 100. Reported runs use seeds 0–4 with the chosen rate. Checkpoint = best validation. Test data never used for selection.

## Metrics (primary first)
1. Primary: mean single-site trace distance D = ½|r̂ − r| over sites and steps K_train < k ≤ K (extrapolation horizon).
2. In-horizon mean trace distance (1 ≤ k ≤ K_train); final-step error; error-vs-k curve.
3. Validity: fraction of predicted single-site states with |r| > 1 + 1e-6; mean excess.
4. Observable: MAE of ⟨σ_z⟩ averaged over sites.
5. Certificate (QIN family): L_up, κ bounds; Corollary-1 bound B_T vs e_T; empirical Lipschitz for all models.
6. Cost: parameters, training time, rollout time (CPU, single thread).

## Statistics
* Per model: mean ± 95% t-interval over 5 training seeds of the test-set metric.
* QIN vs each comparator: paired bootstrap (10,000 resamples) over test trajectories of the per-trajectory primary metric averaged over seeds; effect = relative difference; Holm correction over comparators within a dataset.
* Report failed/NaN runs; no run is dropped.

## Success / failure rules
* RQ1 supported only if QIN's primary metric CI does not exceed the best baseline's and Holm-adjusted paired tests do not show the baseline better. Parity is reported as parity. If a baseline wins, the paper states the boundary condition.
* RQ3 component claims require the ablation to be worse with Holm-adjusted significance; otherwise the component is reported as not shown to matter.
* RQ4 bound must hold on 100% of trajectories (it is a theorem); tightness reported as is.
