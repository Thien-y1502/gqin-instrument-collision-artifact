# Paper 3 — Gauge-covariant Quantum Instrument Neurons for open spin dynamics with local frames
State (round 2, 2026-10-25): novelty SURVIVES_DOCUMENTED_SEARCH_BOUNDARY with RESCOPE. T2 is DEMOTED to a lemma: SU(2)-covariant channels are characterised in prior work (Rudnicki, Klimov, Munoz, Leuchs, Sanchez-Soto, Symmetry 18, 1146, 2026; Al Nuwairan 2013 for irreducible spaces; arXiv 2105.00709); our 3-dimensional result for the reducible 2-qubit -> 1-qubit case is derived with the standard commutant method and must be credited; canonicalisation is a known equivariance technique (Kaba et al. ICML 2023; frame averaging). Remaining contribution: gauge-covariant CPTP message passing on density fields + design consequence of the lemma + flux/orbit evidence on open spin dynamics. Assessed strength: moderate (MLST / PRR / QMI level), not top-tier. Ledgers: paper3_gqin/ledgers (validated).

## 1. Problem
Spin systems with spin-orbit-type exchange (Dzyaloshinskii-Moriya, rotated exchange J S_i . R_ij S_j), site-dependent fields h_i and local dissipation axes n_i are physically identical up to local spin-frame rotations (gauge transformations O_i in SO(3), lifted to G_i in SU(2)): R_ij -> O_i R_ij O_j^T, h_i -> O_i h_i, n_i -> O_i n_i, rho_i -> G_i rho_i G_i^dag. Only gauge-invariant data (loop holonomies / fluxes, relative orientations) are physical; e.g. a uniform DM chain is gauge-equivalent to a twisted XXZ chain. A learned surrogate of the open dynamics of local reduced states should (i) output valid density matrices, (ii) be exactly gauge-equivariant, (iii) still resolve gauge-invariant information such as the flux through a ring.

## 2. Closest work (dissected) and gap
| Work | Features | Covariance | Quantum states / CPTP | Open dynamics | Theorems | Baselines |
|---|---|---|---|---|---|---|
| Rayat, Li, Chern, arXiv 2604.20797 (2026) (full text read) | SU(N) link matrices, untraced Wilson loops | yes (architectural argument) | no (density matrix only as an output, no positivity/trace) | no (classical MC, semiclassical adiabatic dynamics) | none | none (no ML baselines) |
| Follow-up arXiv 2610.18742 (2026) | gauge-covariant transport, loop geometry | yes | no | no | — | — |
| L-CNN, Favoni et al., PRL 128, 032003 (2022) | lattice links, Wilson loops | yes | no | no | expressivity argument | CNN |
| Global SU(2)/E(3)-equivariant spin/magnetism networks (Miyazaki 2023; arXiv 2604.08143; 2610.29111; 2504.19586) | spins, Hamiltonian blocks | global, not local gauge | no | partly (classical spin dynamics) | — | — |
| Group-covariant channel theory (e.g. SU(2)-covariant / irreducibly covariant channels; Holevo; Nuwairan) — to verify and cite | channels | yes | yes | — | characterisations of covariant channels | — |
| Paper 1 of this programme | QIN layer | none | yes | yes | contraction | — |
Gap (typed): representation + guarantee gap: no learned message-passing primitive that is simultaneously exactly gauge-equivariant under local SU(2) frames and CPTP-valid on density-matrix fields, with a characterisation of what covariant messages can express, applied to open quantum dynamics.

## 3. Technical object
Gauge-covariant instrument-routed collision layer:
  rho_i' = Sum_j a_ij Psi^{(i)}( rho_hat_{i|j} (x) U_ij rho_j U_ij^dag ),
* U_ij in SU(2): transport (lift of R_ij), U_ij -> G_i U_ij G_j^dag;
* covariant data at node i: local vectors v_i (fields h_i, dissipation axis n_i, transported neighbour vectors), transforming v_i -> O_i v_i;
* Psi^{(i)} built in a canonical frame: F_i = frame(v_i) in SU(2) with F_i -> G_i F_i; Psi^{(i)}(X) = F_i Psi_0((F_i^dag (x) F_i^dag) X (F_i (x) F_i)) F_i^dag with an arbitrary learned CPTP Psi_0 (canonicalisation); the Born instrument is defined in the same frame;
* degenerate frames (v_i = 0) fall back to the covariant 3-parameter family of T2.

## 4. Theorems / propositions
T1 (equivariance and validity; LOCKED, construction-level). If U_ij, F_i transform as above, the layer satisfies Phi(G.rho; G.data) = G.Phi(rho; data) for all local G = (G_i), and maps density fields to density fields. Proof: substitution; frame and transport factors cancel; CPTP preserved under unitary conjugation and convex mixing.

T2 (structure of data-free covariant collision channels; LOCKED by exact numerical red-team, code/redteam_covariant2.py). The SU(2)-covariant CPTP maps Psi: L(C^2 (x) C^2) -> L(C^2), Psi((G (x) G) X (G (x) G)^dag) = G Psi(X) G^dag, form a compact convex set of affine dimension 3. Proof sketch: the Choi matrix lies in the commutant of conj(G) (x) conj(G) (x) G on C^8 ~= 1/2 + 1/2 + 3/2, an algebra M_2(C) + C whose Hermitian part has real dimension 5; Tr_out maps the commutant onto span{I, SWAP}, so trace preservation imposes 2 real constraints. The set contains keep-receiver, keep-sender and singlet-reset maps. Numerical verification: real dimension 5, TP rank 2, affine dimension 3, covariance error 1e-16. To prove analytically (Schur–Weyl) for the manuscript; credit group-covariant channel literature.
Consequence (design theorem): no data-free covariant collision channel can encode a preferred spin direction; directional physics must enter through covariant data (frames), which motivates the canonicalised construction of T1.

T3 (flux separation; DERIVED, to red-team on data). On a ring, two systems with identical local data and gauge-trivially-equivalent edges except for the holonomy (flux) W = U_12 U_23 ... U_N1 can have different reduced dynamics (twisted XXZ). Any model whose messages ignore U_ij (transport-free) gives identical predictions for both, hence cannot be accurate on both; GQIN with transport can.

T4 (orbit generalisation; DERIVED). An exactly equivariant model trained on systems in one gauge has identical error on every gauge transform of those systems (error is gauge-invariant), whereas a non-equivariant model's error can grow under random gauges; tested by gauge-randomised test sets.

## 5. Compact experiment plan (budget <= 30-40 min on one T4)
Data: ring N = 6 qubits, H = Sum J S_i . R_{i,i+1} S_{i+1} + Sum h_i . S_i, local amplitude damping toward axis n_i; exact Lindblad (QuTiP), product initial states, local marginals at 40 steps; 160 random systems (random links, fluxes, fields, axes) x 4 initial states for train, 40 val, 80 test; extra test: the same test systems under random gauges; flux-sweep set (twisted XXZ, flux in [0, pi]).
Models (one per role): GQIN (ours); GQIN without transport (ablation, T3); non-equivariant QIN with link/field features as inputs (closest own baseline); matrix-feature gauge-covariant GNN in the style of Rayat et al. without CPTP output (closest prior, positivity not guaranteed); MPNN on Bloch vectors with all inputs (unconstrained strong baseline). 3 seeds, one shared 2-value LR pilot, 600 steps.
Metrics: trace-distance error (ID, gauge-randomised, flux sweep), equivariance error, invalid-state fraction, time.
