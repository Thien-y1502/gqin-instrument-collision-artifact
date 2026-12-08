# Paper 1 — Formal object, propositions and theorem (state: DERIVED; numerical red-team in code/tests_theory.py)

## Setting

* Domain Ω with measure μ; finite case Ω = V (sites), μ = counting measure. Admissible relation A ⊂ Ω×Ω, A(i) = {j : (i,j) ∈ A}, self loop i ∈ A(i).
* Local Hilbert space H_i ≅ C^d; density field ρ = (ρ_i)_{i∈V}, ρ_i ∈ D(H_i) = {ρ ≥ 0, Tr ρ = 1}.
* Distance on fields: d_∞(ρ,σ) = max_i D(ρ_i,σ_i), D = ½‖·‖_1 (trace distance).
* Contraction coefficient of a linear map N that is trace preserving: η(N) = sup_{X=X†, Tr X=0, X≠0} ‖N(X)‖_1/‖X‖_1 ∈ [0,1] for CPTP N.

## Definition (QIN layer, instrument-routed collision form)

For each receiver i:
* instrument {I_ij}_{j∈A(i)}: CP maps on L(H_i) with Σ_j I_ij trace preserving (Kraus blocks K_{ij,r}, Σ_{j,r} K†K = I);
* collision channels Ψ_ij: L(H_i⊗H_j) → L(H_i) CPTP for j ≠ i, local channel Ψ_ii: L(H_i) → L(H_i).

    Φ(ρ)_i = Ψ_ii(I_ii(ρ_i)) + Σ_{j∈A(i)\{i}} Ψ_ij(I_ij(ρ_i) ⊗ ρ_j).

Attention weights are Born probabilities a_ij(ρ_i) = Tr I_ij(ρ_i); post-measurement receiver state ρ̂_{i|j} = I_ij(ρ_i)/a_ij. Equivalently Φ(ρ)_i = Σ_j a_ij Ψ_ij(ρ̂_{i|j} ⊗ ρ_j).

Variants used as ablations: QIN-fixed (I_ij = c_ij·id, state-independent attention), QIN-value (Ψ_ij(τ⊗ρ) = E_ij(ρ), receiver discarded), QIN-H (heralded attention a_ij ∝ Tr[Q_ij(ρ_i⊗ρ_j)], 0≤Q_ij≤I, post-measurement pair state fed to Ψ_ij), QIN-free (same routing, messages are unconstrained Hermiticity- and trace-preserving affine maps; positivity not guaranteed).

## Proposition 1 (validity and physical realisability) — construction property, not a headline theorem

For every i the map ρ_i ⊗ (⊗_{j∈A(i)\{i}} ρ_j) ↦ Φ(ρ)_i is the restriction to product inputs of the CPTP map
  Γ_i = Ψ_ii∘I_ii⊗Tr_{A(i)} + Σ_{j≠i} Ψ_ij∘(I_ij ⊗ id_j ⊗ Tr_{A(i)\{i,j}}).
Proof: each summand is CP; trace: Tr Γ_i(X) = Σ_j Tr(I_ij ⊗ Tr_rest)(X) = Tr X because Σ_j I_ij is TP. Hence Φ(ρ)_i ∈ D(H_i). ∎
Remark: Φ is nonlinear in ρ only through the product-state embedding (mean-field closure). Physical execution of the whole layer needs one copy of each sender per receiver.

## Proposition 2 (reductions)

(a) Commuting limit: if all ρ_i, Kraus operators and channel outputs are diagonal in a fixed basis, Φ is classical attention-weighted Markov-kernel message passing with attention a_ij(p_i) = Σ_x p_i(x) q_ij(x) (q_ij(x) = Σ_r |K_{ij,r}(·,x)|², Σ_j q_ij(x) = 1).
(b) I_ij = c_ij·id with Σ_j c_ij = 1 and Ψ_ij(τ⊗ρ) = E_ij(ρ): Φ(ρ)_i = Σ_j c_ij E_ij(ρ_j), linear in the field, the pull form of an open quantum walk.
(c) Trivial instrument and Ψ_ij(τ⊗ρ) = Tr_2[U_ij(τ⊗ρ)U_ij†]: one step of a randomly scheduled mean-field quantum collision model.
(d) Ω = time grid, A(t) = {t−1}: recurrent CPTP update of a single density state (density-matrix RNN class).
Proofs: direct substitution. ∎

## Theorem 1 (contraction certificate)

Define for each receiver i and sender configuration ρ_A:
  M_{i,ρ_A}(X) = Ψ_ii(I_ii(X)) + Σ_{j≠i} Ψ_ij(I_ij(X) ⊗ ρ_j)      (a CPTP map on H_i)
  N_{ij,τ}(Y)  = Ψ_ij(τ ⊗ Y)                                      (a CPTP map H_j → H_i, τ ∈ D(H_i))
  κ_R = max_i sup_{ρ_A} η(M_{i,ρ_A}),   κ_S = max_{i, j≠i} sup_τ η(N_{ij,τ}).
Then for all fields ρ, σ:   d_∞(Φ(ρ), Φ(σ)) ≤ (κ_R + κ_S) d_∞(ρ, σ).

Proof. Write Δ_k = ρ_k − σ_k (Hermitian, traceless). Multilinearity gives
  Φ(ρ)_i − Φ(σ)_i = M_{i,ρ_A}(Δ_i) + Σ_{j≠i} Ψ_ij(I_ij(σ_i) ⊗ Δ_j).
First term: ‖M(Δ_i)‖_1 ≤ η(M)‖Δ_i‖_1 ≤ κ_R ‖Δ_i‖_1.
Second term: I_ij(σ_i) = p_j τ_j with p_j = Tr I_ij(σ_i) ≥ 0, Σ_{j≠i} p_j ≤ 1, τ_j ∈ D(H_i). Then
  ‖Σ_j p_j N_{ij,τ_j}(Δ_j)‖_1 ≤ Σ_j p_j η(N_{ij,τ_j}) ‖Δ_j‖_1 ≤ κ_S max_j ‖Δ_j‖_1.
Divide by 2 and take max over i. ∎

Sharper: the factor κ_S can be multiplied by max_i (1 − inf a_ii) (mass routed to neighbours).

Corollary 1 (rollout bound). Let x_t be any trajectory of fields, G = Φ^{(m)} a QIN step made of m layers with constants L_1..L_m, L = Π L_ℓ, and δ_t = d_∞(G(x_t), x_{t+1}) the one-step (teacher-forced) defect. Then the free rollout y_t = G^t(x_0) satisfies
  e_T := d_∞(y_T, x_T) ≤ Σ_{t=0}^{T−1} L^{T−1−t} δ_t,
and if L < 1, e_T ≤ sup_t δ_t /(1 − L) for all T. Proof: e_{t+1} ≤ d_∞(G(y_t),G(x_t)) + δ_t ≤ L e_t + δ_t. ∎
The bound B_T = Σ L^{T−1−t} δ_t is computable from the trained model (L) and from data (δ_t); comparing B_T with the realised e_T is an informative certificate. Unconstrained models have no a-priori L.

## Qubit computability (d = 2)

Bloch form: a TP map N acts as r ↦ T r + t and D(ρ,σ) = ½|r − s|, hence η(N) = ‖T‖_op (spectral norm of a 3×3 real matrix).
* N_{ij,τ}: T_N(u) = C_0 + Σ_k u_k C_k, affine in the Bloch vector u of τ. u ↦ ‖T_N(u)‖_op is convex, so the sup over the Bloch ball is attained on the sphere. Rigorous evaluation: max over a spherical grid with covering radius ε plus ε·σ_max([C_1 C_2 C_3] as 9×3) (Lipschitz constant of u ↦ T_N(u) in Frobenius norm).
* M_{i,ρ_A}: T_M(s_A) = A_i + Σ_{j≠i} B_ij(s_j), B_ij linear in sender Bloch vector s_j. Rigorous upper bound κ_R ≤ max_i ‖A_i‖_op + Σ_j σ_max(B_ij as 9×3); lower bound by projected gradient ascent over sender Bloch vectors. Report the interval.
Matrix entries: T[l,k] = ½ Tr(σ_l N(σ_k)).

## Proposition 3 (continuum consistency, finite resolution validity)

Continuous layer: Φ(ρ)(x) = ∫_{A(x)} Ψ_{x,y}(I_x(dy)(ρ(x)) ⊗ ρ(y)) with instrument-valued measure I_x(dy) = Σ_r K_r(x,y) · K_r(x,y)† μ(dy) and ∫ Σ_r K_r† K_r μ(dy) = I.
Quadrature (y_k, w_k ≥ 0) with renormalised Kraus K̃_{k,r} = √w_k K_r(x,y_k) S_x^{-1/2}, S_x = Σ_k w_k Σ_r K_r(x,y_k)†K_r(x,y_k), defines a valid finite QIN at every resolution (Prop. 1 applies). If K, Ψ are Lipschitz in y and the quadrature has error O(h^p) for Lipschitz integrands, the layer error is O(h^p) in d_∞ and propagates through rollouts with Corollary 1. Status: DERIVED, not tested in Paper 1 experiments (deferred to Paper 2 on spectral/discretisation certificates). Paper 1 tests only the discrete analogue: size transfer with translation-invariant parameters.

## Assumption ledger (short)

| Assumption | Role | Test | Failure consequence |
|---|---|---|---|
| Product (mean-field) closure of local states | Defines the state space | Exact many-body ground truth contains correlations; irreducible error measured by every model | Long-horizon error floor; claims restricted to local marginal prediction |
| Markov closure (next local states depend on current local states) | One-step model | Same data for all models; GRU baseline with memory tests whether memory helps | If GRU wins at long horizon, non-Markov memory matters |
| Translation invariance (chain task) | Size transfer | Ring Hamiltonian is translation invariant | Not applicable to device task (per-edge parameters) |
| Qubit sites (d=2) | Exact certificate computation | — | d>2 certificate needs SDP/sampling |
