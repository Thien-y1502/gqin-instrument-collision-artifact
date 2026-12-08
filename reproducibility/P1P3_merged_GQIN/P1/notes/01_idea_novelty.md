# Paper 1 — Expanded idea and novelty boundary (state: ADVERSARIAL_SEARCHED, moderate depth)

Date: 2026-10-23. Search boundary: web search (arXiv, APS, IOP, publisher pages) with the query families listed in Section 4. This is a documented search boundary, not proof of novelty.

## 1. Why the original Paper-1 framing was too weak

| Original element | Problem found | Consequence |
|---|---|---|
| "Density-preserving theorem" (convex mixture of CPTP outputs is a state) | Immediate convexity fact | Demoted to Proposition; cannot carry the paper |
| "Quantum instrument attention" | Update Σ_j a_ij E_ij(ρ_j) is not an instrument (an instrument is a CP-map family on ONE input summing to a channel) | Terminology must be repaired or the reviewer rejects the framing |
| Attention a(x,y;ρ) arbitrary | Layer is nonlinear in ρ, so "CPTP layer" is false as stated | Must identify what physical object the nonlinear layer is |
| Toy tasks (qubit decay, random channel) | A single learned Kraus channel is near-optimal; attention unnecessary | One-line heuristic explains the gain → need tasks with interaction |
| Trace/PSD certificates | Identically zero by construction for QIN | Uninformative certificate; need a certificate that predicts error |

## 2. Expanded central idea (kept on the original programme axis)

Technical object: the instrument-routed collision layer

    ρ_i' = Σ_{j∈A(i)} Ψ_ij( I_ij(ρ_i) ⊗ ρ_j ),      a_ij(ρ_i) = Tr I_ij(ρ_i)

* {I_ij}_{j∈A(i)} is a genuine quantum instrument on the receiver: CP maps whose sum is trace preserving. The outcome j of the receiver's measurement selects which sender to listen to; the Born probability of outcome j IS the attention weight. "Quantum instrument neuron" is now literally correct.
* Ψ_ij : D(H_i ⊗ H_j) → D(H_i) is a CPTP collision channel acting on the post-measurement receiver state and the sender state (receiver memory + sender content), generalising GNN messages m(h_i, h_j).
* Self branch j=i uses a local channel Ψ_ii(I_ii(ρ_i)).

What the expansion buys (all on the original axis: density field, instrument kernel, admissible relation A, certificates):

1. Physical realisability (Prop. 1): each receiver map is the restriction to product inputs of one CPTP map on H_i ⊗ H_A(i). The nonlinearity of attention is exactly mean-field (product-state) closure nonlinearity, not an ad-hoc gate.
2. Unification (Prop. 2): commuting limit → classical attention / Markov-kernel message passing; trivial instrument + value channel → open quantum walk (Attal et al.); trivial instrument + unitary collision → mean-field quantum collision model; Ω = time with A(t)={t−1} → density-matrix RNN. QIN strictly contains all four.
3. Contraction certificate (Theorem 1): sup-trace-norm Lipschitz constant L ≤ κ_R + κ_S, with κ_R, κ_S trace-distance contraction coefficients of the receiver-side and sender-side channels. For qubits both are operator norms of 3×3 Bloch matrices → exactly/rigorously computable from trained parameters. Gives rollout error bound e_T ≤ Σ_t L^{T-1-t} δ_t; uniform-in-time when L<1. This certificate is informative (it predicts error growth), unlike trace/PSD flags.
4. Heralded content attention (variant QIN-H): a_ij ∝ Tr[Q_ij (ρ_i⊗ρ_j)], 0≤Q≤I — content-based addressing as a post-selected joint measurement; output still a valid state.
5. Continuous domain: I_x(dy) is an instrument-valued measure on Ω; positive normalised quadrature yields a valid QIN at every resolution (Prop. 3). Translation-invariant parameters → size transfer.

Boundaries stated up front: (i) a field of local density operators cannot represent inter-site entanglement (mean-field closure); (ii) QIN is a classical model of quantum-structured states — no quantum-advantage claim; (iii) physical realisation of a full layer needs one copy of each sender per receiver (no-cloning), the classical model does not.

## 3. Closest works (dissected at abstract/method level)

| Work | Overlap | Difference from QIN |
|---|---|---|
| DM-RNN, arXiv 2601.04592 (2026) | Density-matrix hidden state, CPTP (Choi) recurrent update | Single node, temporal only; no instrument routing, no message passing over a domain, no contraction certificate |
| Open quantum walks, Attal et al. (J. Stat. Phys. 2012; arXiv 1401.3305) | CPTP dynamics on graph nodes with operator-valued edges | Physics model, not learned; linear (fixed routing); special case of QIN (Prop. 2b) |
| Quantum walk neural networks, Dernbach et al. (Appl. Netw. Sci. 2019; arXiv 1801.05417) | Learned quantum-walk diffusion on graphs | Uses walk probabilities as classical diffusion on vector features; no density-state nodes |
| Gradient-descent QPT with Kraus/Stiefel, Ahmed et al., PRL 130, 150402 (2023) | Learned Kraus operators kept CPTP by Stiefel optimisation | Single global channel; used here as the simple same-budget challenger (LocalKraus baseline) |
| Inferring Markovian master equations of few-body observables in spin chains, arXiv 2201.11599 | Learn local reduced dynamics of interacting chains | Learns a fixed local generator; no state-dependent routing; QIN-fixed is the learned analogue |
| Machine learning time-local generators, arXiv 2101.08591; Lindbladian learning with neural DEs, arXiv 2603.07778 | Learned physically constrained open dynamics | Global/unstructured generator, not a reusable message-passing primitive |
| Quantum framework for event graphs, arXiv 2608.06058 (2026) | Mentions Kraus-channel message passing on a density operator | Conceptual framework without validated implementation (per abstract); global density operator, no instrument routing |
| Born-rule/softmax analogies (QLens 2510.11963; quasi-orthogonality 2504.13824) | Born rule ↔ attention analogy | Interpretive, no CPTP message passing model |
| Transfer tensor / process-tensor learning (Cerrillo–Cao PRL 2014; Guo et al. 2004.11038) | Learned dynamical maps for open systems | Linear maps on a single system; positivity not enforced per step |

Novelty state: SURVIVES_DOCUMENTED_SEARCH_BOUNDARY (moderate) for the combination "learned quantum instrument whose Born probabilities are the attention weights + CPTP collision messages + computable contraction certificate". Individual ingredients (CPTP learning, OQW, collision models, density RNN) are prior art and must be cited as such. Do not write "first".

## 4. Query families used

1. attention + density matrix + CPTP + message passing + quantum instrument
2. open quantum walk + graph neural network
3. transformer / transfer tensor + non-Markovian + positivity
4. collision model + mean-field + learning
5. Born rule / POVM + attention weights
6. local reduced density matrix dynamics + spin chain + GNN/Kraus
7. "quantum channel" message passing + Kraus + node density matrices
8. gradient-descent QPT Kraus Stiefel

To extend before submission: Google-Scholar-free primary search on arXiv listing for "quantum instrument" + "neural", "nonlinear quantum channel learning", "mean-field Lindblad learning", "positivity-preserving GNN".
