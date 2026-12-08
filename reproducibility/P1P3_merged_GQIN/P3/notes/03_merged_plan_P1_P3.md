# Merged paper (P1 + P3, approved by the user 2026-10-26)

Working title: "When does physical structure help message passing for open quantum dynamics? Completely positive
instrument-collision layers with and without local gauge symmetry"

## Central question
For learned surrogates of the local reduced dynamics of open spin networks, which structural constraints
(complete positivity of messages, state-dependent instrument routing, exact local-gauge equivariance) improve
accuracy, robustness or efficiency, and under which shifts?

## Evidence map (both papers' experiments are complete; claim ledgers PASS)
| Question | Answer | Source |
|---|---|---|
| CP collision layer vs unconstrained message passing, fixed Hamiltonian, in distribution | unconstrained MPNN / Transformer 48-56% more accurate on the XXZ ring; parity with MPNN on IBM-noise circuits | P1 C1, C2 |
| Does state-dependent instrument routing help? | no: fixed routing is 2.9% better (E1) / parity (E2); free (non-CP) messages 8% better on E1 | P1 C3 |
| Does validity matter in fixed-Hamiltonian tasks? | no measurable effect: unconstrained baselines produced no invalid states | P1 C4 |
| Parameter efficiency | 416 vs 6.9e4 parameters at 1.5x error | P1 C6 |
| Under random local frames (gauge shift) | exact GQIN keeps its error; non-equivariant models degrade 3-4x; augmentation recovers most, GQIN still 5% better | P3 C2 |
| CP layers vs unconstrained when parameters vary (random links, fields) | CP collision models 33-36% more accurate (architecture-confounded) | P3 C4 |
| Transport / flux | transport needed (39-41%); predictions follow 72% of flux response | P3 C3 |
| vs physics mean field | 75-91% more accurate | P1 C5, P3 C5 |
| Error floor of product closure | 0.03-0.06 | P1, P3 C6 |

## Story (bounded)
Structure is not a free accuracy gain: in a fixed-Hamiltonian ring and on device circuits, generic message passing
is as good or better, and neither instrument routing nor complete positivity of messages helps. Structure pays
when the task carries a symmetry the training data do not cover (local frames) and when the dynamics vary across
systems (heterogeneous couplings), where exact equivariance gives robustness that augmentation only approximates,
and CP collision channels give compact, valid, transferable models. The product-state closure sets a floor for all.

## Remaining work before writing
None experimental. Figures: (1) accuracy vs model families on E1/E2/rings; (2) gauge degradation; (3) flux
response; (4) ablation table. Venue fit: Machine Learning: Science and Technology / Physical Review Research.
