# Paper 3 — result forensics (frozen run QIN-P3-v2 + DEV1 checks), 2026-10-25

Source of truth: `results/run/` (report.md, stats_paired.csv, eval_rows.csv, equivariance.csv, flux.csv,
posthoc_flux_tracking.csv, posthoc_aug_stats.csv), `results/confirm/confirm_stats.csv`.
Data: data.npz sha256 3aeecf26... (exact Lindblad, QuTiP 5.3.1); fresh confirmation draw seed 20261027.
Compute: data generated locally (6 min, 4 cores); training/eval on local CPU (~25 min, 4 workers) after
measuring 0.9 s/step on Colab T4 (launch-bound). Ledgers: claim ledger, iteration log (AM1, DEV1), data audit PASS.

## RQ by RQ
| RQ | Verdict | Evidence |
|---|---|---|
| RQ1 equivariance + validity | SUPPORTED (C1) | max equivariance error 5.5e-15 (complex128, 80 systems x 8 gauges); max Bloch norm < 1 on all splits |
| RQ2 orbit generalisation | SUPPORTED, NARROWED (C2) | GQIN unchanged under random gauges; non-equivariant QIN 0.055 -> 0.182, MPNN 0.086 -> 0.363 (17% invalid). Augmentation closes most of the gap: augmented QIN 0.058-0.061, GQIN 4.7-5.4% better (fresh draw confirmed, Holm p < 0.001) |
| RQ3 transport / flux | PARTIALLY SUPPORTED (C3) | transport-free 39-41% worse at every flux; GQIN predictions follow 72% of the exact flux response (0.044 vs 0.062 at pi), transport-free 0 by construction. Pre-registered signature "transport-free error grows with flux" NOT observed (flat 0.078-0.080) |
| RQ4 ID accuracy | SUPPORTED (C4) | GQIN 0.0549 ~ non-equivariant QIN 0.0552 (parity on fresh draw, p = 0.11); 33-36% better than unconstrained GNNs (architecture confound noted) |
| RQ5 vs mean-field physics | SUPPORTED (C5) | 75% lower error than mean-field Lindblad on ID, gauge-randomised and N=8 (exploratory, 10 systems, unchanged GQIN error 0.0554) |

## Adversarial findings that shape the paper
1. Equivariance buys robustness, not ID accuracy: in the training gauge family the non-equivariant CPTP QIN is
   as accurate. The value of exact equivariance over the obvious alternative (augmentation) is about 5% accuracy
   plus exactness; this must be stated as the measured effect, not as "orbit generalisation is impossible
   otherwise".
2. The accuracy gap between CPTP collision models and unconstrained GNNs is confounded by architecture
   (channels from a per-system hypernetwork vs per-step MLP updates); it is not evidence that complete
   positivity itself improves accuracy.
3. All models share a product-state closure; the error floor (0.055 mean, 0.029 late-time) is a limitation.
4. The covariant-channel lemma is prior-art level (Rudnicki 2026, Al Nuwairan 2013); canonicalisation is known
   (Kaba et al. 2023). The contribution is the combination (exactly gauge-equivariant + CPTP-valid message
   passing on density fields) and its evaluation, not new theory.
5. N=8 transfer is exploratory (10 systems).

## Verdict
CONDITIONALLY_READY for writing with the bounded claim:

"A message-passing layer whose updates are completely positive instrument-collision channels written in
canonical local frames is exactly equivariant under local spin-frame (gauge) changes and always outputs valid
states. On dissipative spin rings with spin-orbit-type exchange it matches a non-equivariant CPTP layer in the
training gauge, keeps that accuracy under arbitrary local gauges where non-equivariant models fail, is about 5%
more accurate than gauge augmentation, follows most of the flux-induced change in dynamics and is 75% more
accurate than mean-field Lindblad dynamics."

Assessed strength: moderate (MLST / PRR / Quantum Machine Intelligence level); not a breakthrough.
Conditions before submission: none blocking for experiments; theory section must credit prior covariant-channel
work, and the N=8 claim stays exploratory.
