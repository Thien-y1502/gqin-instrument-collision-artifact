# fig5: Heterogeneous Spin Rings Under Local Gauge Transformations

## Caption
Local trace-distance error on heterogeneous six-spin systems across original held-out (n = 80, filled circles) and independent fresh confirmation cohorts (n = 80, open squares). Panel (a) shows performance in the training gauge family, and panel (b) shows equivalent systems under random sitewise SO(3) local rotations. GQIN preserves identical accuracy across gauges (0.05491 original; 0.05784 fresh), whereas non-equivariant QIN and MPNN degrade sharply; random-gauge augmentation recovers most of the gap while leaving a 4.73% relative reduction for GQIN.

## Provenance
- `plot_data.csv` SHA-256: `e0705e67f08f3260f5fa71e5fd2766d78133450d39ca549ba488e45f5a809efd` (12 rows)
- Upstream `P3/results/run/stats_paired.csv` SHA-256: `ee0695c49419027700123afffd10b1838c3961ce79526f3b91c394882734f5d5`
- Upstream `P3/results/run/posthoc_aug_stats.csv` SHA-256: `7741aa269679b90c96b6b6003d3afd127edb6cf147c16d5c0406f26d168e9b77`
- Upstream `P3/results/confirm/confirm_stats.csv` SHA-256: `5c13b1e6e4431dbb229e5d174af922946cd3f887058b0fd90d51b1a4fbf601b0`
- Visual QA: Fixed non-overlapping log tick labels and deduplicated legend.
