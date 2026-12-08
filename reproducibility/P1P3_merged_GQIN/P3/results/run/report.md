# Paper 3 (GQIN) results

## Tests
```
{
 "data_gauge_symmetry_max_abs": 2.1752593171164847e-08,
 "meanfield_vs_exact_J0_max_abs": 5.8487127363449076e-08,
 "equivariance_GQIN": 4.3109536281054327e-16,
 "max_norm_GQIN": 1.0,
 "equivariance_GQIN-noT": 4.616450859790452e-16,
 "max_norm_GQIN-noT": 1.0,
 "equivariance_QIN-noneq": 0.24672860862244134,
 "max_norm_QIN-noneq": 1.0,
 "equivariance_CanonGNN": 6.771522245304832e-15,
 "max_norm_CanonGNN": 3.6293294420788405,
 "equivariance_MPNN": 0.6017604253299055,
 "max_norm_MPNN": 2.9068571525040374,
 "equivariance_MeanField": 2.5335231040299946e-15,
 "max_norm_MeanField": 1.0,
 "transport_free_flux_spread": 0.0,
 "PASS": true
}
```

## Trace-distance error by split (mean over seeds)

| split | model | td mean | td std | td_last10 mean | td_last10 std | invalid_frac mean | invalid_frac std | max_norm mean | max_norm std |
|---|---|---|---|---|---|---|---|---|---|
| flux | CanonGNN | 0.07854 | 0.002822 | 0.03739 | 0.0008916 | 0.00025 | 0.0002205 | 1.015 | 0.02614 |
| flux | GQIN | 0.05526 | 0.0002013 | 0.02755 | 0.0002819 | 0 | 0 | 0.983 | 0.001273 |
| flux | GQIN-noT | 0.07861 | 0.0002952 | 0.04564 | 0.0002841 | 0 | 0 | 0.9667 | 0.002851 |
| flux | MPNN | 0.0828 | 0.001959 | 0.04141 | 0.001284 | 0 | 0 | 0.9713 | 0.00625 |
| flux | MeanField | 0.2292 | nan | 0.2031 | nan | 0 | nan | 1 | nan |
| flux | QIN-noneq | 0.05559 | 0.0002413 | 0.02763 | 0.0004719 | 0 | 0 | 0.9815 | 0.0009401 |
| n8 | CanonGNN | 0.08378 | 0.002485 | 0.03735 | 0.001065 | 0.0003646 | 0.0003932 | 1.007 | 0.00822 |
| n8 | GQIN | 0.05539 | 0.0002074 | 0.02721 | 0.0002279 | 0 | 0 | 0.9844 | 0.0008231 |
| n8 | GQIN-noT | 0.09448 | 0.0001162 | 0.05187 | 0.0001789 | 0 | 0 | 0.9644 | 0.0009126 |
| n8 | MPNN | 0.08839 | 0.00218 | 0.03998 | 0.00164 | 0.0002604 | 0.0003253 | 1.005 | 0.005386 |
| n8 | MeanField | 0.2238 | nan | 0.2055 | nan | 0 | nan | 1 | nan |
| n8 | QIN-noneq | 0.05648 | 0.0001796 | 0.02855 | 9.23e-05 | 0 | 0 | 0.9843 | 0.001338 |
| test | CanonGNN | 0.08249 | 0.003347 | 0.03886 | 0.0009753 | 0.0002214 | 0.0001113 | 1.033 | 0.01142 |
| test | GQIN | 0.05491 | 0.0002748 | 0.0288 | 0.000138 | 0 | 0 | 0.9908 | 0.0006559 |
| test | GQIN-noT | 0.09232 | 0.0001065 | 0.05541 | 6.598e-05 | 0 | 0 | 0.9772 | 0.001633 |
| test | MPNN | 0.08607 | 0.00158 | 0.04103 | 0.0007201 | 6.076e-05 | 2.711e-05 | 1.015 | 0.007845 |
| test | MeanField | 0.2215 | nan | 0.1991 | nan | 0 | nan | 1 | nan |
| test | QIN-noneq | 0.05515 | 9.307e-05 | 0.02917 | 0.0001369 | 0 | 0 | 0.9925 | 0.001046 |
| testg | CanonGNN | 0.08249 | 0.003347 | 0.03886 | 0.0009753 | 0.0002214 | 0.0001113 | 1.033 | 0.01142 |
| testg | GQIN | 0.05491 | 0.0002748 | 0.0288 | 0.000138 | 0 | 0 | 0.9908 | 0.0006558 |
| testg | GQIN-noT | 0.09232 | 0.0001065 | 0.05541 | 6.597e-05 | 0 | 0 | 0.9772 | 0.001633 |
| testg | MPNN | 0.3629 | 0.07359 | 0.414 | 0.123 | 0.1708 | 0.09467 | 4.866 | 2.746 |
| testg | MeanField | 0.2215 | nan | 0.1991 | nan | 0 | nan | 1 | nan |
| testg | QIN-noneq | 0.1824 | 0.02733 | 0.1599 | 0.03557 | 0 | 0 | 0.9767 | 0.009523 |

## Equivariance error (complex128, 80 test systems x 8 gauges)

| model | equiv_err_mean | equiv_err_max |
|---|---|---|
| CanonGNN | 1.091e-15 | 2.679e-15 |
| GQIN | 1.958e-15 | 5.477e-15 |
| GQIN-noT | 1.588e-15 | 4.872e-15 |
| MPNN | 0.9272 | 6.482 |
| MeanField | 1.19e-15 | 4.106e-15 |
| QIN-noneq | 0.3947 | 0.6258 |

## Training (best LR from pilot)

| model | lr | val | train_s | n_params |
|---|---|---|---|---|
| CanonGNN | 0.003 | 0.08105 | 209 | 4.378e+04 |
| GQIN | 0.003 | 0.05586 | 271.5 | 6.782e+04 |
| GQIN-noT | 0.003 | 0.09142 | 271.1 | 6.552e+04 |
| MPNN | 0.003 | 0.08446 | 173.7 | 4.685e+04 |
| QIN-noneq | 0.003 | 0.05628 | 260.7 | 6.936e+04 |

## Paired bootstrap over systems (>0 favours GQIN; Holm within family)

| family | comparator | ours | comp | diff_comp_minus_ours | ci_lo | ci_hi | rel | p | p_holm |
|---|---|---|---|---|---|---|---|---|---|
| ID test | GQIN-noT | 0.05491 | 0.09232 | 0.03741 | 0.03504 | 0.03987 | 0.4052 | 0.0001 | 0.0005 |
| ID test | QIN-noneq | 0.05491 | 0.05515 | 0.0002452 | 2.446e-05 | 0.0004594 | 0.004446 | 0.0304 | 0.0304 |
| ID test | CanonGNN | 0.05491 | 0.08249 | 0.02758 | 0.02595 | 0.02925 | 0.3344 | 0.0001 | 0.0005 |
| ID test | MPNN | 0.05491 | 0.08607 | 0.03116 | 0.02927 | 0.03304 | 0.3621 | 0.0001 | 0.0005 |
| ID test | MeanField | 0.05491 | 0.2215 | 0.1666 | 0.1616 | 0.1716 | 0.7521 | 0.0001 | 0.0005 |
| Gauge-randomised test | GQIN-noT | 0.05491 | 0.09232 | 0.03741 | 0.03504 | 0.03987 | 0.4052 | 0.0001 | 0.0005 |
| Gauge-randomised test | QIN-noneq | 0.05491 | 0.1824 | 0.1275 | 0.1207 | 0.1343 | 0.699 | 0.0001 | 0.0005 |
| Gauge-randomised test | CanonGNN | 0.05491 | 0.08249 | 0.02758 | 0.02595 | 0.02925 | 0.3344 | 0.0001 | 0.0005 |
| Gauge-randomised test | MPNN | 0.05491 | 0.3629 | 0.308 | 0.2865 | 0.3317 | 0.8487 | 0.0001 | 0.0005 |
| Gauge-randomised test | MeanField | 0.05491 | 0.2215 | 0.1666 | 0.1616 | 0.1716 | 0.7521 | 0.0001 | 0.0005 |
| N=8 size transfer (exploratory) | GQIN-noT | 0.05539 | 0.09448 | 0.03909 | 0.0356 | 0.04308 | 0.4137 | 0.0001 | 0.0005 |
| N=8 size transfer (exploratory) | QIN-noneq | 0.05539 | 0.05648 | 0.001089 | 0.0006263 | 0.001547 | 0.01928 | 0.0001 | 0.0005 |
| N=8 size transfer (exploratory) | CanonGNN | 0.05539 | 0.08378 | 0.02839 | 0.02412 | 0.03365 | 0.3389 | 0.0001 | 0.0005 |
| N=8 size transfer (exploratory) | MPNN | 0.05539 | 0.08839 | 0.033 | 0.02878 | 0.03826 | 0.3733 | 0.0001 | 0.0005 |
| N=8 size transfer (exploratory) | MeanField | 0.05539 | 0.2238 | 0.1684 | 0.1605 | 0.1763 | 0.7525 | 0.0001 | 0.0005 |
| Gauge degradation (testg - test) | GQIN | nan | 0.05491 | -3.725e-10 | -7.404e-09 | 6.799e-09 | -6.785e-09 | 0.923 | 1 |
| Gauge degradation (testg - test) | GQIN-noT | nan | 0.09232 | 1.77e-09 | -5.029e-09 | 8.568e-09 | 1.917e-08 | 0.6308 | 1 |
| Gauge degradation (testg - test) | QIN-noneq | nan | 0.05515 | 0.1272 | 0.1205 | 0.1341 | 2.307 | 0.0001 | 0.0006 |
| Gauge degradation (testg - test) | CanonGNN | nan | 0.08249 | 5.588e-10 | -5.215e-09 | 6.519e-09 | 6.774e-09 | 0.8866 | 1 |
| Gauge degradation (testg - test) | MPNN | nan | 0.08607 | 0.2768 | 0.2555 | 0.3003 | 3.216 | 0.0001 | 0.0006 |
| Gauge degradation (testg - test) | MeanField | nan | 0.2215 | -1.676e-09 | -7.823e-09 | 4.284e-09 | -7.568e-09 | 0.6198 | 1 |
| Flux sweep: transport-free vs GQIN | flux=0.000 | 0.05562 | 0.07829 | 0.02267 | 0.01748 | 0.02896 | 0.2895 | 0.0001 | 0.0005 |
| Flux sweep: transport-free vs GQIN | flux=0.785 | 0.05538 | 0.07856 | 0.02318 | 0.01846 | 0.02886 | 0.2951 | 0.0001 | 0.0005 |
| Flux sweep: transport-free vs GQIN | flux=1.571 | 0.05502 | 0.07831 | 0.02329 | 0.01948 | 0.02787 | 0.2974 | 0.0001 | 0.0005 |
| Flux sweep: transport-free vs GQIN | flux=2.356 | 0.05493 | 0.07835 | 0.02342 | 0.02052 | 0.02705 | 0.2989 | 0.0001 | 0.0005 |
| Flux sweep: transport-free vs GQIN | flux=3.142 | 0.05534 | 0.07955 | 0.02422 | 0.02138 | 0.02748 | 0.3044 | 0.0001 | 0.0005 |

## Flux sweep error (mean over bases)

| model | flux=0.00 | flux=0.79 | flux=1.57 | flux=2.36 | flux=3.14 |
|---|---|---|---|---|---|
| GQIN | 0.05562 | 0.05538 | 0.05502 | 0.05493 | 0.05534 |
| GQIN-noT | 0.07829 | 0.07856 | 0.07831 | 0.07835 | 0.07955 |
| QIN-noneq | 0.05582 | 0.05567 | 0.05537 | 0.05533 | 0.05576 |
| CanonGNN | 0.07807 | 0.07815 | 0.0783 | 0.07864 | 0.07955 |
| MPNN | 0.08319 | 0.08303 | 0.08265 | 0.08238 | 0.08274 |
| MeanField | 0.2302 | 0.2296 | 0.2292 | 0.2288 | 0.2284 |

## Exact flux sensitivity (TD to flux-0 dynamics)

| flux | exact_change |
|---|---|
| 0 | 0 |
| 0.7854 | 0.01568 |
| 1.571 | 0.03121 |
| 2.356 | 0.04663 |
| 3.142 | 0.06162 |