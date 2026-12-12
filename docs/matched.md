# Matched DGCNN results

[Home](../README.md) · [Aneumo](#aneumo) · [Advection](#advection) · [Reaction–diffusion](#reaction-diffusion) · [Burgers](#burgers) · [Allen–Cahn](#allen-cahn) · [Cold starts](#cold-starts)

Every warm comparison starts from the same validation-selected checkpoint within a task and seed. All methods reset their state and train for 100 additional epochs. Each table reports the mean ± sample standard deviation across seeds 2025, 2026 and 2027. Lower values are better in every metric.

[All per-seed results](../figures/gallery/data/matched.csv) · [Budget and anchor selection](experiments.md#matched-comparisons) · [Method definitions](methods.md) · [Compare tolerances](controlled-pdes.md#paired-results)

[![Paired changes from supervised continuation](../figures/gallery/exports/overview.png)](../figures/gallery/data/matched.csv)

The chart averages ratios computed within each seed. Dividing the rounded means in the tables can give different percentages. The residual units differ across equations.

## Aneumo

V-MAE measures normalized velocity error. Lₚ⁹⁵ measures the tail of absolute divergence in physical coordinates. JSD compares speed distributions. The evaluation uses per-case target ranges from labeled test cases. See the [normalization protocol](experiments.md#aneumo).

| Method | V-MAE | Lₚ⁹⁵ | JSD |
|:---|---:|---:|---:|
| Supervised | 0.0676 ± 0.0016 | 547.3395 ± 13.9683 | 0.0118 ± 0.0040 |
| Fixed PINN | 0.0960 ± 0.0012 | 90.3076 ± 1.2594 | 0.0729 ± 0.0048 |
| Adaptive PINN | 0.0849 ± 0.0012 | 157.5578 ± 3.5444 | 0.0408 ± 0.0050 |
| Uncertainty | 0.1280 ± 0.0011 | 2.5646 ± 0.1378 | 0.1871 ± 0.0115 |
| FAMO | 0.1467 ± 7.72e-05 | 0.1828 ± 0.0022 | 0.5800 ± 0.0135 |
| GradNorm | 0.0872 ± 0.0008 | 146.8917 ± 5.4617 | 0.0478 ± 0.0022 |
| PCGrad | 0.1282 ± 0.0008 | 1.8223 ± 0.2708 | 0.1898 ± 0.0061 |
| CAGrad | 0.1285 ± 0.0010 | 0.8915 ± 0.1183 | 0.1902 ± 0.0058 |
| GradAlign (SOAP) | 0.0909 ± 0.0008 | 101.7189 ± 4.2471 | 0.0568 ± 0.0027 |
| ConFIG | 0.1277 ± 0.0002 | 2.1823 ± 1.4151 | 0.1861 ± 0.0130 |
| DCGD | 0.1279 ± 0.0006 | 2.2844 ± 1.0468 | 0.1873 ± 0.0031 |
| NMT | 0.1261 ± 0.0010 | 8.5458 ± 0.7268 | 0.1839 ± 0.0062 |
| Du | 0.0856 ± 0.0035 | 185.3521 ± 23.5894 | 0.0419 ± 0.0156 |
| DPM | 0.0853 ± 0.0008 | 165.4900 ± 2.7987 | 0.0436 ± 0.0019 |
| PID Lagrangian | 0.0824 ± 0.0014 | 178.8049 ± 4.6177 | 0.0355 ± 0.0062 |
| **CGTC** | 0.0756 ± 0.0023 | 254.7895 ± 21.3625 | 0.0234 ± 0.0054 |

## Advection

[Field maps for 16 methods](controlled-pdes.md#advection-fields) · [Synchronized playback](../figures/pde/plots/advection.gif) · [Per-case MAE](../figures/pde/data/case-mae.csv)

For all four controlled equations, MAE uses the normalized scalar field and Lₚ⁹⁵ uses the absolute residual on the restored scale. Each seed is evaluated on the same 100 held-out trajectories per equation.

| Method | MAE | Lₚ⁹⁵ |
|:---|---:|---:|
| Supervised | 0.0474 ± 0.0006 | 3.2366 ± 0.0630 |
| Fixed PINN | 0.0845 ± 0.0024 | 0.6481 ± 0.0482 |
| Adaptive PINN | 0.0480 ± 0.0003 | 1.1812 ± 0.0117 |
| Uncertainty | 0.1569 ± 0.0022 | 0.0017 ± 0.0006 |
| FAMO | 0.0439 ± 0.0012 | 1.5613 ± 0.0189 |
| GradNorm | 0.0852 ± 0.0036 | 0.6861 ± 0.0437 |
| PCGrad | 0.0875 ± 0.0038 | 0.5576 ± 0.0725 |
| CAGrad | 0.1522 ± 0.0072 | 0.0480 ± 0.0526 |
| GradAlign (SOAP) | 0.0824 ± 0.0022 | 0.6283 ± 0.0599 |
| ConFIG | 0.0443 ± 0.0030 | 1.4589 ± 0.0592 |
| DCGD | 0.0435 ± 0.0015 | 1.4364 ± 0.0412 |
| NMT | 0.1569 ± 0.0022 | 0.0027 ± 0.0003 |
| Du | 0.0481 ± 0.0002 | 1.9084 ± 0.1000 |
| DPM | 0.0469 ± 0.0019 | 1.8040 ± 0.0393 |
| PID Lagrangian | 0.0511 ± 0.0015 | 1.5582 ± 0.0211 |
| **CGTC** | 0.0445 ± 0.0010 | 2.5301 ± 0.0159 |

## Reaction-diffusion

[Field maps for 16 methods](controlled-pdes.md#reaction-diffusion-fields) · [Synchronized playback](../figures/pde/plots/reaction_diffusion.gif) · [Per-case MAE](../figures/pde/data/case-mae.csv)

| Method | MAE | Lₚ⁹⁵ |
|:---|---:|---:|
| Supervised | 0.0265 ± 0.0023 | 1.3013 ± 0.0790 |
| Fixed PINN | 0.1072 ± 0.0004 | 0.0543 ± 0.0008 |
| Adaptive PINN | 0.0426 ± 0.0003 | 0.6715 ± 0.0251 |
| Uncertainty | 0.1099 ± 0.0004 | 0.0374 ± 0.0001 |
| FAMO | 0.0301 ± 0.0011 | 0.7717 ± 0.0117 |
| GradNorm | 0.1010 ± 0.0089 | 0.1337 ± 0.1326 |
| PCGrad | 0.0609 ± 0.0072 | 0.4735 ± 0.0908 |
| CAGrad | 0.1075 ± 0.0006 | 0.0464 ± 0.0011 |
| GradAlign (SOAP) | 0.1021 ± 0.0060 | 0.1005 ± 0.0698 |
| ConFIG | 0.0325 ± 0.0020 | 0.6116 ± 0.0422 |
| DCGD | 0.0337 ± 0.0021 | 0.6429 ± 0.0638 |
| NMT | 0.1099 ± 0.0004 | 0.0373 ± 0.0003 |
| Du | 0.0272 ± 0.0009 | 0.9020 ± 0.0355 |
| DPM | 0.0323 ± 0.0014 | 0.7170 ± 0.0480 |
| PID Lagrangian | 0.1099 ± 0.0004 | 0.0365 ± 0.0002 |
| **CGTC** | 0.0269 ± 0.0025 | 0.9882 ± 0.0336 |

## Burgers

[Field maps for 16 methods](controlled-pdes.md#burgers-fields) · [Synchronized playback](../figures/pde/plots/burgers.gif) · [Per-case MAE](../figures/pde/data/case-mae.csv)

| Method | MAE | Lₚ⁹⁵ |
|:---|---:|---:|
| Supervised | 0.0280 ± 0.0080 | 3.0488 ± 0.1639 |
| Fixed PINN | 0.1067 ± 0.0081 | 0.1965 ± 0.1648 |
| Adaptive PINN | 0.0585 ± 0.0249 | 1.0737 ± 0.4728 |
| Uncertainty | 0.1161 ± 0.0005 | 0.0052 ± 0.0071 |
| FAMO | 0.0263 ± 0.0069 | 1.8340 ± 0.2657 |
| GradNorm | 0.0884 ± 0.0031 | 0.6055 ± 0.0241 |
| PCGrad | 0.0745 ± 0.0346 | 0.5979 ± 0.4823 |
| CAGrad | 0.1024 ± 0.0113 | 0.2352 ± 0.1926 |
| GradAlign (SOAP) | 0.1001 ± 0.0124 | 0.2631 ± 0.2048 |
| ConFIG | 0.0279 ± 0.0007 | 1.4925 ± 0.0602 |
| DCGD | 0.0241 ± 0.0024 | 1.5167 ± 0.0840 |
| NMT | 0.1161 ± 0.0005 | 0.0048 ± 0.0065 |
| Du | 0.0290 ± 0.0055 | 2.0717 ± 0.0944 |
| DPM | 0.0325 ± 0.0026 | 1.8708 ± 0.1435 |
| PID Lagrangian | 0.0574 ± 0.0116 | 1.4428 ± 0.1965 |
| **CGTC** | 0.0273 ± 0.0093 | 2.0695 ± 0.0172 |

## Allen-Cahn

[Field maps for 16 methods](controlled-pdes.md#allen-cahn-fields) · [Synchronized playback](../figures/pde/plots/allen_cahn.gif) · [Per-case MAE](../figures/pde/data/case-mae.csv)

| Method | MAE | Lₚ⁹⁵ |
|:---|---:|---:|
| Supervised | 0.0252 ± 0.0022 | 1.1390 ± 0.0405 |
| Fixed PINN | 0.0302 ± 0.0024 | 0.7353 ± 0.0364 |
| Adaptive PINN | 0.0326 ± 0.0051 | 0.6808 ± 0.1443 |
| Uncertainty | 0.2845 ± 0.0024 | 0.1850 ± 0.0209 |
| FAMO | 0.0234 ± 0.0009 | 0.8289 ± 0.0562 |
| GradNorm | 0.0288 ± 0.0023 | 0.7476 ± 0.0743 |
| PCGrad | 0.0412 ± 0.0026 | 0.6421 ± 0.1078 |
| CAGrad | 0.1982 ± 0.0181 | 0.2623 ± 0.0200 |
| GradAlign (SOAP) | 0.0233 ± 0.0015 | 0.6567 ± 0.1336 |
| ConFIG | 0.0211 ± 0.0030 | 0.7360 ± 0.0956 |
| DCGD | 0.0228 ± 0.0009 | 0.7616 ± 0.0329 |
| NMT | 0.1695 ± 0.0175 | 0.3926 ± 0.0176 |
| Du | 0.0460 ± 0.0061 | 0.7077 ± 0.0157 |
| DPM | 0.0442 ± 0.0051 | 0.6972 ± 0.0386 |
| PID Lagrangian | 0.0805 ± 0.0294 | 0.6429 ± 0.0685 |
| **CGTC** | 0.0225 ± 0.0030 | 0.8443 ± 0.0975 |

## Cold starts

Cold starts load random weights and train for the duration of that seed’s supervised anchor plus 100 epochs. They use the [same total epoch budget](experiments.md#what-the-reported-budget-counts) as the corresponding warm runs, including the supervised stage. Only the four methods below have matched cold runs.

### Aneumo from scratch

Total epochs by seed · 2025 → 522 · 2026 → 486 · 2027 → 427

| Method | V-MAE | Lₚ⁹⁵ | JSD |
|:---|---:|---:|---:|
| Supervised | 0.0676 ± 0.0019 | 546.4828 ± 11.8591 | 0.0122 ± 0.0045 |
| Fixed PINN | 0.0980 ± 0.0003 | 77.2313 ± 2.0581 | 0.0694 ± 0.0017 |
| PCGrad | 0.1357 ± 0.0024 | 2.2756 ± 1.3684 | 0.1770 ± 0.0131 |
| **CGTC** | 0.0769 ± 0.0008 | 235.7368 ± 7.0840 | 0.0240 ± 0.0044 |

### Burgers from scratch

Total epochs by seed · 2025 → 150 · 2026 → 272 · 2027 → 362

| Method | MAE | Lₚ⁹⁵ |
|:---|---:|---:|
| Supervised | 0.0254 ± 0.0038 | 2.9806 ± 0.1247 |
| Fixed PINN | 0.1157 ± 0.0006 | 0.0127 ± 0.0054 |
| PCGrad | 0.0661 ± 0.0153 | 0.6618 ± 0.1491 |
| **CGTC** | 0.0243 ± 0.0056 | 1.7268 ± 0.0837 |

[Back to the main results](../README.md#results) · [Controlled PDE experiments](controlled-pdes.md) · [Controller diagnostics](controller.md)
