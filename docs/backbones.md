# Aneumo results by backbone

The first seven tables report the paper’s five-seed comparison. PointNet++ and DGCNN appear in the main paper. The other five backbones come from Supplementary Table 3. Each table ends with CGTC.

[PointNet++](#pointnet) · [DGCNN](#dgcnn) · [KPConv](#kpconv) · [PointConv](#pointconv) · [PointMLP](#pointmlp) · [PointNeXt](#pointnext) · [Point Transformer](#point-transformer)

In the original comparison CGTC starts from supervised weights, while the other physics methods train jointly from random initialization. For a comparison with the same starting weights across all methods, see the separate [shared-anchor DGCNN table](#dgcnn-with-a-shared-anchor).

**Reading the tables.** V-MAE measures normalized velocity error. Lₚ⁹⁵ is the 95th percentile of absolute divergence. JSD compares the predicted and reference speed distributions. Entries retain the reported mean ± standard deviation. A printed 0.00 ± 0.00 gives only two decimal places.

**Min ε** is the smallest tested allowance for a relative V-MAE increase over supervision for which the method avoids collapse and meets the error budget. **Status** is the most frequent outcome across seeds. A run is stable when JSD ≤ 0.05 and M₀.₂ ≤ 0.10. It collapses when JSD > 0.20 or M₀.₂ > 0.30. All other runs are degraded. M₀.₂ is the fraction of predicted normalized speeds below 0.2.

## PointNet++

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.0576 ± 0.0005 | 593.63 ± 6.33 | 0.0086 ± 0.0011 | Stable |
| Fixed PINN | 100% | 0.1149 ± 0.0010 | 53.89 ± 3.59 | 0.1250 ± 0.0087 | Degraded |
| Adaptive PINN | 75% | 0.0985 ± 0.0014 | 131.06 ± 4.42 | 0.0566 ± 0.0017 | Degraded |
| Uncertainty | Infeasible | 0.1425 ± 0.0003 | 0.69 ± 0.11 | 0.1876 ± 0.0140 | Collapsed |
| FAMO | Infeasible | 0.1662 ± 0.0206 | 0.00 ± 0.00 | 0.6276 ± 0.0353 | Collapsed |
| GradNorm | Infeasible | 0.1459 ± 0.0002 | 0.65 ± 0.29 | 0.5216 ± 0.0082 | Collapsed |
| PCGrad | Infeasible | 0.1216 ± 0.0006 | 16.71 ± 2.46 | 0.1550 ± 0.0053 | Collapsed |
| CAGrad | 100% | 0.1147 ± 0.0015 | 55.35 ± 1.86 | 0.1202 ± 0.0081 | Degraded |
| GradAlign | 100% | 0.1145 ± 0.0013 | 57.19 ± 2.83 | 0.1234 ± 0.0048 | Degraded |
| ConFIG | Infeasible | 0.1413 ± 0.0003 | 0.25 ± 0.18 | 0.1665 ± 0.0092 | Collapsed |
| DCGD | 100% | 0.1146 ± 0.0010 | 51.46 ± 2.62 | 0.1194 ± 0.0036 | Degraded |
| **CGTC** | 20% | 0.0686 ± 0.0007 | 483.96 ± 44.55 | 0.0121 ± 0.0020 | Stable |

## DGCNN

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.0611 ± 0.0005 | 560.37 ± 8.27 | 0.0090 ± 0.0010 | Stable |
| Fixed PINN | 75% | 0.1069 ± 0.0007 | 56.84 ± 1.60 | 0.0982 ± 0.0082 | Degraded |
| Adaptive PINN | 40% | 0.0855 ± 0.0007 | 154.11 ± 2.50 | 0.0311 ± 0.0017 | Stable |
| Uncertainty | Infeasible | 0.1419 ± 0.0006 | 0.59 ± 0.22 | 0.1632 ± 0.0129 | Collapsed |
| FAMO | Infeasible | 0.1484 ± 0.0019 | 0.00 ± 0.00 | 0.5932 ± 0.0071 | Collapsed |
| GradNorm | Infeasible | 0.1458 ± 0.0002 | 0.21 ± 0.09 | 0.5844 ± 0.0021 | Collapsed |
| PCGrad | 100% | 0.1219 ± 0.0008 | 16.31 ± 0.28 | 0.1572 ± 0.0104 | Degraded |
| CAGrad | 75% | 0.1069 ± 0.0008 | 57.04 ± 1.08 | 0.1015 ± 0.0057 | Degraded |
| GradAlign | 75% | 0.1067 ± 0.0008 | 58.21 ± 1.91 | 0.0909 ± 0.0014 | Degraded |
| ConFIG | Infeasible | 0.1396 ± 0.0035 | 0.24 ± 0.21 | 0.1659 ± 0.0092 | Collapsed |
| DCGD | 75% | 0.1069 ± 0.0009 | 57.59 ± 1.33 | 0.0890 ± 0.0042 | Degraded |
| **CGTC** | 20% | 0.0732 ± 0.0005 | 229.67 ± 4.29 | 0.0203 ± 0.0016 | Stable |

## KPConv

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.0985 ± 0.0005 | 322.29 ± 5.51 | 0.0285 ± 0.0019 | Stable |
| Fixed PINN | 20% | 0.1146 ± 0.0008 | 57.13 ± 2.95 | 0.1208 ± 0.0066 | Degraded |
| Adaptive PINN | 8% | 0.1058 ± 0.0007 | 133.03 ± 4.24 | 0.0646 ± 0.0031 | Degraded |
| Uncertainty | 75% | 0.1424 ± 0.0006 | 0.59 ± 0.10 | 0.1951 ± 0.0161 | Degraded |
| FAMO | Infeasible | 0.1546 ± 0.0087 | 0.00 ± 0.00 | 0.6070 ± 0.0222 | Collapsed |
| GradNorm | Infeasible | 0.1458 ± 0.0002 | 0.06 ± 0.06 | 0.5553 ± 0.0256 | Collapsed |
| PCGrad | 40% | 0.1314 ± 0.0007 | 7.45 ± 2.01 | 0.1766 ± 0.0051 | Degraded |
| CAGrad | 20% | 0.1158 ± 0.0006 | 53.57 ± 2.23 | 0.1255 ± 0.0020 | Degraded |
| GradAlign | 20% | 0.1146 ± 0.0006 | 56.37 ± 0.95 | 0.1217 ± 0.0041 | Degraded |
| ConFIG | 75% | 0.1415 ± 0.0002 | 0.10 ± 0.02 | 0.1681 ± 0.0077 | Degraded |
| DCGD | 20% | 0.1182 ± 0.0004 | 40.65 ± 2.46 | 0.1434 ± 0.0031 | Degraded |
| **CGTC** | 0% | 0.0980 ± 0.0005 | 221.09 ± 3.61 | 0.0371 ± 0.0020 | Stable |

## PointConv

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.1002 ± 0.0013 | 440.16 ± 17.80 | 0.0361 ± 0.0034 | Stable |
| Fixed PINN | 40% | 0.1211 ± 0.0010 | 36.03 ± 3.09 | 0.1469 ± 0.0054 | Degraded |
| Adaptive PINN | 20% | 0.1137 ± 0.0009 | 100.24 ± 4.10 | 0.0981 ± 0.0043 | Degraded |
| Uncertainty | Infeasible | 0.1440 ± 0.0007 | 0.51 ± 0.12 | 0.2394 ± 0.0373 | Collapsed |
| FAMO | Infeasible | 0.1460 ± 0.0003 | 0.00 ± 0.00 | 0.5847 ± 0.0024 | Collapsed |
| GradNorm | Infeasible | 0.1458 ± 0.0002 | 0.03 ± 0.02 | 0.5492 ± 0.0343 | Collapsed |
| PCGrad | 40% | 0.1296 ± 0.0009 | 8.52 ± 0.99 | 0.1779 ± 0.0056 | Degraded |
| CAGrad | 40% | 0.1218 ± 0.0004 | 34.05 ± 1.32 | 0.1528 ± 0.0064 | Degraded |
| GradAlign | 40% | 0.1209 ± 0.0008 | 36.55 ± 2.02 | 0.1456 ± 0.0045 | Degraded |
| ConFIG | 75% | 0.1416 ± 0.0003 | 0.14 ± 0.02 | 0.1731 ± 0.0040 | Degraded |
| DCGD | 40% | 0.1209 ± 0.0004 | 36.40 ± 1.79 | 0.1451 ± 0.0032 | Degraded |
| **CGTC** | 0% | 0.0993 ± 0.0013 | 293.63 ± 103.47 | 0.0436 ± 0.0115 | Stable |

## PointMLP

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.1109 ± 0.0015 | 426.48 ± 13.44 | 0.0513 ± 0.0039 | Degraded |
| Fixed PINN | 20% | 0.1309 ± 0.0010 | 23.80 ± 1.08 | 0.1730 ± 0.0054 | Degraded |
| Adaptive PINN | 20% | 0.1253 ± 0.0007 | 76.00 ± 1.33 | 0.1426 ± 0.0080 | Degraded |
| Uncertainty | Infeasible | 0.1471 ± 0.0005 | 0.66 ± 0.14 | 0.5313 ± 0.0871 | Collapsed |
| FAMO | Infeasible | 0.1502 ± 0.0049 | 0.00 ± 0.00 | 0.5941 ± 0.0083 | Collapsed |
| GradNorm | Infeasible | 0.1458 ± 0.0002 | 0.45 ± 0.08 | 0.5835 ± 0.0019 | Collapsed |
| PCGrad | 40% | 0.1372 ± 0.0027 | 3.88 ± 0.50 | 0.1885 ± 0.0097 | Degraded |
| CAGrad | 40% | 0.1344 ± 0.0016 | 15.67 ± 2.68 | 0.1864 ± 0.0071 | Degraded |
| GradAlign | 20% | 0.1306 ± 0.0008 | 23.94 ± 2.07 | 0.1794 ± 0.0110 | Degraded |
| ConFIG | Infeasible | 0.1432 ± 0.0007 | 0.21 ± 0.05 | 0.2132 ± 0.0353 | Collapsed |
| DCGD | 40% | 0.1417 ± 0.0004 | 3.94 ± 2.47 | 0.1727 ± 0.0128 | Degraded |
| **CGTC** | 0% | 0.1029 ± 0.0016 | 201.48 ± 3.90 | 0.0598 ± 0.0033 | Degraded |

## PointNeXt

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.0678 ± 0.0007 | 631.31 ± 5.66 | 0.0089 ± 0.0009 | Stable |
| Fixed PINN | 75% | 0.1033 ± 0.0005 | 78.76 ± 0.79 | 0.0809 ± 0.0035 | Degraded |
| Adaptive PINN | 40% | 0.0914 ± 0.0016 | 148.86 ± 11.64 | 0.0391 ± 0.0038 | Stable |
| Uncertainty | Infeasible | 0.1422 ± 0.0004 | 0.62 ± 0.13 | 0.1847 ± 0.0102 | Degraded |
| FAMO | Infeasible | 0.1479 ± 0.0024 | 0.00 ± 0.00 | 0.5925 ± 0.0078 | Collapsed |
| GradNorm | Infeasible | 0.1458 ± 0.0002 | 0.34 ± 0.11 | 0.5734 ± 0.0199 | Collapsed |
| PCGrad | 75% | 0.1033 ± 0.0017 | 63.17 ± 4.52 | 0.0804 ± 0.0076 | Degraded |
| CAGrad | 75% | 0.1031 ± 0.0009 | 79.33 ± 1.80 | 0.0792 ± 0.0037 | Degraded |
| GradAlign | 75% | 0.1034 ± 0.0003 | 78.67 ± 1.35 | 0.0765 ± 0.0041 | Degraded |
| ConFIG | Infeasible | 0.1413 ± 0.0002 | 0.22 ± 0.07 | 0.1600 ± 0.0016 | Degraded |
| DCGD | 75% | 0.1032 ± 0.0006 | 79.41 ± 1.23 | 0.0755 ± 0.0013 | Degraded |
| **CGTC** | 5% | 0.0699 ± 0.0007 | 527.35 ± 131.46 | 0.0111 ± 0.0035 | Stable |

## Point Transformer

| Method | Min ε | V-MAE | Lₚ⁹⁵ | JSD | Status |
|:---|---:|---:|---:|---:|:---|
| Supervised | 0% | 0.0727 ± 0.0009 | 624.40 ± 11.43 | 0.0105 ± 0.0017 | Stable |
| Fixed PINN | 75% | 0.1100 ± 0.0005 | 60.96 ± 2.97 | 0.1016 ± 0.0019 | Degraded |
| Adaptive PINN | 40% | 0.0956 ± 0.0007 | 152.79 ± 1.25 | 0.0468 ± 0.0022 | Stable |
| Uncertainty | 100% | 0.1424 ± 0.0005 | 0.65 ± 0.25 | 0.1881 ± 0.0152 | Degraded |
| FAMO | Infeasible | 0.1465 ± 0.0006 | 0.00 ± 0.00 | 0.5853 ± 0.0050 | Collapsed |
| GradNorm | Infeasible | 0.1458 ± 0.0002 | 0.31 ± 0.09 | 0.5728 ± 0.0269 | Collapsed |
| PCGrad | 75% | 0.1253 ± 0.0015 | 13.68 ± 2.11 | 0.1661 ± 0.0067 | Degraded |
| CAGrad | 75% | 0.1106 ± 0.0003 | 60.19 ± 1.57 | 0.1067 ± 0.0026 | Degraded |
| GradAlign | 75% | 0.1104 ± 0.0006 | 60.31 ± 2.65 | 0.1049 ± 0.0030 | Degraded |
| ConFIG | 100% | 0.1413 ± 0.0003 | 0.24 ± 0.07 | 0.1703 ± 0.0058 | Degraded |
| DCGD | 75% | 0.1099 ± 0.0012 | 61.98 ± 2.84 | 0.1056 ± 0.0060 | Degraded |
| **CGTC** | 3% | 0.0735 ± 0.0004 | 504.37 ± 126.73 | 0.0101 ± 0.0043 | Stable |

## DGCNN with a shared anchor

This follow-up uses three seeds, 2025, 2026 and 2027. Within each seed all 16 methods load the same validation-selected supervised weights, reset optimizer and method state, and train for 100 more epochs. Supervised continues on the labels alone. The results below are means ± sample standard deviations. Compare methods within this table because the training budget and initialization differ from the original experiment.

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

The [complete matched results](matched.md) include the four controlled PDEs and the separate cold-start comparisons. The [visualizations](gallery.md) show the additional vascular segments and backbones.
