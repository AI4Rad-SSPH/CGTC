# Supplementary flow experiments

[Home](../README.md) · [Vascular anatomy](#vascular-anatomy) · [Backbones](#additional-backbones) · [Steady flows](#steady-flows) · [Cost](#training-time) · [Sensitivity](#controller-sensitivity) · [Four controlled PDEs](controlled-pdes.md)

How often do error, physics and distributional stability move together? The supplement tests three additional vascular settings with two models, then varies the backbone on Aneumo. It also studies three canonical steady flows. These comparisons use the original supplementary protocols. The [matched DGCNN results](../README.md#results) use a separate shared-anchor protocol.

[![CGTC versus supervision across vascular settings and additional backbones. Colors distinguish favorable and unfavorable changes.](../figures/gallery/exports/transfer.png)](../figures/gallery/exports/transfer.svg)

**How to read the chart.** A negative V-MAE change means a smaller velocity error. A positive residual reduction means a smaller Lₚ⁹⁵. Each comparison uses the supervised baseline in that row. Status is the most frequent seed outcome under the paper’s joint JSD and M₀.₂ rule. It cannot be inferred from the changes in the two metrics alone.

[Relative changes from Tables 2 and 4](../figures/gallery/data/relative.csv) · [Detailed scores for all 12 methods](../figures/gallery/data/supplement.csv) · [Vector chart](../figures/gallery/exports/transfer.svg)

## Vascular anatomy

These comparisons use three seeds per setting. In each image the first two rows show the velocity field and error for PointNet++. The next two rows show the same views for DGCNN. The first column is the reference. The last is CGTC. Select any figure to open the full-resolution original.

### C1

[![C1 velocity fields and errors for PointNet++ and DGCNN](../fig/supplement/c1.png)](../fig/supplement/c1.png)

Both backbones had a **Stable** modal outcome. DGCNN reduced V-MAE by 1.6% and Lₚ⁹⁵ by 4.0%. PointNet++ reduced them by 4.5% and 5.4%.

### ICA-normal

[![ICA-normal velocity fields and errors for PointNet++ and DGCNN](../fig/supplement/ica-normal.png)](../fig/supplement/ica-normal.png)

The two models had the same 1.5% reduction in V-MAE. Their residuals moved in opposite directions. Lₚ⁹⁵ fell by 12.5% for DGCNN and rose by 4.9% for PointNet++.

### ICA-stenosis

[![ICA-stenosis velocity fields and errors for PointNet++ and DGCNN](../fig/supplement/ica-stenosis.png)](../fig/supplement/ica-stenosis.png)

DGCNN and PointNet++ reduced Lₚ⁹⁵ by 23.3% and 30.4%, respectively. Both also reduced V-MAE. Both still received a **Degraded** modal status.

## Additional backbones

[![Aneumo field predictions and errors across KPConv, PointConv, PointMLP, PointNeXt and Point Transformer](../fig/supplement/backbones.png)](../fig/supplement/backbones.png)

The figure shows one validation example. The five-seed summary below reports the distribution of outcomes across runs. PointMLP achieved the largest residual reduction and all five runs were classified as Degraded. PointNeXt and Point Transformer reduced the residual at a small cost in V-MAE.

| Aneumo backbone | V-MAE change | Lₚ⁹⁵ reduction | Stable | Degraded | Collapsed |
|:---|---:|---:|---:|---:|---:|
| KPConv | −0.5% | 31.4% | 5 | 0 | 0 |
| PointConv | −0.9% | 33.3% | 4 | 1 | 0 |
| PointMLP | −7.3% | 52.8% | 0 | 5 | 0 |
| PointNeXt | +3.1% | 16.5% | 5 | 0 | 0 |
| Point Transformer | +1.0% | 19.2% | 5 | 0 | 0 |

## Steady flows

Each entry below is a **selected-checkpoint estimate** from Table 11. Arrows run from supervision to CGTC. The upper row of each image shows normalized velocity and the lower row shows absolute error. The [time-dependent controlled PDEs](controlled-pdes.md) have a different dataset, metric scale and evaluation protocol.

| Flow | V-MAE | Lₚ⁹⁵ | JSD | CGTC status |
|:---|---:|---:|---:|---|
| Kovasznay | 0.1085 → 0.0912 | 0.5904 → 0.5227 | 0.0399 → 0.0282 | Stable |
| Plane Poiseuille | 0.0091 → 0.0090 | 0.0486 → 0.0485 | 0.0594 → 0.0540 | Degraded |
| Couette | 0.0060 → 0.0077 | 0.0410 → 0.0447 | 0.0156 → 0.0136 | Stable |

### Kovasznay

[![Kovasznay normalized velocity and absolute errors across methods](../fig/supplement/kovasznay.png)](../fig/supplement/kovasznay.png)

### Plane Poiseuille

[![Plane Poiseuille normalized velocity and absolute errors across methods](../fig/supplement/poiseuille.png)](../fig/supplement/poiseuille.png)

### Couette

[![Couette normalized velocity and absolute errors across methods](../fig/supplement/couette.png)](../fig/supplement/couette.png)

On Couette flow, JSD fell while V-MAE and Lₚ⁹⁵ both rose. The distributional status alone therefore gives an incomplete account of the prediction.

## Training time

[![Full training time in hours with standard deviations for two backbones and twelve methods](../figures/gallery/exports/cost.png)](../figures/gallery/exports/cost.svg)

The points show full-run wall time in hours. Bars show one standard deviation over five seeds. CGTC took 2.54 hours on DGCNN versus 1.90 for supervision, and 3.83 hours on PointNet++ versus 3.17 for supervision. These timings include the entire training run. They do not isolate the cost of a single controller update.

[Tables 8 and 9 in CSV](../figures/gallery/data/cost.csv) · [Vector chart](../figures/gallery/exports/cost.svg)

## Controller sensitivity

[![Validation error, unweighted physics statistic and selected epoch over 25 controller settings](../figures/gallery/exports/sensitivity.png)](../figures/gallery/exports/sensitivity.svg)

Each of the 25 settings uses five seeds. For each seed, the selected checkpoint minimizes validation V-MAE. The outline marks the supplement’s operating point at δ = 0.10 and τ = 0.18. The mean V-MAE is 0.0668, the raw validation physics statistic is 0.36 and the rounded mean selected epoch is 242.

The selected epoch shifts from 2–9 at δ ≤ 0.05 to 213–250 at δ ≥ 0.10. This is a validation sweep. The raw physics statistic differs from test Lₚ⁹⁵, and the extra divergence column in the CSV is the one-way KL divergence from prediction to reference.

[Table 10 in CSV](../figures/gallery/data/sensitivity.csv) · [Vector chart](../figures/gallery/exports/sensitivity.svg) · [Redraw the plots](../figures/gallery/README.md)
