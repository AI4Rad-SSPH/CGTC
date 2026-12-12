# Additional visualizations

The supplement covers three vascular segments, five additional backbones and three steady flows. The [four controlled PDEs](#controlled-pdes) come from the rebuttal experiments and use a shared supervised checkpoint for each equation and seed.

[Vascular anatomy](#vascular-anatomy) · [Additional backbones](#additional-backbones) · [Steady flows](#steady-flows) · [Controlled PDEs](#controlled-pdes)

![CGTC versus supervision across vascular settings and additional backbones. Colors distinguish favorable and unfavorable changes.](../figures/gallery/exports/transfer.png)

Each row compares CGTC with supervised training on the same backbone. Negative V-MAE changes and positive residual reductions indicate improvement. We assign the most frequent stability category across seeds using the paper’s joint JSD and M₀.₂ criterion.

The [Aneumo tables](backbones.md) compare all 12 methods on seven backbones. The [supplementary data](../figures/gallery/data/supplement.csv) also cover the additional anatomies and steady flows.

## Vascular anatomy

We used three seeds per setting. The first two rows show the predicted speed and error for PointNet++, followed by the same quantities for DGCNN. The first column gives the reference and the last shows CGTC.

### C1

![C1 velocity fields and errors for PointNet++ and DGCNN](../fig/supplement/c1.png)

The most frequent classification for both backbones was Stable. DGCNN reduced V-MAE by 1.6% and Lₚ⁹⁵ by 4.0%. PointNet++ reduced them by 4.5% and 5.4%.

### ICA-normal

![ICA-normal velocity fields and errors for PointNet++ and DGCNN](../fig/supplement/ica-normal.png)

The two models had the same 1.5% reduction in V-MAE. Their residuals moved in opposite directions. Lₚ⁹⁵ fell by 12.5% for DGCNN and rose by 4.9% for PointNet++.

### ICA-stenosis

![ICA-stenosis velocity fields and errors for PointNet++ and DGCNN](../fig/supplement/ica-stenosis.png)

CGTC reduced both velocity error and divergence on the stenosed segment. Lₚ⁹⁵ fell by 23.3% for DGCNN and 30.4% for PointNet++. For both backbones, the most frequent distributional classification was Degraded.

## Additional backbones

![Aneumo field predictions and errors across KPConv, PointConv, PointMLP, PointNeXt and Point Transformer](../fig/supplement/backbones.png)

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

![Kovasznay normalized velocity and absolute errors across methods](../fig/supplement/kovasznay.png)

### Plane Poiseuille

![Plane Poiseuille normalized velocity and absolute errors across methods](../fig/supplement/poiseuille.png)

### Couette

![Couette normalized velocity and absolute errors across methods](../fig/supplement/couette.png)

On Couette flow, JSD fell while V-MAE and Lₚ⁹⁵ both rose. The distributional status alone therefore gives an incomplete account of the prediction.

## Controlled PDEs

Each figure shows all 16 methods on the first held-out trajectory for its equation, case 400 with seed 2025. Every model trained for 100 epochs from the same supervised weights within that equation. The reference appears at the upper left. Each pair shows the predicted field on the left and absolute error on the right. Time runs vertically and space horizontally.

The displayed MAE is for one trajectory. The [three-seed results and ablations](controlled-pdes.md) cover all 100 test trajectories per equation. These four datasets were generated for this study.

### Advection

![Advection predictions and absolute errors for all sixteen methods](../figures/pde/plots/advection.png)

### Reaction–diffusion

![Reaction–diffusion predictions and absolute errors for all sixteen methods](../figures/pde/plots/reaction_diffusion.png)

### Burgers

![Burgers predictions and absolute errors for all sixteen methods](../figures/pde/plots/burgers.png)

### Allen–Cahn

![Allen–Cahn predictions and absolute errors for all sixteen methods](../figures/pde/plots/allen_cahn.png)

## Training time

![Full training time in hours with standard deviations for two backbones and twelve methods](../figures/gallery/exports/cost.png)

The points show full-run wall time in hours. Bars show one standard deviation over five seeds. CGTC took 2.54 hours on DGCNN versus 1.90 for supervision, and 3.83 hours on PointNet++ versus 3.17 for supervision. These timings include the entire training run. They do not isolate the cost of a single controller update.

## Controller sensitivity

![Validation error, unweighted physics statistic and selected epoch over 25 controller settings](../figures/gallery/exports/sensitivity.png)

Each of the 25 settings uses five seeds. For each seed, the selected checkpoint minimizes validation V-MAE. The outline marks the supplement’s operating point at δ = 0.10 and τ = 0.18. The mean V-MAE is 0.0668, the raw validation physics statistic is 0.36 and the rounded mean selected epoch is 242.

The selected epoch shifts from 2–9 at δ ≤ 0.05 to 213–250 at δ ≥ 0.10. This is a validation sweep. The raw physics statistic differs from test Lₚ⁹⁵, and the extra divergence column in the CSV is the one-way KL divergence from prediction to reference.

The [plotting scripts and source tables](../figures/gallery/README.md) reproduce the numerical figures in this supplement.
