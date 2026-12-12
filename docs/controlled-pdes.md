# Four controlled PDEs

We compared CGTC with supervised continuation on four equations. The 95th percentile of the absolute residual fell in all 12 paired runs. Prediction MAE fell in eight. All three reaction–diffusion runs had slightly higher MAE under CGTC.

## Matched test results

Each equation has 500 independently generated trajectories. The [split protocol](experiments.md#controlled-pdes) sets aside 100 for testing and uses all 4,096 labels on every training trajectory. The four equations are custom controlled benchmarks, separate from the official PDEBench collection and from the [three steady flows](gallery.md#steady-flows) in the supplement.

For each equation and seed, the supervised continuation and CGTC start from the same validation-selected anchor. Both reset the optimizer. We compare the checkpoints saved after 100 additional epochs, even when training continued beyond this point. Entries are test means ± sample standard deviations over seeds 2025, 2026 and 2027.

| Equation | Supervised MAE | CGTC MAE | Supervised Lₚ⁹⁵ | CGTC Lₚ⁹⁵ |
|:---|---:|---:|---:|---:|
| Advection | 0.0474 ± 0.0006 | 0.0445 ± 0.0010 | 3.2366 ± 0.0630 | 2.5301 ± 0.0159 |
| Reaction–diffusion | 0.0265 ± 0.0023 | 0.0269 ± 0.0025 | 1.3013 ± 0.0790 | 0.9882 ± 0.0336 |
| Burgers | 0.0280 ± 0.0080 | 0.0273 ± 0.0093 | 3.0488 ± 0.1639 | 2.0695 ± 0.0172 |
| Allen–Cahn | 0.0252 ± 0.0022 | 0.0225 ± 0.0030 | 1.1390 ± 0.0405 | 0.8443 ± 0.0975 |

MAE measures the normalized scalar field. Lₚ⁹⁵ uses the [equation residual](../CGTC/experiments/operators.py) after restoring the solution scale. Each relative change below is computed against supervision for the same seed, then averaged over the three pairs. Rounding the means above before division can give a different percentage.

| Equation | MAE change | Lₚ⁹⁵ change | Seeds with lower MAE | Seeds with lower Lₚ⁹⁵ |
|:---|---:|---:|---:|---:|
| Advection | −6.1% | −21.8% | 3/3 | 3/3 |
| Reaction–diffusion | +1.4% | −24.0% | 0/3 | 3/3 |
| Burgers | −3.5% | −32.0% | 2/3 | 3/3 |
| Allen–Cahn | −10.9% | −26.0% | 3/3 | 3/3 |

The [full results](matched.md) include all 16 methods and the matched cold starts on Burgers and Aneumo.

## Paired results

Each point compares one method with supervised continuation on the same equation and seed. All 16 methods started from identical weights. The 100 test cases for each equation stayed fixed across seeds.

![Per-seed MAE changes and residual reductions across 15 methods against supervision](../figures/gallery/exports/paired_pde.png)

For each pair, compute the percentage change in MAE as 100 × (method MAE / supervised MAE − 1). A pair counts if this change is at most the stated tolerance and Lₚ⁹⁵ is strictly lower. The residual drop is 100 × (1 − method Lₚ⁹⁵ / supervised Lₚ⁹⁵). The figure gives the median of those 12 drops, including pairs outside the MAE tolerance.

The table counts the qualifying pairs out of 12 at each MAE tolerance. We applied these tolerances after training. They are independent of the controller’s gradient budget and the distributional criteria used on Aneumo.

| Method | 0% | 2% | 5% | 10% | 20% |
|:---|---:|---:|---:|---:|---:|
| FAMO | 9 | 9 | 9 | 10 | 11 |
| ConFIG | 5 | 6 | 7 | 8 | 9 |
| DCGD | 8 | 8 | 9 | 9 | 9 |
| **CGTC** | **8** | **10** | **12** | **12** | **12** |

FAMO had more simultaneous improvements at zero tolerance. DCGD had a median residual drop of 51.5% compared with 23.2% for CGTC. The largest MAE increase for DCGD was 31.52% on reaction–diffusion, while the largest increase for CGTC was 2.34%. These are observed extremes over 12 comparisons. The available seeds give limited evidence about future runs.

The [paired scores](../figures/gallery/data/paired_pde.csv) cover all 15 physics methods and all five tolerances.

## One wave, four settings

![Burgers profiles for supervised continuation, two PCGrad loss scales and CGTC](../figures/gallery/exports/wave.gif)

A constant field makes the derivatives in the Burgers residual vanish. The labels still penalize a flat prediction. The network receives the initial profile as input, but its predictions at time zero can deviate from that profile. All four panels use seed 2025, case 400 and the same epoch. The animation follows physical time. Each MAE covers all 4,096 points in the example.

The middle two panels hold the PCGrad rule fixed and change the multiplier applied to the physics loss before computing the task gradients. The default run is nearly flat at the very first solution time. Across all 64 frames of this example its spatial standard deviation stays below 0.7% of the reference value. The smaller multiplier recovers much of the shape. In this example the PCGrad error falls from 0.0924 to 0.0291. The effect varies by seed, as the test results below show.

| Burgers setting | MAE 2025 | MAE 2026 | MAE 2027 | Mean MAE | Mean Lₚ⁹⁵ |
|:---|---:|---:|---:|---:|---:|
| Supervised | 0.0372 | 0.0230 | 0.0238 | 0.0280 | 3.0488 |
| PCGrad ×1 | 0.1144 | 0.0565 | 0.0525 | 0.0745 | 0.5979 |
| PCGrad ×0.01 | 0.0330 | 0.0318 | 0.0370 | 0.0340 | 1.3875 |
| PCGrad ×0.001 | 0.0355 | 0.0260 | 0.0256 | 0.0290 | 1.5234 |
| **CGTC** | **0.0380** | **0.0223** | **0.0215** | **0.0273** | **2.0695** |

The main tables and public training command use ×1. The homepage animation uses ×0.01, which gives an MAE of 0.0275 on case 400 with seed 2025. Both ×0.01 and ×0.001 come from a separate sweep that scaled the physics loss before computing task gradients. The table reports averages over the full test set.

## Field maps

Every comparison below uses the first test trajectory, case 400, seed 2025 and the matched checkpoint at epoch 100. The small field at the upper left is the reference. Every method shows a **prediction on the left** and an **absolute error on the right**. Its number is the MAE of this example. The horizontal axis is space and the vertical axis is solution time. The entire set uses one color scale for fields and one for errors.

### Advection fields

![Advection predictions and absolute errors for all sixteen methods](../figures/pde/plots/advection.png)

### Reaction-diffusion fields

![Reaction–diffusion predictions and absolute errors for all sixteen methods](../figures/pde/plots/reaction_diffusion.png)

### Burgers fields

![Burgers predictions and absolute errors for all sixteen methods](../figures/pde/plots/burgers.png)

### Allen-Cahn fields

![Allen–Cahn predictions and absolute errors for all sixteen methods](../figures/pde/plots/allen_cahn.png)

## All test cases

![Normalized MAE for all 100 individual test cases per equation and all sixteen methods](../figures/pde/plots/all_cases.png)

Each cell is the mean normalized MAE for one test ID across seeds 2025, 2026 and 2027. Within each panel, columns retain the same case order for every method. A square-root color scale makes differences at low MAE visible. The colorbar is labeled in MAE units.

The [case-level results](../figures/pde/data/case-mae.csv) contain 19,200 scores before averaging over seeds.

## Additional Burgers experiments

The [PDF atlas](../figures/pde/plots/atlas.pdf) shows the same example across all three seeds. Pages 3–14 cover the main comparisons. Pages 15–38 cover cold starts, feedback controls, ablations, sensitivity, strength sweeps, fourth-order time differences and extended training. The score files distinguish matched, validation-best and final checkpoints.

### When conflict persists

The [action timeline](controller.md#recorded-actions) shows frequent backoff on Burgers. The base weight reached its floor in 278 of 300 epochs across seeds. At the same budget, removing the event logic while retaining the gradient guard and PID improved both mean errors in this particular experiment.

| Burgers variant | Mean MAE | Mean Lₚ⁹⁵ |
|:---|---:|---:|
| Guard only | 0.0286 | 1.6256 |
| No conflict events | 0.0251 | 1.9201 |
| **CGTC** | **0.0273** | **2.0695** |

These results illustrate the cost of conservative control on one equation. The [recorded checkpoints](../figures/pde/data/metrics.csv) include all 11 component variants under group B1. The default run appears in group A1.

## Method comparison

![Mean test MAE and residual percentile for sixteen methods on advection, reaction–diffusion, Burgers and Allen–Cahn](../figures/gallery/exports/methods.png)

Each column has its own logarithmic color scale. Darker cells indicate smaller values. Compare both columns for a given equation. On Burgers, for example, Fixed PINN reaches Lₚ⁹⁵ of 0.1965 at MAE 0.1067. CGTC reaches 2.0695 at MAE 0.0273, close to the supervised MAE of 0.0280.

The [method definitions](methods.md) describe how each method uses the two objectives.

## Spatial profiles

The following close-ups focus on supervised continuation and CGTC. They use tighter color limits than the 16-method comparisons.

![Four evolving normalized profiles, showing the reference in white, supervision in dashed orange and CGTC in teal](../figures/gallery/exports/evolution.gif)

For each equation, the animation follows the first test trajectory at seed 2025 through 64 physical time points. The network predicts the entire field in one pass.

![Across four equations, the first three columns show the reference, supervised and CGTC fields. The last two show absolute pointwise errors.](../figures/gallery/exports/fields.png)

Space increases to the right over the periodic domain [−1, 1). Time increases upwards from 0 to 1. The three field columns share a normalized scale from 0 to 1. Both error columns use absolute differences from the reference on a common scale from 0 to 0.22. The rightmost panels measure prediction error, which is distinct from the differential equation residual.

In the four examples below, the lower panels show spatial profiles at time indices 21 and 42 and the mean absolute error over all 64 spatial locations at each time. The MAE below each figure is for one trajectory.

### Advection

![Advection space–time fields, absolute errors, two spatial profiles and MAE over time](../figures/gallery/exports/advection.png)

The peaks travel across the periodic domain. In this example CGTC has a higher case MAE, 0.0427 versus 0.0414, even though its test MAE is lower for all three seeds.

### Reaction-diffusion

![Reaction–diffusion fields and error curves as the signal decays](../figures/gallery/exports/reaction_diffusion.png)

The amplitude decays with time. Here the CGTC prediction has slightly lower MAE near the end of the trajectory. Across the complete test set, supervised continuation has lower MAE for each seed.

### Burgers

![Burgers fields and error curves with the supervised and controlled solutions](../figures/gallery/exports/burgers.png)

CGTC gives a lower average error on this trajectory while retaining a localized error near the initial time. Across seeds, Burgers shows the largest mean relative decrease in Lₚ⁹⁵ of the four equations.

### Allen-Cahn

![Allen–Cahn fields and spatial profiles showing the changing interfaces](../figures/gallery/exports/allen_cahn.png)

The largest errors cluster near the transition regions. The case MAEs differ by only 0.0002. The three-seed average shows a larger change, with MAE falling from 0.0252 to 0.0225.
