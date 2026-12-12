# Four controlled PDEs

[Home](../README.md) · [Five full tables](matched.md) · [Paired results](#paired-results) · [Physics strength](#one-wave-four-settings) · [Field maps](#field-maps) · [All 16 methods](#method-comparison) · [Individual equations](#spatial-profiles) · [38-page PDF](../figures/pde/plots/atlas.pdf) · [Interactive viewer](../figures/pde/README.md)

How does a lower equation residual affect the field that DGCNN predicts? Across the four equations, CGTC reduced the 95th percentile of the absolute residual in **12 of 12** paired runs. Prediction MAE fell in **8 of 12**. All three reaction–diffusion runs traded a small increase in MAE for lower residuals.

[![Sixteen synchronized predictions against the same advection reference](../figures/pde/plots/advection.gif)](#field-maps)

The white curve shows the reference. Each dashed gold curve is a different method on the same trajectory. The animation steps through 64 stored solution times. All 16 models predict an entire field in one pass.

[Advection](#advection-fields) · [Reaction–diffusion](#reaction-diffusion-fields) · [Burgers](#burgers-fields) · [Allen–Cahn](#allen-cahn-fields) · [All cases](#all-test-cases) · [Additional experiments](#additional-burgers-experiments)

## Matched test results

Each equation has 500 independently generated trajectories. The [split protocol](experiments.md#controlled-pdes) sets aside 100 for testing and uses all 4,096 labels on every training trajectory. The four equations are custom controlled benchmarks, separate from the official PDEBench collection and from the [three steady flows](gallery.md#steady-flows) in the supplement.

For each equation and seed, the supervised continuation and CGTC start from the same validation-selected anchor. Both reset the optimizer. We compare the checkpoints saved after 100 additional epochs, even when training continued beyond this point. Entries are test means ± sample standard deviations over seeds 2025, 2026 and 2027.

| Equation | Supervised MAE | CGTC MAE | Supervised Lₚ⁹⁵ | CGTC Lₚ⁹⁵ |
|:---|---:|---:|---:|---:|
| [Advection](#advection) | 0.0474 ± 0.0006 | 0.0445 ± 0.0010 | 3.2366 ± 0.0630 | 2.5301 ± 0.0159 |
| [Reaction–diffusion](#reaction-diffusion) | 0.0265 ± 0.0023 | 0.0269 ± 0.0025 | 1.3013 ± 0.0790 | 0.9882 ± 0.0336 |
| [Burgers](#burgers) | 0.0280 ± 0.0080 | 0.0273 ± 0.0093 | 3.0488 ± 0.1639 | 2.0695 ± 0.0172 |
| [Allen–Cahn](#allen-cahn) | 0.0252 ± 0.0022 | 0.0225 ± 0.0030 | 1.1390 ± 0.0405 | 0.8443 ± 0.0975 |

MAE measures the normalized scalar field. Lₚ⁹⁵ uses the [equation residual](../CGTC/experiments/operators.py) after restoring the solution scale. Each relative change below is computed against supervision for the same seed, then averaged over the three pairs. Rounding the means above before division can give a different percentage.

| Equation | MAE change | Lₚ⁹⁵ change | Seeds with lower MAE | Seeds with lower Lₚ⁹⁵ |
|:---|---:|---:|---:|---:|
| Advection | −6.1% | −21.8% | 3/3 | 3/3 |
| Reaction–diffusion | +1.4% | −24.0% | 0/3 | 3/3 |
| Burgers | −3.5% | −32.0% | 2/3 | 3/3 |
| Allen–Cahn | −10.9% | −26.0% | 3/3 | 3/3 |

[Per-seed scores](../figures/gallery/data/matched.csv) · [Paired changes including Aneumo](../figures/gallery/exports/paired.svg) · [Anchor durations](experiments.md#anchor-duration)

## Paired results

The reference for each point is supervised continuation on the same equation and seed. All 16 methods start from identical weights within that pair and reset optimizer and method state. Each score uses the 100 test cases at epoch 100. The four tasks reuse their respective test cases across the three seeds.

[![Per-seed MAE changes and residual reductions across 15 methods against supervision](../figures/gallery/exports/paired_pde.png)](../figures/gallery/exports/paired_pde.svg)

For each pair, compute the percentage change in MAE as 100 × (method MAE / supervised MAE − 1). A pair counts if this change is at most the stated tolerance and Lₚ⁹⁵ is strictly lower. The residual drop is 100 × (1 − method Lₚ⁹⁵ / supervised Lₚ⁹⁵). The figure gives the median of those 12 drops, including pairs outside the MAE tolerance.

**How much does the tolerance matter?** Each number below counts qualifying pairs out of 12. The tolerances describe the archived results after training. They are separate from the controller's directional budget and the distributional criteria used on Aneumo.

| Method | 0% | 2% | 5% | 10% | 20% |
|:---|---:|---:|---:|---:|---:|
| FAMO | 9 | 9 | 9 | 10 | 11 |
| ConFIG | 5 | 6 | 7 | 8 | 9 |
| DCGD | 8 | 8 | 9 | 9 | 9 |
| **CGTC** | **8** | **10** | **12** | **12** | **12** |

FAMO had more simultaneous improvements at zero tolerance. DCGD had a median residual drop of 51.5% compared with 23.2% for CGTC. The largest MAE increase for DCGD was 31.52% on reaction–diffusion, while the largest increase for CGTC was 2.34%. These are observed extremes over 12 comparisons. The available seeds give limited evidence about future runs.

[All 180 paired results at five tolerances](../figures/gallery/data/paired_pde.csv) · [Full method table](#method-comparison) · [Controller analysis](controller.md)

## One wave, four settings

[![The same Burgers test case under supervision, two PCGrad physics scales and CGTC](../figures/gallery/exports/burgers_profiles.gif)](../figures/gallery/exports/burgers_profiles.svg)

A constant field makes the derivatives in the Burgers residual vanish. The labels still penalize a flat prediction. The network receives the initial profile as input, but its predictions at time zero can deviate from that profile. All four panels use seed 2025, case 400 and the same epoch. The clock shows physical time. Each displayed MAE covers all 4,096 points in the example.

The middle two panels hold the PCGrad rule fixed and change the multiplier applied to the physics loss before computing the task gradients. The default run is nearly flat at the very first solution time. Across all 64 frames of this example its spatial standard deviation stays below 0.7% of the reference value. The smaller multiplier recovers much of the shape. In this example the PCGrad error falls from 0.0924 to 0.0291. The effect varies by seed, as the test results below show.

| Burgers setting | MAE 2025 | MAE 2026 | MAE 2027 | Mean MAE | Mean Lₚ⁹⁵ |
|:---|---:|---:|---:|---:|---:|
| Supervised | 0.0372 | 0.0230 | 0.0238 | 0.0280 | 3.0488 |
| PCGrad ×1 | 0.1144 | 0.0565 | 0.0525 | 0.0745 | 0.5979 |
| PCGrad ×0.001 | 0.0355 | 0.0260 | 0.0256 | 0.0290 | 1.5234 |
| **CGTC** | **0.0380** | **0.0223** | **0.0215** | **0.0273** | **2.0695** |

The ×0.001 row comes from the separate Burgers strength sweep. The default comparison above keeps ×1. Neither row establishes an optimal setting. In the original campaign, the sweep multiplier was applied before the optimization engine. The public training command exposes the default settings. The [atlas](../figures/pde/README.md) can replay the recorded sweep without training.

## Field maps

Every comparison below uses the first test trajectory, case 400, seed 2025 and the matched checkpoint at epoch 100. The small field at the upper left is the reference. Every method shows a **prediction on the left** and an **absolute error on the right**. Its number is the MAE of this example. The horizontal axis is space and the vertical axis is solution time. The entire set uses one color scale for fields and one for errors.

### Advection fields

[![Advection predictions and absolute errors for all sixteen methods](../figures/pde/plots/advection.png)](../figures/pde/plots/advection.png)

[Play all 16 methods](../figures/pde/plots/advection.gif) · [PNG](../figures/pde/plots/advection.png) · [SVG](../figures/pde/plots/advection.svg)

### Reaction-diffusion fields

[![Reaction–diffusion predictions and absolute errors for all sixteen methods](../figures/pde/plots/reaction_diffusion.png)](../figures/pde/plots/reaction_diffusion.png)

[Play all 16 methods](../figures/pde/plots/reaction_diffusion.gif) · [PNG](../figures/pde/plots/reaction_diffusion.png) · [SVG](../figures/pde/plots/reaction_diffusion.svg)

### Burgers fields

[![Burgers predictions and absolute errors for all sixteen methods](../figures/pde/plots/burgers.png)](../figures/pde/plots/burgers.png)

[Play all 16 methods](../figures/pde/plots/burgers.gif) · [PNG](../figures/pde/plots/burgers.png) · [SVG](../figures/pde/plots/burgers.svg)

### Allen-Cahn fields

[![Allen–Cahn predictions and absolute errors for all sixteen methods](../figures/pde/plots/allen_cahn.png)](../figures/pde/plots/allen_cahn.png)

[Play all 16 methods](../figures/pde/plots/allen_cahn.gif) · [PNG](../figures/pde/plots/allen_cahn.png) · [SVG](../figures/pde/plots/allen_cahn.svg)

## All test cases

![Normalized MAE for all 100 individual test cases per equation and all sixteen methods](../figures/pde/plots/all_cases.png)

Each cell is the mean normalized MAE for one test ID across seeds 2025, 2026 and 2027. Within each panel, columns retain the same case order for every method. A square-root color scale makes differences at low MAE visible. The colorbar is labeled in MAE units.

[All 19,200 case scores](../figures/pde/data/case-mae.csv) · [SVG](../figures/pde/plots/all_cases.svg) · [Validation and stop epochs](../figures/pde/data/anchors.csv)

## Additional Burgers experiments

The [38-page atlas](../figures/pde/plots/atlas.pdf) covers the same fixed example across all three seeds. Pages 3–14 show the four main comparisons. Pages 15–38 show cold starts, feedback controls, ablations, sensitivity, strength sweeps, fourth-order time differences and extended training. The [offline viewer](../figures/pde/README.md) provides the same experiments for the first, middle and last test positions. It also lets you switch between the fixed budget, validation-best and final epochs where available.

[Every recorded test score](../figures/pde/data/metrics.csv) · [Run counts and settings](../figures/pde/README.md#coverage)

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

[Editable SVG](../figures/gallery/exports/methods.svg) · [Method definitions](methods.md) · [Warm starts and available cold starts](../figures/gallery/data/matched.csv)

## Spatial profiles

The following close-ups focus on supervised continuation and CGTC. They use tighter color limits than the 16-method comparisons.

![Four evolving normalized profiles, showing the reference in white, supervision in dashed orange and CGTC in teal](../figures/gallery/exports/evolution.gif)

The animation follows 64 evaluation times for the first test case of each equation at seed 2025. Each model predicts the full space–time field in one pass. Playback moves through the predicted field in physical time. Training epochs do not appear in the animation.

![Across four equations, the first three columns show the reference, supervised and CGTC fields. The last two show absolute pointwise errors.](../figures/gallery/exports/fields.png)

Space increases to the right over the periodic domain [−1, 1). Time increases upwards from 0 to 1. The three field columns share a normalized scale from 0 to 1. Both error columns use absolute differences from the reference on a common scale from 0 to 0.22. The rightmost panels measure prediction error, which is distinct from the differential equation residual.

[Editable SVG](../figures/gallery/exports/fields.svg) · [Sampled trajectories](../figures/gallery/data/trajectories.csv) · [Animation](../figures/gallery/exports/evolution.gif)

The next four figures use the same fixed examples as the animation. The lower row compares solutions at time indices 21 and 42 and plots mean absolute error over all 64 spatial locations at each time. The footer reports MAE for that one trajectory. A single example can differ from the test average.

### Advection

![Advection space–time fields, absolute errors, two spatial profiles and MAE over time](../figures/gallery/exports/advection.png)

The peaks travel across the periodic domain. In this example CGTC has a higher case MAE, 0.0427 versus 0.0414, even though its test MAE is lower for all three seeds. [SVG](../figures/gallery/exports/advection.svg)

### Reaction-diffusion

![Reaction–diffusion fields and error curves as the signal decays](../figures/gallery/exports/reaction_diffusion.png)

The amplitude decays with time. Here the CGTC prediction has slightly lower MAE near the end of the trajectory. Across the complete test set, supervised continuation has lower MAE for each seed. [SVG](../figures/gallery/exports/reaction_diffusion.svg)

### Burgers

![Burgers fields and error curves with the supervised and controlled solutions](../figures/gallery/exports/burgers.png)

CGTC gives a lower average error on this trajectory while retaining a localized error near the initial time. Across seeds, Burgers shows the largest mean relative decrease in Lₚ⁹⁵ of the four equations. [SVG](../figures/gallery/exports/burgers.svg)

### Allen-Cahn

![Allen–Cahn fields and spatial profiles showing the changing interfaces](../figures/gallery/exports/allen_cahn.png)

The largest errors cluster near the transition regions. The case MAEs differ by only 0.0002. The three-seed average shows a larger change, with MAE falling from 0.0252 to 0.0225. [SVG](../figures/gallery/exports/allen_cahn.svg)

[Back to the results](#matched-test-results) · [Build the datasets](experiments.md#controlled-pdes) · [Redraw these figures](../figures/gallery/README.md)
