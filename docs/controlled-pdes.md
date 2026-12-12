# Four controlled PDEs

[Home](../README.md) · [Field maps](#field-maps) · [All 16 methods](#method-comparison) · [Individual equations](#spatial-profiles) · [38-page PDF](../figures/pde/plots/atlas.pdf) · [Interactive viewer](../figures/pde/README.md)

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
