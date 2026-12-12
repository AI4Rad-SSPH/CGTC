<p align="center">
  <img src="figures/gallery/exports/cover.png" width="100%" alt="CGTC · Constraint-Guided Training Control · AAAI 2027. Eight spatial profiles from one Burgers solution.">
</p>

<p align="center">
  <strong>Hierarchical Constraints and Feedback Cooling for Stabilizing Multi-Objective Co-Learning</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="figures/pde/README.md">Field atlas</a> &nbsp;·&nbsp;
  <a href="docs/controller.md">Controller</a> &nbsp;·&nbsp;
  <a href="docs/gallery.md">Vascular flows</a> &nbsp;·&nbsp;
  <a href="docs/experiments.md">Reproduce</a>
</p>

**A flat prediction can satisfy the Burgers equation and still miss the wave.** CGTC gives the supervised fit priority. It limits how far each physics gradient can oppose the supervised gradient, then adjusts the physics weight as training proceeds.

<p align="center">
<a href="docs/controlled-pdes.md#one-wave-four-settings">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (max-width: 660px)" srcset="figures/gallery/exports/wave_mobile.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/gallery/exports/wave.png">
    <source media="(max-width: 660px)" srcset="figures/gallery/exports/wave_mobile.gif">
    <img src="figures/gallery/exports/wave.gif" width="100%" alt="One Burgers case over physical time. PCGrad at the default scale predicts a nearly flat field. Reducing the scale to 0.001 restores the wave. CGTC also tracks the main peaks and troughs.">
  </picture>
</a>
</p>

The two PCGrad panels differ only in the physics loss multiplier. At ×0.001, PCGrad recovers the wave and has slightly lower error than CGTC on this case. Across all 100 test cases and three seeds, the mean MAEs are **0.0290** for PCGrad ×0.001 and **0.0273** for CGTC. Shading shows the gap from the reference at time *t*. Each case MAE covers the full trajectory.

[Still frame](figures/gallery/exports/wave.png) · [All 16 methods in motion](figures/pde/plots/burgers.gif) · [Three-seed results](docs/controlled-pdes.md#one-wave-four-settings) · [38-page PDF atlas](figures/pde/plots/atlas.pdf)

## Results

In the warm comparison, all 16 methods share one supervised DGCNN checkpoint per task and seed. We reset the optimizer and method state, then compare predictions after 100 more epochs. Each dot compares CGTC with supervised continuation for one seed. Bars average those three changes.

<p align="center">
  <a href="docs/matched.md">
    <picture>
      <source media="(max-width: 660px)" srcset="figures/gallery/exports/overview_mobile.png">
      <img width="100%" src="figures/gallery/exports/overview.png" alt="CGTC lowers the residual percentile on all five tasks. Mean MAE rises for Aneumo and reaction–diffusion and falls for the other three tasks.">
    </picture>
  </a>
</p>

[Five full results tables](docs/matched.md) · [Scores by seed](figures/gallery/data/matched.csv) · [Comparison protocol](docs/experiments.md#matched-comparisons)

**Vascular flow.** On Aneumo, CGTC reduced the 95th percentile of absolute divergence by **53.4%** while velocity MAE rose **11.9%**. Fixed PINN and PCGrad reduced divergence further at a higher cost in velocity error. Evaluation uses per-case target ranges, including test labels, so these numbers describe labeled reconstruction. [Warm and cold starts](docs/matched.md#cold-starts) · [All 16 methods](docs/matched.md#aneumo) · [Protocol](docs/experiments.md#aneumo)

**Controlled PDEs.** Across four equations and three seeds, CGTC lowered the residual percentile in **12 of 12** pairs. MAE fell in eight, with a maximum increase of 2.34%. FAMO improved both metrics in nine pairs. These four generated benchmarks are separate from PDEBench. [Compare error tolerances](docs/controlled-pdes.md#paired-results) · [All paired scores](figures/gallery/data/paired_pde.csv)

<details>
<summary><b>Inspect all methods across the four equations</b></summary>

[![Per-seed changes in prediction error and residuals across 15 physics methods relative to supervision](figures/gallery/exports/paired_pde.png)](docs/controlled-pdes.md#paired-results)

The 5% tolerance describes the observed MAE changes. The controller's projection budget applies to gradients. [Read the comparison rules](docs/controlled-pdes.md#paired-results).

</details>

<details>
<summary><b>See the paper’s flow predictions and original training diagnostics</b></summary>

The paper images use the original training protocol with different initializations across methods. The matched results above use shared supervised weights.

[![Velocity predictions and pointwise errors for PointNet++ and DGCNN](fig/comparison.png)](fig/comparison.png)

[![Stage 2 gradient cosines, admitted physics scale, PID damping, intervention rates and the V-MAE versus JSD trade-off](fig/diagnostics.png)](fig/diagnostics.png)

</details>

### Explore the fields

Compare two methods against the same reference, scrub through 64 time slices, or open the prediction and error maps for all methods. To run the [interactive atlas](figures/pde/README.md), download the repository, extract it and open `figures/pde/index.html` locally. The viewer works offline.

| Equation | Field maps | Synchronized playback |
|:---|:---|:---|
| Advection | [Predictions and errors](docs/controlled-pdes.md#advection-fields) | [Play 16 methods](figures/pde/plots/advection.gif) |
| Reaction–diffusion | [Predictions and errors](docs/controlled-pdes.md#reaction-diffusion-fields) | [Play 16 methods](figures/pde/plots/reaction_diffusion.gif) |
| Burgers | [Predictions and errors](docs/controlled-pdes.md#burgers-fields) | [Play 16 methods](figures/pde/plots/burgers.gif) |
| Allen–Cahn | [Predictions and errors](docs/controlled-pdes.md#allen-cahn-fields) | [Play 16 methods](figures/pde/plots/allen_cahn.gif) |

The [supplementary gallery](docs/gallery.md) covers [three vascular settings](docs/gallery.md#vascular-anatomy), [five additional backbones](docs/gallery.md#additional-backbones) and [three steady flows](docs/gallery.md#steady-flows). On ICA-stenosis, both models improved V-MAE and residuals but still received a **Degraded** distributional rating.

## Method

1. **Start from supervision.** Select the anchor by validation MAE. All matched methods receive the same weights for a given task and seed.
2. **Limit the physics gradient.** The [gradient guard](CGTC/core/guard.py) projects the opposing component and caps its norm before the optimizer step.
3. **Adjust the next weight.** A [PID controller](CGTC/core/pid.py) tracks the residual target. [Conflict feedback](CGTC/core/control.py) can damp the adjustment or reduce the weight and temporarily pause PID updates.

<details>
<summary><b>View the architecture and motivation figures</b></summary>

![A nearly constant prediction loses the structure of the ground-truth flow](fig/first.png)

![CGTC training loop and projection onto the permitted gradient region](fig/method.png)

</details>

**Where does control become too conservative?** On Burgers, severe conflict triggered backoff in 288 of 300 epochs across three seeds. Training continued, but the PID had only four chances to update. Disabling conflict events improved both mean errors in this experiment. The gradient constraint also leaves AdamW free to change the update direction.

[One update, step by step](docs/controller.md#one-batch) · [Controller timeline](docs/controller.md#recorded-actions) · [90 AdamW probes](docs/controller.md#what-adamw-actually-did) · [Burgers ablations](docs/controlled-pdes.md#when-conflict-persists)

## Quick start

With Python 3.10 or newer, run the following commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m CGTC.demo
```

The CPU demo generates two advection trajectories, uses all 4,096 labels from one and measures feedback on the other. It prints the gradient cosine, physics weight and controller action. Run `python -m pytest -q` to check the implementation.

<details>
<summary><b>Train a shared anchor and reproduce a Burgers comparison</b></summary>

```bash
python -m CGTC.pde.build_dataset --output data/pde
python -m CGTC.run --task burgers --seed 2025 --stage anchor
python -m CGTC.run --task burgers --seed 2025 --stage warm --method sup
python -m CGTC.run --task burgers --seed 2025 --stage warm --method cgtc
```

Full runs use batches of eight cases and 4,096 points per case. A CUDA GPU is recommended. The public runner caps anchor training at 250 epochs. Four reported anchors needed more time to reach validation early stopping. See [anchor duration](docs/experiments.md#anchor-duration).

</details>

[Experiment guide](docs/experiments.md) · [Methods and credits](docs/methods.md) · [Training code](CGTC/run.py) · [Tests](tests) · [Redraw the figures](figures/gallery/README.md)

---

**AAAI 2027** · *Constraint-Guided Training Control: Hierarchical Constraints and Feedback Cooling for Stabilizing Multi-Objective Co-Learning*
