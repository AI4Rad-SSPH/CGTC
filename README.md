<p align="center">
  <img src="fig/header.png" width="100%" alt="CGTC · Constraint-Guided Training Control · AAAI 2027. A simulated Burgers field is shown on the right.">
</p>

<p align="center">
  <strong>Hierarchical Constraints and Feedback Cooling for Stabilizing Multi-Objective Co-Learning</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="docs/experiments.md">Reproduction guide</a> &nbsp;·&nbsp;
  <a href="docs/controlled-pdes.md">Four controlled PDEs</a> &nbsp;·&nbsp;
  <a href="docs/gallery.md">Supplementary results</a>
</p>

**How much physics can a supervised model safely absorb?** A flow predictor can make its divergence small by predicting an almost constant velocity field. The residual improves while the model loses the flow pattern it was trained to recover.

CGTC gives supervised prediction priority. It limits the direction and magnitude of the physics gradient at each step, then adjusts its weight using residual and conflict feedback. This lets us measure what a reduction in the physics residual costs in prediction error.

[![The reference field and two predictions evolve at 64 time steps for advection, reaction–diffusion, Burgers and Allen–Cahn](figures/gallery/exports/evolution.gif)](docs/controlled-pdes.md)

**Explore the results** · [16-method field maps](docs/controlled-pdes.md#field-maps) · [38-page PDF](figures/pde/plots/atlas.pdf) · [Interactive viewer](figures/pde/README.md) · [Vascular anatomy](docs/gallery.md#vascular-anatomy) · [Five backbones](docs/gallery.md#additional-backbones) · [Steady flows](docs/gallery.md#steady-flows)

## Quick start

Run these commands from the repository root with Python 3.10 or newer. The CPU demo generates two advection trajectories locally. No external dataset, checkpoint or account is needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m CGTC.demo
```

The demo takes one supervised step and three controlled steps with a small DGCNN. It uses all **4,096** labels on one trajectory and measures feedback on the other. Look for the gradient cosine, physics coefficient and controller action in the output. The demo tests the update rule, not convergence.

| Start here | What you can do |
|:---|:---|
| [Run a matched comparison](docs/experiments.md#matched-comparisons) | Train a shared anchor, then compare warm and cold starts. |
| [Generate the four PDEs](docs/experiments.md#controlled-pdes) | Build and validate 2,000 independent cases with 8,192,000 labeled points. |
| [Use local flow data](docs/experiments.md#aneumo) | Check the input format, case splits and normalization protocol. |
| [Compare 16 training methods](docs/methods.md) | Inspect the update rules, reference implementations and task-specific settings. |

## Method

![CGTC training loop and the projection of a proposed physics gradient into the permitted region](fig/method.png)

1. **Establish a supervised reference.** For each task and seed, select one checkpoint by validation error. Warm-start methods share its weights and reset all optimizer, scheduler and method state.
2. **Control the gradient.** The [gradient guard](CGTC/core/guard.py) projects a conflicting physics contribution to the permitted boundary and caps its norm relative to supervision.
3. **Respond to conflict.** A [log-domain PID controller](CGTC/core/pid.py) tracks a residual target. The [feedback loop](CGTC/core/control.py) can damp the next adjustment or reduce the coefficient and pause updates.

The budget applies to the gradient before the optimizer step. It does not bound test MAE or guarantee stability over an entire training trajectory.

<details>
<summary><b>Why residuals alone can be misleading</b></summary>

![A nearly constant predicted field can lose the structure of the ground-truth flow](fig/first.png)

</details>

## Results

The tables below report **three-seed means from the paper** under matched DGCNN training budgets. Each point compares CGTC with supervised continuation from the same checkpoint. The chart shows changes relative to supervision, averaged over seed pairs. Compare residual magnitudes within each benchmark.

[![Paired changes in prediction error and residuals for Aneumo and four controlled PDEs. The residual fell on all five benchmarks.](figures/gallery/exports/paired.png)](figures/gallery/data/matched.csv)

### Aneumo · vascular flow prediction

For each seed, all warm-start scores use the checkpoint exactly 100 epochs after the shared supervised anchor. V-MAE measures velocity error, Lₚ⁹⁵ is the 95th percentile of absolute physical divergence, and JSD measures the discrepancy between speed distributions. Lower is better for each metric.

| Method | Warm V-MAE | Warm Lₚ⁹⁵ | Warm JSD | Cold V-MAE | Cold Lₚ⁹⁵ | Cold JSD |
|:---|---:|---:|---:|---:|---:|---:|
| Supervised | 0.0676 | 547.34 | 0.0118 | 0.0676 | 546.48 | 0.0122 |
| Fixed PINN | 0.0960 | 90.31 | 0.0729 | 0.0980 | 77.23 | 0.0694 |
| PCGrad | 0.1282 | 1.82 | 0.1898 | 0.1357 | 2.28 | 0.1770 |
| **CGTC** | **0.0756** | **254.79** | **0.0234** | **0.0769** | **235.74** | **0.0240** |

From the shared anchor, CGTC reduced Lₚ⁹⁵ by **53.4%** relative to supervised continuation, with an **11.9%** increase in V-MAE. Fixed PINN and PCGrad reached lower residuals at higher velocity error and JSD.

> The paper uses per-case min–max scaling with sampled target ranges, including on the test set. These results describe labeled reconstruction. See [evaluation assumptions](docs/experiments.md#aneumo) before interpreting them as inference on unseen, unlabeled cases.

<details>
<summary><b>Flow predictions and errors across two backbones</b></summary>

![Speed and pointwise errors for PointNet++ and DGCNN across methods](fig/comparison.png)

The paper’s qualitative figure comes from the original five-seed protocol, which used different initializations across methods. The table above reports the separate matched-budget comparison.

</details>

<details>
<summary><b>Gradient diagnostics, PID intervention and the V-MAE–JSD trade-off</b></summary>

[![Stage 2 gradient cosines and physics scaling, supervised and physics losses, intervention rates across methods, and V-MAE versus JSD](fig/diagnostics.png)](fig/diagnostics.png)

Panels A and B track gradient conflict, the admitted physics scale and the effect of PID damping over 250 epochs. Panel C compares negative cosine and intervention rates across methods. Panel D plots V-MAE against JSD. Pink crosses mark JSD values above 0.30, and the inset separates methods with similar errors.

</details>

### Controlled PDEs · scalar field prediction

Each equation has 400 development cases and 100 held-out cases. DGCNN predicts the entire 64 × 64 space–time field from the initial condition and equation parameters.

| Equation | Supervised MAE | CGTC MAE | Supervised Lₚ⁹⁵ | CGTC Lₚ⁹⁵ | Residual reduction |
|:---|---:|---:|---:|---:|---:|
| Advection | 0.0474 | 0.0445 | 3.2366 | 2.5301 | 21.8% |
| Reaction–diffusion | 0.0265 | 0.0269 | 1.3013 | 0.9882 | 24.0% |
| Burgers | 0.0280 | 0.0273 | 3.0488 | 2.0695 | 32.0% |
| Allen–Cahn | 0.0252 | 0.0225 | 1.1390 | 0.8443 | 26.0% |

CGTC reduced the residual tail on all four equations. Reaction–diffusion illustrates the trade-off with a small increase in MAE. These are locally generated controlled problems, separate from the official PDEBench datasets.

[![Advection predictions and absolute errors for all 16 methods on the same trajectory](figures/pde/plots/advection.png)](docs/controlled-pdes.md#field-maps)

**All 16 methods** · [Advection](docs/controlled-pdes.md#advection-fields) · [Reaction–diffusion](docs/controlled-pdes.md#reaction-diffusion-fields) · [Burgers](docs/controlled-pdes.md#burgers-fields) · [Allen–Cahn](docs/controlled-pdes.md#allen-cahn-fields)

Each method has a predicted field on the left and absolute error on the right. The overview animation and the 16-method panels use case 400 and seed 2025. The [full PDF](figures/pde/plots/atlas.pdf) covers all three seeds and the additional Burgers experiments. The [interactive atlas](figures/pde/README.md) supports synchronized playback, alternate checkpoints and case selection.

[All 100 test cases](figures/pde/plots/all_cases.png) · [Test scores](figures/pde/data/metrics.csv) · [Training controls and ablations](docs/controlled-pdes.md#additional-burgers-experiments)

### Supplementary results

Does the trade-off change with anatomy or backbone? The supplement compares three additional vascular settings and five more backbones under its own training protocol. On ICA-stenosis, both models reduced V-MAE and the residual, yet both received a **Degraded** distributional status.

[![Changes in V-MAE, residual reduction and distributional status across eleven settings from the supplement](figures/gallery/exports/transfer.png)](docs/gallery.md)

[View the original flow comparisons](docs/gallery.md) · [Training time](docs/gallery.md#training-time) · [Controller sensitivity](docs/gallery.md#controller-sensitivity) · [Redraw the plots](figures/gallery/README.md)

## Reproduce a run

```bash
python -m CGTC.pde.build_dataset --output data/pde
python -m CGTC.run --task burgers --seed 2025 --stage anchor
python -m CGTC.run --task burgers --seed 2025 --stage warm --method sup
python -m CGTC.run --task burgers --seed 2025 --stage warm --method cgtc
```

The released runner caps anchor training at 250 epochs. Four reported anchors required longer training. See [anchor duration](docs/experiments.md#anchor-duration) before trying to reproduce the full matrix.

Full runs use batch size 8 and dynamic neighborhoods over 4,096 points. A CUDA GPU is recommended. For a quick installation check, run `python -m pytest -q`.

[Training entry point](CGTC/run.py) · [Optimization engine](CGTC/optmethod/engine.py) · [Residual operators](CGTC/experiments/operators.py) · [Tests](tests) · [Third-party credits](docs/methods.md#credits)

---

**Paper** · *Constraint-Guided Training Control: Hierarchical Constraints and Feedback Cooling for Stabilizing Multi-Objective Co-Learning* · AAAI 2027
