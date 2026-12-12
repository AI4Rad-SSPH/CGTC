<p align="center">
  <img src="fig/header.png" width="100%" alt="CGTC · Constraint-Guided Training Control · AAAI 2027. A simulated Burgers field is shown on the right.">
</p>

<p align="center">
  <strong>Hierarchical Constraints and Feedback Cooling for Stabilizing Multi-Objective Co-Learning</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="docs/controller.md">Inside CGTC</a> &nbsp;·&nbsp;
  <a href="docs/controlled-pdes.md">16 methods</a> &nbsp;·&nbsp;
  <a href="docs/gallery.md">Flow gallery</a> &nbsp;·&nbsp;
  <a href="docs/experiments.md">Reproduce</a> &nbsp;·&nbsp;
  <a href="figures/pde/plots/atlas.pdf">PDF atlas</a>
</p>

**How much physics can a model learn without losing the field it predicts?** A constant solution can satisfy the Burgers equation while missing the entire wave. CGTC gives supervised prediction priority. It projects and caps each physics contribution, then uses feedback to adjust its weight over time.

[![Four synchronized Burgers profiles. At the default physics scale PCGrad is nearly flat. A lower scale restores much of the wave. CGTC retains the main peaks and troughs.](figures/gallery/exports/burgers_profiles.gif)](docs/controlled-pdes.md#one-wave-four-settings)

The dashed curves follow the same test case through physical time. The two PCGrad panels change only the physics loss multiplier. At ×0.001, PCGrad recovers the wave and has slightly lower error than CGTC on this case. [Still frame](figures/gallery/exports/burgers_profiles.png) · [All 16 predictions](figures/pde/plots/burgers.gif) · [Three-seed comparison](docs/controlled-pdes.md#one-wave-four-settings)

## What the four PDEs show

Across four equations and three seeds, **CGTC lowered the residual percentile in 12 of 12 comparisons** against supervised continuation. MAE fell in eight. The largest increase was **2.34%**. Other methods often reduced the residual further.

[![All 15 physics methods compared with the same supervised continuation for each equation and seed. CGTC stays within a 5 percent MAE increase in all 12 pairs.](figures/gallery/exports/paired_pde.png)](docs/controlled-pdes.md#paired-results)

The 5% tolerance is a descriptive choice for this figure. At zero tolerance, FAMO improved both metrics in 9 pairs and CGTC in 8. These comparisons use the default settings at epoch 100. The training controller has a separate gradient budget.

[Other tolerances](docs/controlled-pdes.md#paired-results) · [Every paired score](figures/gallery/data/paired_pde.csv) · [Interactive atlas](figures/pde/README.md) · [Controller actions](docs/controller.md#recorded-actions) · [Aneumo and PDE results](#results)

## Quick start

Run these commands from the repository root with Python 3.10 or newer. The CPU demo generates two advection trajectories locally. No external dataset, checkpoint or account is needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m CGTC.demo
```

The demo takes one supervised step and three controlled steps with a small DGCNN. It uses all **4,096** labels on one trajectory and measures feedback on the other. Look for the gradient cosine, physics coefficient and controller action in the output. The demo checks the update rule. Full experiments use the training commands below.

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

The budget applies to the gradient before the optimizer step. AdamW can change its direction. [Follow one update](docs/controller.md#one-batch) · [Inspect the 90 AdamW probes](docs/controller.md#what-adamw-actually-did) · [Run the controller tests](tests/test_cgtc_controller.py)

<details>
<summary><b>When does the controller back off?</b></summary>

[![Epoch-level controller actions for all five tasks and three seeds](figures/gallery/exports/feedback.png)](docs/controller.md#recorded-actions)

On Burgers, the controller triggered backoff in 288 of 300 epochs across the three seeds. Network training continued while the PID paused. [Read the event rules and limitations](docs/controller.md#one-epoch).

</details>

<details>
<summary><b>Why residuals alone can be misleading</b></summary>

![A nearly constant predicted field can lose the structure of the ground-truth flow](fig/first.png)

</details>

## Results

The tables report three-seed means under matched DGCNN training budgets. The chart averages changes relative to supervision across seed pairs. Each benchmark has its own residual units.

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

[![Evolving reference, supervised and CGTC profiles for the four equations](figures/gallery/exports/evolution.gif)](docs/controlled-pdes.md#spatial-profiles)

**All 16 methods** · [Advection](docs/controlled-pdes.md#advection-fields) · [Reaction–diffusion](docs/controlled-pdes.md#reaction-diffusion-fields) · [Burgers](docs/controlled-pdes.md#burgers-fields) · [Allen–Cahn](docs/controlled-pdes.md#allen-cahn-fields)

The animation and the 16-method panels use case 400 and seed 2025. The [full PDF](figures/pde/plots/atlas.pdf) covers all three seeds and the additional Burgers experiments. The [interactive atlas](figures/pde/README.md) supports synchronized playback, alternate checkpoints and case selection.

[All 100 test cases](figures/pde/plots/all_cases.png) · [Test scores](figures/pde/data/metrics.csv) · [Training controls and ablations](docs/controlled-pdes.md#additional-burgers-experiments)

### Supplementary results

Does the trade-off change with anatomy or backbone? The supplement compares three additional vascular settings and five more backbones under its own training protocol. On ICA-stenosis, both models reduced V-MAE and the residual, yet both received a **Degraded** distributional status.

[![Changes in V-MAE, residual reduction and distributional status across eleven settings from the supplement](figures/gallery/exports/transfer.png)](docs/gallery.md)

[Vascular anatomy](docs/gallery.md#vascular-anatomy) · [Five backbones](docs/gallery.md#additional-backbones) · [Steady flows](docs/gallery.md#steady-flows) · [Training time](docs/gallery.md#training-time) · [Controller sensitivity](docs/gallery.md#controller-sensitivity) · [Redraw the plots](figures/gallery/README.md)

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
