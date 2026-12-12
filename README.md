![CGTC · Constraint-Guided Training Control · AAAI 2027](figures/gallery/exports/cover.png)

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (max-width: 660px)" srcset="figures/gallery/exports/wave_mobile.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/gallery/exports/wave.png">
    <source media="(max-width: 660px)" srcset="figures/gallery/exports/wave_mobile.gif">
    <img width="100%" src="figures/gallery/exports/wave.gif" alt="Burgers case 400 over physical time. The reference wave is compared with supervised training, PCGrad at two physics loss scales and CGTC.">
  </picture>
</p>

<p align="center"><strong>Hierarchical Constraints and Feedback Cooling for Stabilizing Multi-Objective Co-Learning</strong></p>

In vascular flow prediction, a network can reduce divergence simply by predicting nearly uniform velocities. We developed CGTC to introduce a physics loss while preserving the spatial variation learned from labeled data.

Starting from a supervised checkpoint, CGTC limits how strongly the physics gradient can oppose the supervised gradient. It then caps the norm of the corrected physics gradient. A PID controller adjusts the physics weight between epochs. Strong conflict reduces the weight and pauses PID updates while training continues.

![CGTC training procedure and the geometric effect of the gradient constraint](fig/method.png)

The [controller](docs/controller.md) acts before AdamW applies momentum and adaptive scaling, so the actual update can differ from the constrained gradient.

## Results

We selected one supervised DGCNN checkpoint per task and seed by validation MAE. All 16 methods trained for another 100 epochs from the same weights with fresh optimizer and method states. The supervised baseline continued training on labels alone. Values are test means over three seeds.

### Aneumo

| Method | V-MAE | Lₚ⁹⁵ | JSD |
|:---|---:|---:|---:|
| Supervised | 0.0676 | 547.34 | 0.0118 |
| Fixed PINN | 0.0960 | 90.31 | 0.0729 |
| PCGrad | 0.1282 | 1.82 | 0.1898 |
| PID Lagrangian | 0.0824 | 178.80 | 0.0355 |
| **CGTC** | 0.0756 | 254.79 | 0.0234 |

Compared with supervised continuation, CGTC reduced the 95th percentile of absolute divergence by 53.4% while velocity MAE rose by 11.9%. We averaged the relative changes across the three seeds. Fixed PINN and PCGrad achieved lower divergence at the cost of higher V-MAE and JSD.

V-MAE measures normalized velocity error. JSD compares the predicted and reference speed distributions. We used the labeled velocity range of each case for normalization, including at test time.

![Predicted speed and pointwise error on Aneumo for PointNet++ and DGCNN](fig/comparison.png)

*The figure is from the original paper, where methods used different initializations. The table above reports the shared-initialization experiment.*

### Controlled PDEs

We generated 500 trajectories per equation and held out 100 for testing. Each trajectory contains 4,096 labeled points on a 64 × 64 grid. MAE measures error in the normalized field. We compute Lₚ⁹⁵ from the absolute equation residual in the original units. Arrows show the change from supervised continuation to CGTC.

| Equation | MAE | Lₚ⁹⁵ |
|:---|---:|---:|
| Advection | 0.0474 → 0.0445 | 3.2366 → 2.5301 |
| Reaction–diffusion | 0.0265 → 0.0269 | 1.3013 → 0.9882 |
| Burgers | 0.0280 → 0.0273 | 3.0488 → 2.0695 |
| Allen–Cahn | 0.0252 → 0.0225 | 1.1390 → 0.8443 |

CGTC reduced Lₚ⁹⁵ in all 12 paired runs. MAE fell in eight and rose by at most 2.34% in the other four. On Burgers, the physics weight ended 278 of 300 epochs at its lower bound. Disabling the conflict response improved both MAE and Lₚ⁹⁵ on this equation.

In the Burgers example at the top of the page, PCGrad recovered most of the wave when we reduced the physics loss multiplier from 1 to 0.001. The animation follows case 400 from seed 2025 through 64 time points. Each MAE covers the full trajectory.

We report all 16 methods, standard deviations and cold starts in the [full tables](docs/matched.md). Additional experiments cover [PDE ablations and field maps](docs/controlled-pdes.md) and [other vascular segments, backbones and steady flows](docs/gallery.md).

## Quick start

Run the PyTorch example from the repository root with Python 3.10 or later. It generates its own advection data and runs on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m CGTC.demo
```

To compare CGTC with supervised continuation on Burgers, generate the data once and train a shared anchor. Full runs use batches of eight cases and 4,096 points per case. We recommend a CUDA GPU.

```bash
python -m CGTC.pde.build_dataset --output data/pde
python -m CGTC.run --task burgers --seed 2025 --stage anchor
python -m CGTC.run --task burgers --seed 2025 --stage warm --method sup
python -m CGTC.run --task burgers --seed 2025 --stage warm --method cgtc
```

The public runner stops anchor training at 250 epochs. Four reported anchors needed longer to meet the validation stopping rule. The [reproduction guide](docs/experiments.md) describes those runs, the data splits and the commands for the full comparison.

To compare individual predictions offline, open `figures/pde/index.html` in a browser.
