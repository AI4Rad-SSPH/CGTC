![CGTC · Constraint-Guided Training Control · AAAI 2027](figures/gallery/exports/cover.png)

<h1 align="center"><strong>Constraint-Guided Training Control:<br>Hierarchical Constraints and Feedback Cooling<br>for Stabilizing Multi-Objective Co-Learning</strong></h1>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce) and (max-width: 660px)" srcset="figures/gallery/exports/wave8_mobile.png">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/gallery/exports/wave8.png">
    <source media="(max-width: 660px)" srcset="figures/gallery/exports/wave8_mobile.gif">
    <img width="100%" src="figures/gallery/exports/wave8.gif" alt="Burgers case 400. Reference and predicted waves over time for Supervised, Fixed PINN, FAMO, PCGrad ×0.01, ConFIG, DCGD, PID Lagrangian and CGTC.">
  </picture>
</p>

*Eight methods start from the same DGCNN checkpoint and train for 100 more epochs. PCGrad uses a physics loss multiplier of ×0.01 from the strength sweep. Each MAE covers all 64 time points of case 400, seed 2025.*

## Method

A constant velocity field has zero divergence, yet it can erase the flow patterns in the labeled data.<br>
Starting from supervised weights, CGTC limits both the opposing component and the norm of the physics gradient.<br>
A PID controller adjusts the physics weight each epoch. Severe conflict lowers the weight and pauses PID updates.

![CGTC training procedure, gradient projection, magnitude constraint and feedback controller](fig/method.png)

## Training diagnostics

The DGCNN trace shows what happens when the two objectives pull in opposite directions.<br>
**a.** The gradient cosine stays negative for much of Stage 2 as CGTC limits the physics contribution.<br>
**b.** The raw physics loss remains large even when its weighted contribution falls below the supervised error.<br>
**c.** The bars distinguish how often gradients conflict from how often the controller intervenes.<br>
**d.** The lower left identifies predictions with both low velocity error and a speed distribution close to the reference.

![Original DGCNN diagnostics with the gradient cosine, physics scale, loss traces, intervention rates and V-MAE versus JSD](fig/diagnostics.png)

## Flow prediction on Aneumo

In the original five-seed DGCNN comparison, CGTC reduced the 95th percentile of absolute divergence from **560.37 to 229.67**. The cost was an increase in V-MAE from **0.0611 to 0.0732**. The figure shows predicted speed and pointwise error for PointNet++ and DGCNN.

![Full Aneumo comparison of reference flow, speed predictions and absolute errors across methods on PointNet++ and DGCNN](fig/comparison.png)

<p align="center">
  <a href="docs/gallery.md"><strong>More visualizations</strong></a> &nbsp; · &nbsp; <a href="docs/backbones.md"><strong>Results by backbone</strong></a>
</p>

## Quick start

Run these commands from the repository root with Python 3.10 or later. The CPU demo generates a small advection problem and trains CGTC on it.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m CGTC.demo
```

### Prepare data

Generate and validate the four controlled PDE datasets. Each equation has 400 development trajectories and 100 test trajectories, with 4,096 labeled points per trajectory.

```bash
python -m CGTC.pde.build_dataset --output data/pde
python -m CGTC.pde.validate_dataset data/pde
```

For Aneumo, supply your own de-identified point clouds in `data/dataset/aneumo/train/` and `data/dataset/aneumo/test/`. Use numeric `.txt` filenames with at least 4,097 numeric rows in `x y z p u v w` order. The [Aneumo protocol](docs/experiments.md#aneumo) explains sampling and the use of labeled per-case ranges at test time.

### Train

Train one supervised anchor for each task and seed. The warm runs share its selected weights and reset the optimizer, scheduler and method state. We recommend a CUDA GPU for full DGCNN runs.

```bash
python -m CGTC.run --task burgers --seed 2025 --stage anchor
python -m CGTC.run --task burgers --seed 2025 --stage warm --method sup
python -m CGTC.run --task burgers --seed 2025 --stage warm --method cgtc
```

The optional cold start uses random weights and matches the anchor duration plus 100 epochs.

```bash
python -m CGTC.run --task burgers --seed 2025 --stage cold --method cgtc
```

The anchor must meet the validation stopping rule after at least 50 epochs. The public runner stops at 250 epochs. Four reported anchors needed longer. See the [reproduction guide](docs/experiments.md) for those runs and the [controller guide](docs/controller.md) for the update rules.

### Test

Each warm or cold run saves `common.pt` and records the checkpoint in `selection.json` before evaluating the held-out test set. The anchor uses validation data only for selection. Read the test metrics from the completed run.

```bash
python -m json.tool runs/burgers/seed2025/warm/cgtc/summary.json
```

Use `test.u_mae` for a scalar PDE, `test.v_mae` for Aneumo and `test.physics_p95` for the residual percentile. To check the implementation locally, run `python -m pytest -q`.

## Citation

Provisional BibTeX entry, pending the official proceedings record.

```bibtex
@inproceedings{zeng2027cgtc,
  title     = {Constraint-Guided Training Control: Hierarchical Constraints and
               Feedback Cooling for Stabilizing Multi-Objective Co-Learning},
  author    = {Zeng, Yao and Li, Zhuo and Wang, Mengfei and Sun, Qiang and
               Du, Shangbo and Zhang, Ruipeng and Li, Yuehua},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

![CGTC has been accepted to the AAAI 2027 Main Technical Track!](figures/gallery/exports/accepted.png)
