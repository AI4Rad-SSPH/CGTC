# CGTC implementation

Within a batch, CGTC limits the contribution of the physics gradient. Between epochs, it adjusts the weight of the physics loss using the measured residual and the degree of gradient conflict. We use the [default configuration](../CGTC/configs/cgtc.yaml) throughout the examples below.

## Motivation

![Gradient conflict and an example of a nearly uniform velocity prediction](../fig/first.png)

A constant velocity field has zero divergence. The supervised loss penalizes its deviation from the reference velocities even when the continuity residual is small.

## One batch

Let $s$ be the supervised gradient. The proposed physics input is $p = r_t \lambda_t \nabla L_p$ with a linear ramp $r_t = \min(1,t/40)$ starting at epoch 1. The [guard](../CGTC/core/guard.py) first corrects the component that opposes supervision, then limits the length of the corrected vector. For a supervised gradient above the numerical floor the two operations are

$$
v = p + \frac{[-\delta\lVert s\rVert^2 - \langle s,p\rangle]_+}{\lVert s\rVert^2}s,
\qquad
u = v\min\left(1,\frac{\rho_{\max}\lVert s\rVert}{\max(\lVert v\rVert,\varepsilon)}\right).
$$

With $\delta=0.10$ and $\rho_{\max}=4$, the admitted component can consume at most 10% of the first-order supervised descent along $s$ and its norm is capped at four times the supervised norm. The implementation floors norms at $10^{-12}$ to protect division. The [engine](../CGTC/optmethod/engine.py) writes $s+u$, clips the combined norm at 1 and calls AdamW.

**Worked example.** Take $s=(1,0)$ and $p=(-3,8)$. Projection changes the first coordinate to −0.1 while keeping the second at 8. The cap gives $u$ approximately $(-0.05,4.00)$. The merged vector is approximately $(0.95,4.00)$ before total clipping. The 10% budget applies here, in gradient space. It gives no numerical bound on test MAE.

## One epoch

The [training loop](../CGTC/run.py) averages three statistics over the training batches and sends them to the [feedback controller](../CGTC/core/control.py). Cosine and relative magnitude describe the proposal. The descent margin describes the admitted physics input. The controller takes the largest violation score after clipping each to [0, 1].

| Statistic | Violation starts | Score reaches 1 |
|:---|---:|---:|
| Mean gradient cosine | Below −0.10 | −0.35 |
| Mean proposed norm divided by supervised norm | Above 4 | 8 |
| Mean admitted inner product divided by squared supervised norm | Below −0.05 | −0.10 |

The score grows linearly between the two thresholds. The larger of the current score and its exponential moving average determines the action. Both moving averages in CGTC use weight 0.30 on the current observation. One tracks conflict, the other filters the log residual error.

| Effective conflict score $h$ | Action | Effect on the base weight |
|:---|:---|:---|
| $h<0.25$ | Pass | Apply the clipped PID proposal when eligible. |
| $0.25\le h<0.75$ | Attenuate | Multiply the clipped proposal by $1-0.8h$ when eligible. |
| $h\ge0.75$ | Freeze and back off | Multiply the base weight by 0.70 down to its floor, reset PID state and block PID updates for the current epoch and the next three. |

A new severe event can trigger another backoff and extend recovery. A pass or attenuation event during recovery leaves the weight unchanged. Network updates continue, and the guard still controls each batch. The conflict EMA survives a backoff. The residual EMA is reinitialized from the current observation and continues to track error while the integral is held.

The [PID](../CGTC/core/pid.py) compares the unweighted residual MSE on controller A with a target of 0.18 on Aneumo or half the anchor's controller MSE on each controlled PDE. The code floors the two arguments of the log ratio at $10^{-12}$. The initial base weight is 0.001, bounded between 0.0001 and 0.04. The proportional, integral and derivative gains are 0.06, 0.003 and 0.015. The integral is limited to [−5, 5]. The log increment is clipped to ±0.08 before event scaling. The derivative uses the error at the last eligible PID update.

## Training diagnostics

![Gradient conflict, physics contribution, intervention rates and the V-MAE versus JSD trade-off](../fig/diagnostics.png)

The original DGCNN experiment tracked gradient conflict and the physics contribution over 250 epochs. Panels C and D compare intervention rates and the relation between velocity error and the speed distribution. The shared-initialization experiment below uses a separate training budget.

## Recorded actions

![Actions in each of 100 epochs for five tasks and three seeds. Burgers triggers repeated backoff while Allen–Cahn allows frequent PID updates.](../figures/gallery/exports/feedback.png)

Each row starts from its supervised anchor. The right column counts epochs in which a PID proposal was applied, including attenuated proposals. The colors identify the selected action. A pass inside a recovery window leaves the PID paused. The stored lambda is the base weight at the end of that epoch. Its effective value for a batch also depends on the ramp and guard.

**Burgers is a limiting case.** Of 300 epoch observations across three seeds, 272 reached the severe threshold on the current score alone. The conflict EMA pushed 16 more over the threshold. Eight epochs remained in recovery, leaving four eligible PID updates. The base weight ended 278 epochs at its lower bound. The PID had little opportunity to raise the base weight on this task. Disabling conflict events gave a lower mean MAE and a lower residual percentile on Burgers at this budget. See the [component comparison](controlled-pdes.md#additional-burgers-experiments).

The [epoch records](../figures/gallery/data/feedback.csv) cover the first 100 epochs after initialization for each task and seed.

## What AdamW actually did

We took checkpoints from epochs 1, 25, 50, 75 and 100, with three batches at each checkpoint and three seeds per task. Each probe restored the model and optimizer, performed one additional update and measured supervised loss on the same batch with the same random masks. These diagnostic steps left the original training trajectories unchanged.

| Task | Probes | Guard constraints met | Updates against supervised descent | Same-batch loss increased |
|:---|---:|---:|---:|---:|
| Aneumo | 45 | 45 | 0 | 0 |
| Burgers | 45 | 45 | 7 | 9 |

The guard check allows $10^{-6}$ for floating-point rounding. The fourth column counts positive inner products between the supervised gradient and the actual parameter displacement. The last column measures the finite change in supervised loss. AdamW uses momentum, adaptive scaling and weight decay. Its displacement can differ from the direction that the guard supplied. These observations explain why we report empirical prediction errors alongside the local gradient constraint.

The [90 probe records](../figures/gallery/data/adamw.csv) include the supervised loss before and after each update.
