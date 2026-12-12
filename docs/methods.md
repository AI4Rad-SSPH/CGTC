# Training methods

[Home](../README.md) · [Reproduction guide](experiments.md) · [Update rules](../CGTC/optmethod/engine.py) · [Defaults](../CGTC/optmethod/defaults.py)

The two objectives are supervised regression and a physics residual. The same [runner](../CGTC/run.py) passes them to each method on the same training folds. The implementations adapt the cited update rules to this setting. Scores from other datasets and architectures are outside the scope of this comparison.

## CGTC

[Worked gradient example](controller.md#one-batch) · [Feedback timeline](controller.md#recorded-actions) · [AdamW probes](controller.md#what-adamw-actually-did)

The [configuration](../CGTC/configs/cgtc.yaml) records the controller parameters. The runner sets the residual target to 0.18 for Aneumo and half the anchor residual MSE on controller A for each controlled PDE. Calibration uses the shared anchor even for the matched cold start.

| Component | Settings | Behavior |
|---|---|---|
| Physics proposal | Initial coefficient 0.001, range 0.0001 to 0.04, ramp 40 epochs | Scale the auxiliary gradient before intervention. |
| [Gradient guard](../CGTC/core/guard.py) | Degradation budget 0.10, norm ratio cap 4 | Project the proposed contribution onto the permitted half-space, then cap its norm. |
| [Log PID](../CGTC/core/pid.py) | Gains 0.06, 0.003, 0.015. EMA factor 0.30. Integral bounds ±5. Maximum log step 0.08. | Filter the log residual-to-target ratio and update the physics weight. |
| [Conflict feedback](../CGTC/core/control.py) | Cosine thresholds −0.10 and −0.35, ratio threshold 4, descent margin threshold −0.05 | Combine the normalized conflict indicators and take the larger of the current score and its EMA. |
| Event response | Damping from 0.25, backoff from 0.75 | Moderate conflict attenuates the PID update. Severe conflict multiplies the weight by 0.70 and freezes updates for the next three epochs. |

The two exponential moving averages smooth different signals. The PID filters its residual error. The event controller smooths the conflict score while retaining an immediate response to spikes. The gradient budget controls a local first-order quantity and should not be interpreted as a 10% bound on held-out MAE.

## Method identifiers

Choose one identifier with `--method`. The supervised reference counts as one of the 16 entries. The paper label GradAlign corresponds to `soap`.

| Identifier | Training rule | Implementation choice |
|---|---|---|
| `sup` | Supervised reference | Optimize regression alone. |
| `fixed` | Fixed PINN | Add 0.05 times the physics objective. |
| `adaptive` | Adaptive PINN | Start at 0.05. Compare mean training residual with the target and multiply by 1.08 or 0.97 outside tolerance. |
| `uncertainty` | [Uncertainty weighting](https://arxiv.org/abs/1705.07115) | Learn one log variance per regression objective. |
| `famo` | [FAMO](https://github.com/Cranial-XIX/FAMO) | Update task logits from the change in log losses after a model step. |
| `gradnorm` | [GradNorm](https://proceedings.mlr.press/v80/chen18a.html) | Match weighted gradient norms over the model parameters and renormalize task weights to sum to two. |
| `pcgrad` | [PCGrad](https://arxiv.org/abs/2001.06782) | Project conflicting gradients against the original peer gradients. |
| `cagrad` | [CAGrad](https://github.com/Cranial-XIX/CAGrad) | Solve the two-task dual with conflict aversion 0.5. |
| `soap` | [GradAlign using SOAP](https://github.com/nikhilvyas/SOAP) | Use the SOAP optimizer on supervision plus 0.05 times the residual. |
| `config` | [ConFIG](https://github.com/tum-pbs/ConFIG) | Use the inverse direction and projection length. |
| `dcgd` | [DCGD](https://github.com/youngsikhwang/Dual-Cone-Gradient-Descent) | Use the dual-cone center direction. |
| `nmt` | [No More Tuning](https://arxiv.org/abs/2412.12092) | Minimize physics loss under a bound set by the anchor’s training regression loss. |
| `du` | [Gradient similarity](https://arxiv.org/abs/1812.02224) | Accept the auxiliary gradient when the inner product is nonnegative. |
| `dpm` | [Dynamic Pulling Method](https://ojs.aaai.org/index.php/AAAI/article/view/16992) | Apply a residual bound, a three-branch correction and a dynamic pulling margin. |
| `pid_lagrangian` | [PID Lagrangian](https://proceedings.mlr.press/v119/stooke20a.html) | Use a nonnegative multiplier and one-sided derivative to enforce the residual bound. |
| `cgtc` | **Constraint-Guided Training Control** | Combine a supervised gradient budget with feedback on both residual and conflict. |

FAMO and NMT need losses after the parameter update. The [replay helper](../CGTC/experiments/runtime.py) reuses the same samples and stochastic masks while restoring the normal random state and model buffers. CGTC observes controller A. The adaptive baseline observes the training-epoch residual. The [constraint implementations](../CGTC/optmethod/constraints.py) define the multiplier and pulling updates.

## Credits

The bundled upstream implementations retain their MIT license notices. Local changes include packaging, import compatibility, whitespace and docstring cleanup. The [SOAP adapter](../CGTC/optmethod/soap.py) matches covariance buffers to the gradient dtype.

- [ConFIG license](../CGTC/optmethod/third_party/conflictfree/LICENSE)
- [DCGD license](../CGTC/optmethod/third_party/dcgd.LICENSE)
- [FAMO license](../CGTC/optmethod/third_party/famo.LICENSE)
- [SOAP license](../CGTC/optmethod/third_party/soap.LICENSE)
