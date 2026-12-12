"""One model-update interface for Aneumo and conditional PDE experiments.

Algorithms own weighting/gradient rules; callers own data masks, observation
sources, schedules and optimizer-step budgets. No test data is accessed here.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import torch

from .constraints import DPM, NMT, PIDLagrangian
from .defaults import DEFAULTS
from .gradients import (
    assign_gradient,
    cagrad,
    config_direction,
    dcgd,
    du_gate,
    pcgrad,
    task_gradients,
)

METHODS = {
    "sup": "supervised objective only",
    "fixed": "fixed weighted sum",
    "adaptive": "submission residual-target adaptive weight",
    "uncertainty": "homoscedastic regression uncertainty weighting",
    "famo": "official FAMO with post-update loss observation",
    "gradnorm": "GradNorm task-weight gradient descent and normalization",
    "pcgrad": "PCGrad with original peer gradients",
    "cagrad": "two-task CAGrad dual objective",
    "soap": "official SOAP optimizer on the sum of objectives",
    "config": "ConFIG with inverse direction and projection length",
    "dcgd": "DCGD-center",
    "cgtc": "gradient projection, norm cap, log-PID and conflict feedback",
    "nmt": "NMT primary constraint and rescaled secondary objective",
    "du": "Du Algorithm1 binary gradient gate",
    "dpm": "DPM Eqs5–9",
    "pid_lagrangian": "Stooke Algorithms1–2 transferred to residual constraint",
}
ALIASES = {
    "sup_only": "sup",
    "sup_anchor": "sup",
    "sup_continue": "sup",
    "fixed_pinn": "fixed",
    "adaptive_pinn": "adaptive",
    "uncertainty_weight": "uncertainty",
    "gradalign": "soap",
    "cgtc_control": "cgtc",
    "du_gcs": "du",
}


class OptimizationEngine:
    """Execute a named algorithm and serialize all of its dynamic state.

    ``primary`` is supervised regression; ``auxiliary`` is the training PDE residual objective. A closure
    must recompute those same objectives on the SAME samples after the model
    update for FAMO/NMT. It must not draw a new batch or update BN statistics.
    """

    def __init__(self, parameters, method, lr=1e-4, weight_decay=0.0, options=None):
        self.parameters = [p for p in parameters if p.requires_grad]
        if not self.parameters:
            raise ValueError("no trainable model parameters")
        self.method = ALIASES.get(method, method)
        if self.method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose {sorted(METHODS)}")
        self.options = copy.deepcopy(DEFAULTS[self.method])
        for key, value in (options or {}).items():
            if key == "soap":
                self.options["soap"].update(copy.deepcopy(value))
            else:
                self.options[key] = copy.deepcopy(value)
        self.device = self.parameters[0].device
        self.dtype = self.parameters[0].dtype
        self.generator = torch.Generator().manual_seed(
            int(self.options.get("seed", 2025))
        )
        self.weight = float(
            self.options.get("weight", 1.0 if self.method == "soap" else 0.05)
        )
        self.iteration = 0
        self.last_info = {}
        self.initial_losses = None
        self.loss_weights = None
        self.extra_optimizer = None
        self.constraint = None
        self.pid = None
        self.feedback = None
        self.guard = None
        self.frozen_until = 0
        self.cgtc_cfg = None
        self.last_guard = {}
        self.last_control = {}
        self.pending_cost = None
        optimizer_parameters = self.parameters
        if self.method == "uncertainty":
            self.loss_weights = torch.nn.Parameter(
                torch.zeros(2, device=self.device, dtype=self.dtype)
            )
            optimizer_parameters = [
                {"params": self.parameters},
                {"params": [self.loss_weights], "weight_decay": 0.0},
            ]
        if self.method == "soap":
            from .soap import SOAP

            self.optimizer = SOAP(
                optimizer_parameters,
                lr=lr,
                weight_decay=weight_decay,
                **self.options.get("soap", {}),
            )
        else:
            self.optimizer = torch.optim.AdamW(
                optimizer_parameters, lr=lr, weight_decay=weight_decay
            )
        if self.method == "gradnorm":
            self.loss_weights = torch.nn.Parameter(
                torch.ones(2, device=self.device, dtype=self.dtype)
            )
            self.extra_optimizer = torch.optim.SGD(
                [self.loss_weights], lr=float(self.options.get("weight_lr", 0.025))
            )
        if self.method == "famo":
            from .third_party.famo import FAMO

            self.famo = FAMO(
                2,
                self.device,
                gamma=float(self.options.get("gamma", 0.01)),
                w_lr=float(self.options.get("weight_lr", 0.025)),
                max_norm=float(self.options.get("famo_max_norm", 1.0)),
            )
        if self.method == "nmt":
            if "reference_loss" not in self.options:
                raise ValueError(
                    "NMT requires the shared anchor reference_loss on the declared training objective"
                )
            self.constraint = NMT(
                float(self.options["reference_loss"]),
                dual_lr=float(self.options.get("dual_lr", 0.01)),
                multiplier=float(self.options.get("multiplier", 1.0)),
                project_dual=bool(self.options.get("project_dual", False)),
            )
        elif self.method == "dpm":
            self.constraint = DPM(
                epsilon=float(self.options.get("epsilon", 0.01)),
                delta=float(self.options.get("pull_delta", 0.001)),
                inflation=float(self.options.get("inflation", 1.001)),
            )
        elif self.method == "pid_lagrangian":
            self.constraint = PIDLagrangian(
                bound=float(self.options.get("bound", 0.01)),
                kp=float(self.options.get("kp", 0.1)),
                ki=float(self.options.get("ki", 0.01)),
                kd=float(self.options.get("kd", 0.01)),
            )
        elif self.method == "cgtc":
            self._init_cgtc()

    def _init_cgtc(self):
        from ..core.config import load_config, set_cfg
        from ..core.control import CGTCFeedbackController
        from ..core.guard import GradientGuard
        from ..core.pid import LogPIDController

        cfg = load_config(
            Path(__file__).resolve().parents[1] / "configs/cgtc.yaml"
        )
        for name, value in self.options.get("cgtc_overrides", {}).items():
            set_cfg(cfg, name, value)
        self.cgtc_cfg = cfg
        self.pid = LogPIDController(
            **{
                name: getattr(cfg.control, name)
                for name in [
                    "target",
                    "lambda_init",
                    "lambda_min",
                    "lambda_max",
                    "kp",
                    "ki",
                    "kd",
                    "ema_alpha",
                    "integral_min",
                    "integral_max",
                    "update_every",
                    "eps",
                    "max_delta_log",
                ]
            }
        )
        self.feedback = CGTCFeedbackController.from_cfg(cfg, method="cgtc_control")
        self.guard = GradientGuard(
            enabled=bool(cfg.guard.enabled),
            **{
                name: getattr(cfg.guard, name)
                for name in [
                    "cos_freeze",
                    "cos_scale",
                    "scale_min",
                    "ratio_max",
                    "eps",
                    "gradient_mode",
                    "degradation_budget",
                ]
            },
        )

    def _gradnorm(self, losses, gradients):
        if self.initial_losses is None:
            self.initial_losses = losses.detach().clamp_min(1e-12)
        weights = self.loss_weights.detach().clone()
        ratios = losses.detach().clamp_min(1e-12) / self.initial_losses
        ratios = ratios / ratios.mean()
        norms = gradients.norm(dim=1).detach()
        measured = self.loss_weights * norms
        targets = measured.mean().detach() * ratios ** float(
            self.options.get("alpha", 1.5)
        )
        objective = (measured - targets).abs().sum()
        self.extra_optimizer.zero_grad(set_to_none=True)
        objective.backward()
        self.extra_optimizer.step()
        with torch.no_grad():
            self.loss_weights.clamp_(min=1e-8)
            self.loss_weights.mul_(2 / self.loss_weights.sum())
        return weights @ gradients

    def step(self, primary, auxiliary=None, *, closure=None, epoch=1, observation=None):
        if self.method in {"famo", "nmt"} and closure is None:
            raise ValueError(
                f"{self.method} requires a post-update same-sample closure"
            )
        if primary.ndim != 0 or auxiliary is not None and auxiliary.ndim != 0:
            raise ValueError("objectives must be scalar tensors")
        if (
            not torch.isfinite(primary)
            or auxiliary is not None
            and not torch.isfinite(auxiliary)
        ):
            raise FloatingPointError("nonfinite objective; retain the failed run")
        if auxiliary is None and self.method != "sup":
            raise ValueError(f"{self.method} requires the actual auxiliary objective")
        self.optimizer.zero_grad(set_to_none=True)
        info = {"method": self.method, "epoch": int(epoch)}
        if self.method == "sup":
            primary.backward()
        elif self.method in {"fixed", "adaptive", "soap"}:
            (primary + self.weight * auxiliary).backward()
        elif self.method == "uncertainty":
            losses = torch.stack([primary, auxiliary])
            (
                0.5 * (torch.exp(-self.loss_weights) * losses + self.loss_weights).sum()
            ).backward()
        elif self.method == "famo":
            self.famo.backward(
                torch.stack([primary, auxiliary]), shared_parameters=self.parameters
            )
        elif self.method == "cgtc":
            from ..core.pid import linear_ramp

            cfg = self.cgtc_cfg
            use_pid = bool(self.options.get("pid", True))
            coefficient = self.pid.value if use_pid else self.weight
            coefficient *= linear_ramp(
                epoch, int(cfg.control.start_epoch), int(cfg.control.ramp_epochs)
            )
            weighted = coefficient * auxiliary
            if self.guard.enabled:
                info.update(
                    self.guard.control_gradients(primary, weighted, self.parameters)
                )
            else:
                gradients, _ = task_gradients([primary, weighted], self.parameters)
                a, b = gradients
                norm = a.norm().clamp_min(1e-12)
                info.update(
                    {
                        "cos": float(a @ b / (norm * b.norm().clamp_min(1e-12))),
                        "ratio": float(b.norm() / norm),
                        "descent_margin": float((a @ b) / (norm * norm)),
                    }
                )
                (primary + weighted).backward()
            self.last_guard = copy.deepcopy(info)
        else:
            gradients, masks = task_gradients([primary, auxiliary], self.parameters)
            a, b = gradients
            if self.method == "pcgrad":
                direction = pcgrad(gradients, masks, self.generator)
            elif self.method == "cagrad":
                direction = cagrad(
                    gradients,
                    alpha=float(self.options.get("alpha", 0.5)),
                    rescale=int(self.options.get("rescale", 1)),
                )
            elif self.method == "config":
                direction = config_direction(gradients)
            elif self.method == "dcgd":
                direction = dcgd(
                    gradients, variant=self.options.get("dcgd_variant", "center")
                )
            elif self.method == "du":
                direction = du_gate(a, b)
            elif self.method == "gradnorm":
                direction = self._gradnorm(torch.stack([primary, auxiliary]), gradients)
            elif self.method == "nmt":
                direction = self.constraint.direction(a, b)
            elif self.method == "dpm":
                direction = self.constraint.direction(
                    a, b, residual=float(auxiliary.detach())
                )
            elif self.method == "pid_lagrangian":
                if self.options.get("control_cadence", "step") == "step":
                    cost = (observation or {}).get("cost", self.pending_cost)
                    if cost is None:
                        cost = float(auxiliary.detach())
                    self.constraint.observe(cost=cost)
                    self.pending_cost = None
                direction = self.constraint.direction(
                    a,
                    b,
                    gradient_normalization=bool(
                        self.options.get("gradient_normalization", False)
                    ),
                )
            else:
                raise RuntimeError("registered algorithm lacks execution rule")
            assign_gradient(self.parameters, direction)
        clip = self.options.get("clip_norm")
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(self.parameters, float(clip))
        if any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in self.parameters
        ):
            raise FloatingPointError("nonfinite gradient; optimizer step cancelled")
        self.optimizer.step()
        self.iteration += 1
        if self.method in {"famo", "nmt"}:
            # enable_grad allows coordinate-PDE residual closures to differentiate
            # w.r.t. inputs. Returned losses are detached before state updates.
            with torch.enable_grad():
                after = closure()
            if self.method == "famo":
                self.famo.update(torch.stack([x.detach() for x in after]))
            else:
                self.constraint.observe(float(after[0].detach()))
        self.last_info = info
        return info

    def observe(self, *, residual, epoch, train_metrics=None):
        """Apply epoch-level feedback from a caller-declared monitoring pool."""
        residual = float(residual)
        if self.method == "adaptive":
            target = float(self.options.get("target", 0.1))
            tolerance = float(self.options.get("tolerance", 0.2))
            if residual > target * (1 + tolerance):
                self.weight = min(
                    float(self.options.get("weight_max", 0.08)),
                    self.weight * float(self.options.get("up_rate", 1.08)),
                )
            elif residual < target * (1 - tolerance):
                self.weight = max(
                    float(self.options.get("weight_min", 0.001)),
                    self.weight * float(self.options.get("down_rate", 0.97)),
                )
        elif self.method == "pid_lagrangian":
            if self.options.get("control_cadence", "step") == "epoch":
                self.constraint.observe(cost=residual)
            else:
                # The cost is consumed BEFORE the next model update (Algorithm1).
                self.pending_cost = residual
        elif self.method == "cgtc" and self.options.get("pid", True):
            cfg = self.cgtc_cfg
            statistics = train_metrics or {
                "guard_cos": self.last_guard.get("cos", float("nan")),
                "guard_ratio": self.last_guard.get("ratio", float("nan")),
                "descent_margin": self.last_guard.get("descent_margin", float("nan")),
            }
            event = self.feedback.observe_epoch(statistics)
            if event.action == "freeze_backoff":
                self.pid.reset(
                    max(
                        float(cfg.control.lambda_min),
                        self.pid.value * event.lambda_backoff,
                    )
                )
                self.frozen_until = max(
                    self.frozen_until, int(epoch) + event.freeze_epochs
                )
            _, pid_info = self.pid.update(
                residual,
                epoch=epoch,
                allow_update=epoch > self.frozen_until and event.allow_pid_update,
                external_scale=event.pid_external_scale,
            )
            self.last_control = {"event": asdict(event), "pid": pid_info}
        return self.state_summary()

    def state_summary(self):
        result = {"iteration": self.iteration, "weight": self.weight}
        if self.constraint is not None:
            result.update(asdict(self.constraint))
        if self.pid is not None:
            result.update({"lambda": self.pid.value, "frozen_until": self.frozen_until})
        result["control"] = copy.deepcopy(self.last_control)
        return result

    def effective_configuration(self):
        from ..core.config import ns_to_dict

        return {
            "method": self.method,
            "options": copy.deepcopy(self.options),
            "optimizer_class": type(self.optimizer).__module__
            + "."
            + type(self.optimizer).__name__,
            "optimizer_groups": [
                {k: v for k, v in group.items() if k != "params"}
                for group in self.optimizer.param_groups
            ],
            "cgtc_resolved": (
                ns_to_dict(self.cgtc_cfg) if self.cgtc_cfg is not None else None
            ),
            "initial_constraint": (
                asdict(self.constraint) if self.constraint is not None else None
            ),
            "full_precision_gradients": True,
        }

    def state_dict(self):
        state = {
            "method": self.method,
            "options": copy.deepcopy(self.options),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "iteration": self.iteration,
            "weight": self.weight,
            "rng": self.generator.get_state(),
            "initial_losses": copy.deepcopy(self.initial_losses),
            "last_info": copy.deepcopy(self.last_info),
            "last_guard": copy.deepcopy(self.last_guard),
            "pending_cost": self.pending_cost,
            "last_control": copy.deepcopy(self.last_control),
        }
        if self.loss_weights is not None:
            state["loss_weights"] = self.loss_weights.detach().clone()
        if self.extra_optimizer is not None:
            state["extra_optimizer"] = copy.deepcopy(self.extra_optimizer.state_dict())
        if self.method == "famo":
            state["famo"] = {
                "weights": self.famo.w.detach().clone(),
                "optimizer": copy.deepcopy(self.famo.w_opt.state_dict()),
                "min_losses": self.famo.min_losses.clone(),
            }
        if self.constraint is not None:
            state["constraint"] = asdict(self.constraint)
        if self.pid is not None:
            state["pid"] = copy.deepcopy(self.pid.state)
            state["feedback_ema"] = self.feedback.conflict_ema
            state["frozen_until"] = self.frozen_until
        return state

    def load_state_dict(self, state):
        if state["method"] != self.method or state["options"] != self.options:
            raise ValueError("cannot resume a different method/options contract")
        self.optimizer.load_state_dict(state["optimizer"])
        self.iteration = state["iteration"]
        self.weight = state["weight"]
        self.pending_cost = state["pending_cost"]
        self.generator.set_state(state["rng"].cpu())
        self.initial_losses = copy.deepcopy(state["initial_losses"])
        self.last_info = copy.deepcopy(state["last_info"])
        self.last_guard = copy.deepcopy(state["last_guard"])
        self.last_control = copy.deepcopy(state["last_control"])
        if self.loss_weights is not None:
            self.loss_weights.data.copy_(state["loss_weights"])
        if self.extra_optimizer is not None:
            self.extra_optimizer.load_state_dict(state["extra_optimizer"])
        if self.method == "famo":
            self.famo.w.data.copy_(state["famo"]["weights"])
            self.famo.w_opt.load_state_dict(state["famo"]["optimizer"])
            self.famo.min_losses = state["famo"]["min_losses"].to(self.device)
        if self.constraint is not None:
            self.constraint.__dict__.update(copy.deepcopy(state["constraint"]))
        if self.pid is not None:
            self.pid.state = copy.deepcopy(state["pid"])
            self.feedback.conflict_ema = state["feedback_ema"]
            self.frozen_until = state["frozen_until"]
