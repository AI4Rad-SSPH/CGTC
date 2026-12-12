# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out


@dataclass
class CGTCFeedback:
    """Epoch-level closed-loop control signal for CGTC.

    The gradient guard handles per-step gradient intervention. This controller
    observes those interventions over an epoch and feeds the conflict state back
    to the PID/lambda loop.
    """

    enabled: bool = False
    conflict_ema: float = float("nan")
    conflict_score: float = float("nan")
    conflict_level: str = "off"
    action: str = "off"
    pid_external_scale: float = 1.0
    allow_pid_update: bool = True
    lambda_backoff: float = 1.0
    freeze_epochs: int = 0
    reason: str = "off"


class CGTCFeedbackController:
    """Closed-loop controller from conflict observations to control actions.

    CGTC models training as a closed-loop control system: it observes conflict
    between the supervised and physics gradients, lets the gradient guard safely
    inject the physics gradient, and feeds the observed conflict back to the
    PID controller. The physics constraint is therefore a controlled input, not
    a static regularization loss.

    CGTC has two loops:
    1. a residual loop, implemented by the log-PID controller, that adjusts
       the physics weight according to residual-vs-target error;
    2. a conflict loop, implemented here, that observes supervised/physics
       gradient conflict and modulates the residual loop.

    This class intentionally does not compute gradients itself. The
    GradientGuard already computes and controls them during backprop. The
    feedback controller consumes the guard statistics and decides whether the
    next PID update should be passed, damped, or frozen with lambda backoff.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        conflict_cos: float = -0.10,
        severe_cos: float = -0.35,
        ratio_high: float = 5.0,
        margin_min: float = -0.05,
        ema_alpha: float = 0.30,
        pid_scale_min: float = 0.20,
        pid_scale_max: float = 1.0,
        lambda_backoff: float = 0.75,
        freeze_epochs: int = 3,
    ):
        self.enabled = bool(enabled)
        self.conflict_cos = float(conflict_cos)
        self.severe_cos = float(severe_cos)
        self.ratio_high = max(0.0, float(ratio_high))
        self.margin_min = float(margin_min)
        self.ema_alpha = min(1.0, max(0.0, float(ema_alpha)))
        self.pid_scale_min = max(0.0, min(1.0, float(pid_scale_min)))
        self.pid_scale_max = max(self.pid_scale_min, min(1.0, float(pid_scale_max)))
        self.lambda_backoff = max(0.0, min(1.0, float(lambda_backoff)))
        self.freeze_epochs = max(0, int(freeze_epochs))
        self.conflict_ema = float("nan")

    @classmethod
    def from_cfg(cls, cfg, *, method: str) -> "CGTCFeedbackController":
        cgtc_cfg = getattr(cfg, "cgtc", None)
        method_enabled = str(method).strip().lower() in {
            "cgtc",
            "cgtc_pid",
            "cgtc_control",
        }
        cfg_enabled = bool(
            getattr(cgtc_cfg, "enabled", True) if cgtc_cfg is not None else True
        )
        enabled = bool(method_enabled and cfg_enabled)
        return cls(
            enabled=enabled,
            conflict_cos=_safe_float(
                getattr(cgtc_cfg, "conflict_cos", -0.10)
                if cgtc_cfg is not None
                else -0.10
            ),
            severe_cos=_safe_float(
                getattr(cgtc_cfg, "severe_cos", -0.35)
                if cgtc_cfg is not None
                else -0.35
            ),
            ratio_high=_safe_float(
                getattr(cgtc_cfg, "ratio_high", getattr(cfg.guard, "ratio_max", 5.0))
                if cgtc_cfg is not None
                else getattr(cfg.guard, "ratio_max", 5.0),
                5.0,
            ),
            margin_min=_safe_float(
                getattr(
                    cgtc_cfg,
                    "margin_min",
                    -float(getattr(cfg.guard, "degradation_budget", 0.05)),
                )
                if cgtc_cfg is not None
                else -float(getattr(cfg.guard, "degradation_budget", 0.05))
            ),
            ema_alpha=_safe_float(
                getattr(cgtc_cfg, "ema_alpha", 0.30) if cgtc_cfg is not None else 0.30
            ),
            pid_scale_min=_safe_float(
                getattr(cgtc_cfg, "pid_scale_min", 0.20)
                if cgtc_cfg is not None
                else 0.20
            ),
            pid_scale_max=_safe_float(
                getattr(cgtc_cfg, "pid_scale_max", 1.0) if cgtc_cfg is not None else 1.0
            ),
            lambda_backoff=_safe_float(
                getattr(cgtc_cfg, "lambda_backoff", 0.75)
                if cgtc_cfg is not None
                else 0.75
            ),
            freeze_epochs=int(
                getattr(cgtc_cfg, "freeze_epochs", 3) if cgtc_cfg is not None else 3
            ),
        )

    def observe_epoch(self, train: dict[str, Any]) -> CGTCFeedback:
        if not self.enabled:
            return CGTCFeedback()

        cos = _safe_float(train.get("guard_cos"))
        ratio = _safe_float(train.get("guard_ratio"))
        margin = _safe_float(train.get("descent_margin"))

        components: list[float] = []
        reasons: list[str] = []
        if math.isfinite(cos) and cos < self.conflict_cos:
            denom = max(abs(self.severe_cos - self.conflict_cos), 1.0e-12)
            components.append(max(0.0, min(1.0, (self.conflict_cos - cos) / denom)))
            reasons.append("negative_cos")
        if self.ratio_high > 0.0 and math.isfinite(ratio) and ratio > self.ratio_high:
            components.append(max(0.0, min(1.0, (ratio / self.ratio_high) - 1.0)))
            reasons.append("high_ratio")
        if math.isfinite(margin) and margin < self.margin_min:
            denom = max(abs(self.margin_min), 1.0e-12)
            components.append(max(0.0, min(1.0, (self.margin_min - margin) / denom)))
            reasons.append("low_descent_margin")

        score = max(components) if components else 0.0
        if math.isfinite(self.conflict_ema):
            self.conflict_ema = (
                self.ema_alpha * score + (1.0 - self.ema_alpha) * self.conflict_ema
            )
        else:
            self.conflict_ema = score

        conflict_level = "none"
        action = "pass"
        allow = True
        pid_scale = self.pid_scale_max
        backoff = 1.0
        freeze = 0

        effective_score = max(
            score, self.conflict_ema if math.isfinite(self.conflict_ema) else 0.0
        )
        if effective_score >= 0.75:
            conflict_level = "severe"
            action = "freeze_backoff"
            allow = False
            pid_scale = 0.0
            backoff = self.lambda_backoff
            freeze = self.freeze_epochs
        elif effective_score >= 0.25:
            conflict_level = "moderate"
            action = "dampen_pid"
            allow = True
            frac = min(1.0, max(0.0, effective_score))
            pid_scale = (
                self.pid_scale_max - (self.pid_scale_max - self.pid_scale_min) * frac
            )

        return CGTCFeedback(
            enabled=True,
            conflict_ema=float(self.conflict_ema),
            conflict_score=float(score),
            conflict_level=conflict_level,
            action=action,
            pid_external_scale=float(pid_scale),
            allow_pid_update=bool(allow),
            lambda_backoff=float(backoff),
            freeze_epochs=int(freeze),
            reason="+".join(reasons) if reasons else "safe",
        )
