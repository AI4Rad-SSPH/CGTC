# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PIDState:
    log_lambda: float
    integral: float = 0.0
    prev_error: Optional[float] = None
    ema_error: Optional[float] = None
    frozen_steps: int = 0


@dataclass
class LogPIDController:
    """PID controller for PINN weights.

    The controller operates in log(lambda) space:

        e_t = log((residual + eps) / target)
        log_lambda <- log_lambda + Kp e_t + Ki int(e_t) + Kd d(e_t)

    This makes the sign convention explicit: if the physical residual is
    larger than target, e_t is positive and lambda increases.
    """

    target: float
    lambda_init: float
    lambda_min: float
    lambda_max: float
    kp: float
    ki: float
    kd: float
    ema_alpha: float = 0.3
    integral_min: float = -5.0
    integral_max: float = 5.0
    update_every: int = 1
    eps: float = 1.0e-12
    max_delta_log: float = 0.35
    state: PIDState = field(init=False)

    def __post_init__(self) -> None:
        self.target = max(float(self.target), self.eps)
        self.lambda_min = max(float(self.lambda_min), self.eps)
        self.lambda_max = max(float(self.lambda_max), self.lambda_min)
        init = min(self.lambda_max, max(self.lambda_min, float(self.lambda_init)))
        self.state = PIDState(log_lambda=math.log(init))
        self.update_every = max(1, int(self.update_every))
        self.ema_alpha = min(1.0, max(0.0, float(self.ema_alpha)))
        self.max_delta_log = max(0.0, float(self.max_delta_log))

    @property
    def value(self) -> float:
        return float(math.exp(self.state.log_lambda))

    def reset(self, lambda_value: float | None = None) -> None:
        if lambda_value is None:
            lambda_value = self.value
        lambda_value = min(self.lambda_max, max(self.lambda_min, float(lambda_value)))
        self.state = PIDState(log_lambda=math.log(lambda_value))

    def freeze(self, steps: int = 1) -> None:
        self.state.frozen_steps = max(self.state.frozen_steps, int(steps))

    def update(
        self,
        residual: float,
        *,
        epoch: int,
        target: float | None = None,
        allow_update: bool = True,
        external_scale: float = 1.0,
    ) -> tuple[float, dict]:
        target_eff = max(float(self.target if target is None else target), self.eps)
        residual_eff = max(float(residual), self.eps)
        raw_error = math.log(residual_eff / target_eff)

        if self.state.ema_error is None:
            smooth_error = raw_error
        else:
            smooth_error = (
                self.ema_alpha * raw_error
                + (1.0 - self.ema_alpha) * self.state.ema_error
            )
        self.state.ema_error = smooth_error

        derivative = 0.0
        if self.state.prev_error is not None:
            derivative = smooth_error - self.state.prev_error

        do_update = (
            bool(allow_update)
            and self.state.frozen_steps <= 0
            and (int(epoch) % self.update_every == 0)
        )
        p_term = self.kp * smooth_error
        i_term = self.ki * self.state.integral
        d_term = self.kd * derivative
        delta_log = p_term + i_term + d_term
        if self.max_delta_log > 0.0:
            delta_log = min(self.max_delta_log, max(-self.max_delta_log, delta_log))
        delta_log *= float(external_scale)

        lambda_prev = self.value
        if do_update:
            self.state.integral = min(
                self.integral_max,
                max(self.integral_min, self.state.integral + smooth_error),
            )
            i_term = self.ki * self.state.integral
            delta_log = p_term + i_term + d_term
            if self.max_delta_log > 0.0:
                delta_log = min(self.max_delta_log, max(-self.max_delta_log, delta_log))
            delta_log *= float(external_scale)
            next_log = self.state.log_lambda + delta_log
            next_log = min(
                math.log(self.lambda_max), max(math.log(self.lambda_min), next_log)
            )
            self.state.log_lambda = next_log
            self.state.prev_error = smooth_error
        else:
            if self.state.frozen_steps > 0:
                self.state.frozen_steps -= 1
            delta_log = 0.0

        return self.value, {
            "epoch": int(epoch),
            "residual": float(residual),
            "target": float(target_eff),
            "error": float(raw_error),
            "error_ema": float(smooth_error),
            "derivative": float(derivative),
            "integral": float(self.state.integral),
            "p_term": float(p_term),
            "i_term": float(i_term),
            "d_term": float(d_term),
            "delta_log": float(delta_log),
            "lambda_prev": float(lambda_prev),
            "lambda": float(self.value),
            "updated": bool(do_update),
            "frozen_steps": int(self.state.frozen_steps),
        }


def linear_ramp(epoch: int, start_epoch: int, ramp_epochs: int) -> float:
    if epoch < start_epoch:
        return 0.0
    if ramp_epochs <= 0:
        return 1.0
    return max(0.0, min(1.0, (epoch - start_epoch + 1) / float(ramp_epochs)))
