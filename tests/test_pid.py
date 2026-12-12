# -*- coding: utf-8 -*-
from __future__ import annotations

from CGTC.core.pid import LogPIDController


def test_pid_increases_lambda_when_residual_is_high():
    ctrl = LogPIDController(
        target=0.1,
        lambda_init=0.01,
        lambda_min=0.001,
        lambda_max=0.1,
        kp=0.2,
        ki=0.0,
        kd=0.0,
    )
    before = ctrl.value
    after, info = ctrl.update(0.2, epoch=1)
    assert after > before
    assert info["error"] > 0


def test_pid_decreases_lambda_when_residual_is_low():
    ctrl = LogPIDController(
        target=0.1,
        lambda_init=0.01,
        lambda_min=0.001,
        lambda_max=0.1,
        kp=0.2,
        ki=0.0,
        kd=0.0,
    )
    before = ctrl.value
    after, info = ctrl.update(0.05, epoch=1)
    assert after < before
    assert info["error"] < 0
