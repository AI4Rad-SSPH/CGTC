"""Regression checks for the CGTC path used by python -m CGTC.run."""

import math
from types import SimpleNamespace

import pytest
import torch

from CGTC.core.control import CGTCFeedbackController
from CGTC.core.pid import linear_ramp
from CGTC.optmethod import OptimizationEngine
from CGTC.run import method_options


def engine_for(parameter, task="burgers"):
    opts = method_options(
        SimpleNamespace(seed=2025, name=task),
        "cgtc",
        {"physics_reference_mse": 2.0},
    )
    return OptimizationEngine([parameter], "cgtc", lr=1e-4, options=opts)


def metrics(cos=0.2, ratio=1.0, margin=0.0):
    return {"guard_cos": cos, "guard_ratio": ratio, "descent_margin": margin}


@pytest.mark.parametrize(
    "epoch, physics",
    [(1, (1, 1)), (40, (-5, 1)), (90, (1, 100)), (40, (-10, 120))],
)
def test_supervision_guard_precedes_total_gradient_clip(epoch, physics):
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    engine = engine_for(parameter)
    gs = parameter.new_tensor([0.01, 0.0])
    gp = parameter.new_tensor(physics)
    proposal = 0.001 * min(epoch / 40, 1.0) * gp
    expected = proposal.clone()
    expected[0] = max(expected[0].item(), -0.001)
    expected *= min(1.0, 0.04 / expected.norm().item())
    info = engine.step(parameter @ gs, parameter @ gp, epoch=epoch)
    # The example is small enough to keep the downstream global clip inactive.
    torch.testing.assert_close(parameter.grad, gs + expected, rtol=1e-10, atol=1e-12)
    assert info["ratio"] == pytest.approx(proposal.norm().item() / 0.01)
    assert info["descent_margin"] >= -0.1 - 1e-12
    assert info["g_phys_controlled"] <= 4 * info["g_sup"] + 1e-12


def test_ramp_and_task_setpoints():
    assert [linear_ramp(i, 1, 40) for i in (0, 1, 40, 41)] == [0, 0.025, 1, 1]
    p = torch.nn.Parameter(torch.ones(1))
    assert engine_for(p).pid.target == pytest.approx(1)
    assert engine_for(p, "aneumo").pid.target == pytest.approx(0.18)


@pytest.mark.parametrize(
    "values, severity",
    [
        (metrics(cos=-0.225), 0.5),
        (metrics(ratio=6), 0.5),
        (metrics(margin=-0.075), 0.5),
    ],
)
def test_each_conflict_signal_can_attenuate(values, severity):
    event = engine_for(torch.nn.Parameter(torch.ones(1))).feedback.observe_epoch(values)
    assert event.conflict_score == pytest.approx(severity)
    assert event.action == "dampen_pid"
    assert event.pid_external_scale == pytest.approx(1 - 0.8 * severity)


def test_boundary_actions_and_conflict_memory():
    controller = CGTCFeedbackController(enabled=True, ratio_high=4)
    assert controller.observe_epoch(metrics(ratio=5)).action == "dampen_pid"
    assert controller.observe_epoch(metrics(ratio=7)).action == "freeze_backoff"
    controller = CGTCFeedbackController(enabled=True, ratio_high=4)
    assert controller.observe_epoch(metrics(ratio=8)).action == "freeze_backoff"
    event = controller.observe_epoch(metrics())
    assert event.conflict_score == 0
    assert event.conflict_ema == pytest.approx(0.7)
    assert event.action == "dampen_pid"


def test_repeated_backoff_extends_recovery_and_survives_resume():
    model = torch.nn.Parameter(torch.ones(1))
    engine = engine_for(model)
    for epoch in (1, 2):
        state = engine.observe(residual=2, epoch=epoch, train_metrics=metrics(cos=-0.4))
        assert state["lambda"] == pytest.approx(0.001 * 0.7**epoch)
        assert state["frozen_until"] == epoch + 3
        assert not state["control"]["pid"]["updated"]
    restored = engine_for(torch.nn.Parameter(model.detach().clone()))
    restored.load_state_dict(engine.state_dict())
    for epoch in range(3, 7):
        args = {"epoch": epoch, "residual": 2, "train_metrics": metrics()}
        state = engine.observe(**args)
        assert restored.observe(**args) == state
        assert state["control"]["pid"]["updated"] == (epoch == 6)
        if epoch < 6:
            assert state["control"]["pid"]["integral"] == 0
    assert state["lambda"] > 0.001 * 0.7**2


def test_pid_clips_proposal_before_attenuation():
    engine = engine_for(torch.nn.Parameter(torch.ones(1)))
    state = engine.observe(
        residual=math.exp(8), epoch=1, train_metrics=metrics(ratio=6)
    )
    assert state["control"]["pid"]["integral"] == 5
    assert state["lambda"] == pytest.approx(0.001 * math.exp(0.08 * 0.6))


def test_persistent_conflict_reaches_the_floor_and_release_is_possible():
    engine = engine_for(torch.nn.Parameter(torch.ones(1)))
    for epoch in range(1, 11):
        state = engine.observe(residual=2, epoch=epoch, train_metrics=metrics(cos=-1))
    assert state["lambda"] == pytest.approx(1e-4)
    for epoch in range(11, 15):
        state = engine.observe(residual=2, epoch=epoch, train_metrics=metrics())
    assert state["lambda"] > 1e-4
