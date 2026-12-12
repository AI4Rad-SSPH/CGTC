"""Algorithm examples and state/resume contracts for the optimizer implementations."""

import copy
import importlib

import pytest
import torch


def test_public_method_registry_is_complete():
    module = importlib.import_module("CGTC.optmethod")
    required = {
        "sup",
        "fixed",
        "adaptive",
        "uncertainty",
        "famo",
        "gradnorm",
        "pcgrad",
        "cagrad",
        "soap",
        "config",
        "dcgd",
        "cgtc",
        "nmt",
        "du",
        "dpm",
        "pid_lagrangian",
    }
    assert required <= set(getattr(module, "METHODS", {})), (
        "complete optmethod registry is missing"
    )


def test_pcgrad_uses_original_peer_gradients_and_shared_mean():
    from CGTC.optmethod.gradients import pcgrad

    grads = torch.tensor([[1.0, 0.0], [-1.0, 1.0]], dtype=torch.float64)
    assert torch.allclose(
        pcgrad(grads), torch.tensor([0.25, 0.75], dtype=torch.float64)
    )


def test_du_algorithm1_is_binary_gate_not_cosine_weight():
    from CGTC.optmethod.gradients import du_gate

    gs = torch.tensor([1.0, 0.0])
    gp = torch.tensor([1.0, 3.0])
    assert torch.equal(du_gate(gs, gp), gs + gp)
    assert torch.equal(du_gate(gs, -gp), gs)
    assert torch.equal(du_gate(torch.zeros_like(gs), gp), gp)


def test_config_uses_paper_projection_length():
    from CGTC.optmethod.gradients import config_direction

    g = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    assert torch.allclose(
        config_direction(g), torch.tensor([1.5, 1.5], dtype=torch.float64), atol=1e-8
    )


def test_dcgd_center_is_projection_of_sum_onto_bisector():
    from CGTC.optmethod.gradients import dcgd_center

    g = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    assert torch.allclose(
        dcgd_center(g), torch.tensor([1.5, 1.5], dtype=torch.float64), atol=1e-8
    )
    assert torch.equal(
        dcgd_center(torch.tensor([[1.0, 0.0], [-1.0, 0.0]])), torch.zeros(2)
    )


def test_cagrad_matches_dense_two_task_dual_objective():
    from CGTC.optmethod.gradients import cagrad

    g = torch.tensor([[3.0, 1.0], [-1.0, 2.0]], dtype=torch.float64)
    alpha = 0.5
    direction, w = cagrad(g, alpha=alpha, rescale=0, return_weights=True)
    a = g @ g.T
    b = torch.full((2,), 0.5, dtype=g.dtype)
    c = alpha * (g.mean(0).norm() + 1e-8)
    objective = lambda x: x @ a @ b + c * torch.sqrt(x @ a @ x + 1e-8)
    grid = torch.linspace(0, 1, 10001, dtype=g.dtype)
    vals = torch.stack([objective(torch.stack([x, 1 - x])) for x in grid])
    assert objective(w) <= vals.min() + 1e-6
    gw = w @ g
    expected = g.mean(0) + c / (gw.norm() + 1e-8) * gw
    assert torch.allclose(direction, expected, atol=1e-7)


def test_dpm_all_three_branches_and_dynamic_delta():
    from CGTC.optmethod.constraints import DPM

    m = DPM(epsilon=0.1, delta=0.2, inflation=2.0)
    gs = torch.tensor([1.0, 0.0])
    gp = torch.tensor([-2.0, 1.0])
    assert torch.equal(m.direction(gs, gp, residual=0.05), gs)
    assert m.delta == pytest.approx(0.1)
    out = m.direction(gs, gp, residual=1.0)
    assert torch.dot(out, gp).item() == pytest.approx(0.1, abs=1e-6)
    assert m.delta == pytest.approx(0.2)
    assert torch.equal(
        m.direction(gs, torch.tensor([1.0, 1.0]), residual=1.0),
        torch.tensor([2.0, 1.0]),
    )


def test_nmt_priority_and_rescaling_and_dual_update():
    from CGTC.optmethod.constraints import NMT

    m = NMT(reference_loss=1.0, dual_lr=0.2, multiplier=3.0)
    gs = torch.tensor([2.0, 0.0])
    gp = torch.tensor([0.0, 4.0])
    assert torch.equal(m.direction(gs, gp), torch.tensor([1.5, 1.0]))
    m.observe(primary_loss=2.0)
    assert m.multiplier == pytest.approx(3.2)


def test_pid_lagrangian_uses_nonnegative_integral_and_one_sided_derivative():
    from CGTC.optmethod.constraints import PIDLagrangian

    m = PIDLagrangian(bound=1.0, kp=2.0, ki=0.5, kd=3.0)
    assert m.observe(cost=2.0) == pytest.approx(
        8.5
    )  # Algorithm2 initializes previous cost to0.
    assert m.observe(cost=1.5) == pytest.approx(1.75)
    assert m.observe(cost=0.1) == pytest.approx(0.0)
    assert m.integral >= 0


@pytest.mark.parametrize(
    "method",
    [
        "sup",
        "fixed",
        "adaptive",
        "uncertainty",
        "famo",
        "gradnorm",
        "pcgrad",
        "cagrad",
        "soap",
        "config",
        "dcgd",
        "cgtc",
        "nmt",
        "du",
        "dpm",
        "pid_lagrangian",
    ],
)
def test_every_method_executes_finite_real_updates_and_resumes(method):
    from CGTC.optmethod import OptimizationEngine

    torch.manual_seed(13)
    model = torch.nn.Linear(2, 1).double()
    x = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.3, -0.4]], dtype=torch.float64)

    def closure():
        y = model(x)
        return ((y - 1).square().mean(), (y + 0.5).square().mean())

    engine = OptimizationEngine(
        model.parameters(),
        method,
        lr=0.01,
        options={"reference_loss": 1.0, "bound": 0.5},
    )
    initial = copy.deepcopy(model.state_dict())
    for epoch in range(1, 5):
        losses = closure()
        engine.step(*losses, closure=closure, epoch=epoch)
        engine.observe(residual=1.0, epoch=epoch)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert any(not torch.equal(initial[n], p) for n, p in model.state_dict().items())
    saved = copy.deepcopy(engine.state_dict())
    model_state = copy.deepcopy(model.state_dict())
    engine.step(*closure(), closure=closure, epoch=5)
    expected = copy.deepcopy(model.state_dict())
    restored = OptimizationEngine(
        model.parameters(),
        method,
        lr=0.01,
        options={"reference_loss": 1.0, "bound": 0.5},
    )
    model.load_state_dict(model_state)
    restored.load_state_dict(saved)
    restored.step(*closure(), closure=closure, epoch=5)
    assert all(
        torch.allclose(p, expected[n], atol=1e-10, rtol=1e-8)
        for n, p in model.state_dict().items()
    )


def test_unused_parameters_and_task_specific_heads_keep_aligned_shapes():
    from CGTC.optmethod import OptimizationEngine

    a = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    b = torch.nn.Parameter(torch.tensor([3.0]))
    e = OptimizationEngine([a, b], "pcgrad", lr=0.01)
    e.step(a.square().sum(), b.square().sum())
    assert a.grad.shape == a.shape and b.grad.shape == b.shape


def test_famo_and_nmt_require_post_update_closure_before_mutation():
    from CGTC.optmethod import OptimizationEngine

    for name in ["famo", "nmt"]:
        p = torch.nn.Parameter(torch.tensor([1.0]))
        e = OptimizationEngine([p], name, options={"reference_loss": 1.0})
        with pytest.raises(ValueError, match="closure"):
            e.step(p.square().sum(), (p + 1).square().sum())
        assert p.item() == 1.0


@pytest.mark.parametrize("variant", ["center", "avg", "proj"])
def test_dcgd_all_variants_match_official_code(variant):
    from CGTC.optmethod.gradients import dcgd
    from CGTC.optmethod.third_party.dcgd import DCGD

    g = torch.tensor([[3.0, 1.0], [-2.0, 1.0]], dtype=torch.float64)
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    optimizer = DCGD(torch.optim.SGD([p], lr=1.0), num_pde=1, type=variant)
    optimizer.step([p @ g[1], p @ g[0]])
    assert torch.allclose(dcgd(g, variant=variant), -p.detach(), atol=1e-7)


def test_pid_control_updates_before_model_gradient():
    from CGTC.optmethod import OptimizationEngine

    p = torch.nn.Parameter(torch.tensor([1.0]))
    e = OptimizationEngine(
        [p], "pid_lagrangian", options={"bound": 0.1, "kp": 1.0, "ki": 0.0, "kd": 0.0}
    )
    e.step(p.square().sum(), (p + 1).square().sum())
    assert e.constraint.multiplier == pytest.approx(3.9)
