import pytest
import torch

from CGTC.experiments.operators import grid_residual


@pytest.mark.parametrize(
    "equation", ["advection", "reaction_diffusion", "burgers", "allen_cahn"]
)
def test_discrete_derivatives_all_points_and_backprop(equation):
    t = torch.linspace(0, 1, 64)
    # spatial constant, quadratic time: time stencil exact including endpoints.
    values = t.square().expand(64, 64).reshape(1, 4096).clone().requires_grad_()
    idx = torch.randperm(4096).unsqueeze(0)
    shuffled = values.gather(1, idx)
    condition = torch.zeros(1, 11)
    residual = grid_residual(shuffled, idx, condition, equation)
    torch.testing.assert_close(
        residual.reshape(1, 64, 64),
        2 * t[None, None, :].expand(1, 64, 64),
        atol=1e-5,
        rtol=1e-5,
    )
    residual.square().mean().backward()
    assert torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0
