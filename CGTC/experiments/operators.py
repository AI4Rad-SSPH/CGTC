"""Explicit residual protocols. No target labels enter either residual."""

import math

import torch

from ..models.pinn import (
    _knn_indices,
    _least_squares_grad,
    _make_pinn_weights,
    _rand_subset_idx,
)


def submitted_continuity(xyz, prediction, stats, samples=4096, k=24):
    """Faithful continuity-only path of submitted PINNResidual (mom floor=0).

    Intentionally retains derivatives in normalized xyz and the submitted U
    scale. This is reproduction of that operator, not a dimensional correction.
    Exposes unweighted/unclipped pointwise div for pooled Lp95 separately.
    """
    physical = prediction * stats["y_span"][:, :, None] + stats["y_min"][:, :, None]
    speed_scale = stats["y_span"][:, 1:4].abs().amax(1).clamp_min(1e-6)
    velocity = physical[:, 1:4] / speed_scale[:, None, None]
    positions = xyz.transpose(1, 2).contiguous()
    weights, _ = _make_pinn_weights(positions, mode="mixed", sigma=0.08, alpha=0.9)
    losses, residuals = [], []
    for b in range(len(xyz)):
        ids = _rand_subset_idx(positions.shape[1], samples, xyz.device)
        query = positions[b : b + 1, ids]
        reference = positions[b : b + 1]
        neighbors = _knn_indices(query, reference, k)
        grads = [
            _least_squares_grad(
                query,
                reference,
                velocity[b : b + 1, c],
                neighbors,
                ridge=1e-6,
                ridge_retry=3,
            )
            for c in range(3)
        ]
        div = grads[0][..., 0] + grads[1][..., 1] + grads[2][..., 2]
        squared = div.square().float()
        clipped = torch.minimum(
            squared, torch.quantile(squared, 0.99, dim=-1, keepdim=True)
        )
        losses.append((clipped * weights[b : b + 1, :, ids].squeeze(1).float()).mean())
        residuals.append(div.reshape(-1))
    return torch.stack(losses).mean(), torch.cat(residuals)


def grid_residual(values, grid_index, condition, equation):
    """4096 predictions in original shuffled point order -> full 64 x 64 residual.

    Periodic Fourier derivatives in physical x in [-1, 1), second-order centered
    time differences; second-order one-sided boundary stencils. No autograd
    coordinate partials (invalid for an interacting point-cloud backbone).
    """
    b, n = values.shape
    if n != 4096:
        raise ValueError("PDE protocol requires all 4096 labeled query points")
    order = grid_index.argsort(1)
    u = values.gather(1, order).reshape(b, 64, 64)
    frequency = torch.fft.fftfreq(64, d=2 / 64, device=u.device) * (2 * math.pi)
    transform = torch.fft.fft(u, dim=1)
    ux = torch.fft.ifft(transform * (1j * frequency)[None, :, None], dim=1).real
    uxx = torch.fft.ifft(transform * (-frequency.square())[None, :, None], dim=1).real
    dt = 1 / 63
    ut = torch.cat(
        [
            (-3 * u[:, :, :1] + 4 * u[:, :, 1:2] - u[:, :, 2:3]) / (2 * dt),
            (u[:, :, 2:] - u[:, :, :-2]) / (2 * dt),
            (3 * u[:, :, -1:] - 4 * u[:, :, -2:-1] + u[:, :, -3:-2]) / (2 * dt),
        ],
        dim=2,
    )
    c, diffusion, reaction = [condition[:, j, None, None] for j in (8, 9, 10)]
    if equation == "advection":
        residual = ut + c * ux
    elif equation == "reaction_diffusion":
        residual = ut - diffusion * uxx + reaction * u
    elif equation == "burgers":
        residual = ut + u * ux - diffusion * uxx
    elif equation == "allen_cahn":
        residual = ut - diffusion * uxx + reaction * (u.pow(3) - u)
    else:
        raise ValueError(equation)
    return residual.reshape(b, n)
