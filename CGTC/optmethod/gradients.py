"""Gradient algorithms, independent of data, model, and optimizer state.

Rows are task gradients; columns are aligned parameter coordinates. Returned
vectors are descent directions (the optimizer subtracts them). See docs/methods.md
for the update rules and references.
"""

from __future__ import annotations

import math
import torch


def task_gradients(losses, parameters):
    """Keep absent task-specific gradients aligned with the parameter list."""
    rows = []
    masks = []
    for loss in losses:
        if loss.requires_grad:
            grads = torch.autograd.grad(
                loss, parameters, retain_graph=True, allow_unused=True
            )
        else:
            grads = [None] * len(parameters)
        rows.append(
            torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g.detach()).reshape(-1)
                    for p, g in zip(parameters, grads)
                ]
            )
        )
        masks.append(
            torch.cat(
                [
                    torch.full_like(p, g is not None, dtype=torch.bool).reshape(-1)
                    for p, g in zip(parameters, grads)
                ]
            )
        )
    return torch.stack(rows), torch.stack(masks)


def assign_gradient(parameters, vector):
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = vector[offset : offset + count].reshape_as(parameter).clone()
        offset += count
    if offset != vector.numel():
        raise ValueError("gradient vector length does not match parameters")


def pcgrad(gradients, masks=None, generator=None):
    """PCGrad: project each task against ORIGINAL peers, in random order.

    Shared coordinates use the mean; task-specific coordinates use the sum,
    matching the standard shared/task-specific PCGrad aggregation convention.
    """
    projected = gradients.clone()
    for i in range(len(gradients)):
        for j in torch.randperm(len(gradients), generator=generator).tolist():
            if i == j:
                continue
            norm = gradients[j].square().sum()
            dot = projected[i] @ gradients[j]
            if dot < 0 and norm > 0:
                projected[i] -= dot / norm * gradients[j]
    if masks is None:
        return projected.mean(0)
    return torch.where(masks.all(0), projected.mean(0), projected.sum(0))


def du_gate(primary, auxiliary):
    """Du Algorithm1: accept the whole auxiliary gradient when dot>=0.

    The dot-product test defines the zero-gradient boundary without evaluating
    an undefined cosine. This is the binary variant, not Appendix-C weighting.
    """
    return primary + auxiliary if primary @ auxiliary >= 0 else primary.clone()


def cagrad(gradients, alpha=0.5, rescale=1, return_weights=False):
    """Exact two-objective CAGrad dual solved by bounded convex minimization.

    Minimize w^T A b + c sqrt(w^T A w+1e-8) on the two-task simplex.
    This is not an MGDA surrogate. Rescale0/1/2 follows the source convention.
    """
    if gradients.shape[0] != 2 or not 0 <= alpha < 1:
        raise ValueError("two-task CAGrad requires 0<=alpha<1")
    a = (gradients @ gradients.T).detach().double().cpu()
    c = float(alpha) * (float(gradients.mean(0).norm()) + 1e-8)

    def objective(x):
        w = a.new_tensor([x, 1 - x])
        return float(
            w @ a @ a.new_tensor([0.5, 0.5]) + c * torch.sqrt(w @ a @ w + 1e-8)
        )

    left, right = 0.0, 1.0
    ratio = (math.sqrt(5) - 1) / 2
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1, f2 = objective(x1), objective(x2)
    for _ in range(80):
        if f1 < f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = objective(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = objective(x2)
    x = min([0.0, 1.0, (left + right) / 2], key=objective)
    w = gradients.new_tensor([x, 1 - x])
    gw = w @ gradients
    direction = gradients.mean(0) + c / (gw.norm() + 1e-8) * gw
    if rescale == 1:
        direction = direction / (1 + alpha**2)
    elif rescale == 2:
        direction = direction / (1 + alpha)
    elif rescale != 0:
        raise ValueError("CAGrad rescale must be0,1,2")
    return (direction, w) if return_weights else direction


def config_direction(gradients):
    """ConFIG inverse direction with source projection-length scaling."""
    if not (gradients.norm(dim=1) > 0).any():
        return torch.zeros_like(gradients[0])
    from .third_party.conflictfree.grad_operator import ConFIG_update

    class EqualWeightDtype:
        def get_weights(self, gradients, losses=None, device=None):
            return torch.ones(len(gradients), device=device, dtype=gradients.dtype)

    return ConFIG_update(
        gradients, weight_model=EqualWeightDtype(), use_least_square=True
    )


def dcgd_center(gradients):
    """DCGD-center: project the sum onto the two normalized-gradient bisector.

    Exact cancellation/zero task gradient are explicit limiting branches; the
    original implementation's division by a zero center is not propagated.
    """
    if len(gradients) != 2:
        raise ValueError("DCGD-center expects supervised/physics pair")
    norm = gradients.norm(dim=1)
    if (norm == 0).any():
        return gradients.sum(0)
    center = (gradients / norm[:, None]).sum(0)
    square = center.square().sum()
    if square <= torch.finfo(center.dtype).eps:
        return torch.zeros_like(center)
    return ((gradients.sum(0) @ center) / square) * center


def dcgd(gradients, variant="center", epsilon=1e-8):
    """All three published DCGD variants, matching the official epsilon rule."""
    if len(gradients) != 2:
        raise ValueError("DCGD requires two grouped objectives")
    a, b = gradients
    na, nb = a.norm() + epsilon, b.norm() + epsilon
    dot = a @ b
    if variant == "center":
        center = a / na + b / nb
        denominator = 2 * (1 + dot / (na * nb))
        if center.norm() <= torch.finfo(center.dtype).eps or denominator <= 0:
            return torch.zeros_like(a)
        return (center @ (a + b)) / denominator * center
    total = (a + b) / 2
    if variant == "avg":
        if total @ a < 0 or total @ b < 0:
            return ((1 - dot / na.square()) * a + (1 - dot / nb.square()) * b) / 2
        return a + b
    if variant == "proj":
        if total @ a < 0:
            return -dot / na.square() * a + b
        if total @ b < 0:
            return a - dot / nb.square() * b
        return a + b
    raise ValueError("DCGD variant must be center,avg,proj")
