# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from typing import Iterable

import torch


def _flatten_grads(grads: list[torch.Tensor | None]) -> torch.Tensor | None:
    vals = [g.detach().reshape(-1) for g in grads if g is not None]
    if not vals:
        return None
    return torch.cat(vals)


def _flatten_aligned(
    grads: list[torch.Tensor | None],
    params: list[torch.nn.Parameter],
) -> torch.Tensor:
    vals = []
    for grad, param in zip(grads, params):
        if grad is None:
            vals.append(
                torch.zeros_like(param, memory_format=torch.preserve_format).reshape(-1)
            )
        else:
            vals.append(grad.reshape(-1))
    return torch.cat(vals) if vals else torch.empty(0)


def _unflatten_like(
    flat: torch.Tensor,
    params: list[torch.nn.Parameter],
) -> list[torch.Tensor]:
    out = []
    offset = 0
    for param in params:
        n = param.numel()
        out.append(flat[offset : offset + n].view_as(param))
        offset += n
    return out


class GradientGuard:
    """Controls supervised/physics gradient conflict.

    The guard never owns lambda. In CGTC mode it operates in gradient space:
    it computes supervised and physics gradients separately, removes or
    projects conflicting physics components, caps the physics-gradient norm,
    and writes the merged gradient back to model parameters.
    """

    def __init__(
        self,
        enabled: bool = True,
        cos_freeze: float = -0.25,
        cos_scale: float = 0.0,
        scale_min: float = 0.2,
        ratio_max: float = 0.0,
        eps: float = 1.0e-12,
        gradient_mode: str = "safety_projection",
        degradation_budget: float = 0.0,
    ):
        self.enabled = bool(enabled)
        self.cos_freeze = float(cos_freeze)
        self.cos_scale = float(cos_scale)
        self.scale_min = max(0.0, min(1.0, float(scale_min)))
        self.ratio_max = max(0.0, float(ratio_max))
        self.eps = float(eps)
        self.gradient_mode = str(gradient_mode).strip().lower()
        self.degradation_budget = max(0.0, float(degradation_budget))

    def inspect(
        self,
        sup_loss: torch.Tensor,
        phys_loss: torch.Tensor | None,
        params: Iterable[torch.nn.Parameter],
    ) -> dict:
        if (not self.enabled) or phys_loss is None:
            return {
                "scale": 1.0,
                "cos": float("nan"),
                "ratio": float("nan"),
                "g_sup": float("nan"),
                "g_phys": float("nan"),
                "action": "off",
            }
        params = [p for p in params if p.requires_grad]
        if not params:
            return {
                "scale": 1.0,
                "cos": float("nan"),
                "ratio": float("nan"),
                "g_sup": float("nan"),
                "g_phys": float("nan"),
                "action": "no_params",
            }

        g_sup = torch.autograd.grad(
            sup_loss,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        g_phys = torch.autograd.grad(
            phys_loss,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        flat_sup = _flatten_grads(list(g_sup))
        flat_phys = _flatten_grads(list(g_phys))
        if flat_sup is None or flat_phys is None:
            return {
                "scale": 1.0,
                "cos": float("nan"),
                "ratio": float("nan"),
                "g_sup": float("nan"),
                "g_phys": float("nan"),
                "action": "no_grad",
            }

        sup_norm = flat_sup.norm().clamp_min(self.eps)
        phys_norm = flat_phys.norm().clamp_min(self.eps)
        cos = torch.dot(flat_sup, flat_phys) / (sup_norm * phys_norm)
        cos_v = float(cos.detach().cpu().item())
        ratio_v = float((phys_norm / sup_norm).detach().cpu().item())

        scale = 1.0
        action = "pass"
        if math.isfinite(cos_v):
            if cos_v < self.cos_freeze:
                scale = 0.0
                action = "freeze"
            elif cos_v < self.cos_scale:
                denom = max(self.cos_scale - self.cos_freeze, self.eps)
                frac = (cos_v - self.cos_freeze) / denom
                scale = self.scale_min + (1.0 - self.scale_min) * max(
                    0.0, min(1.0, frac)
                )
                action = "cos_scale"

        if self.ratio_max > 0.0 and math.isfinite(ratio_v) and ratio_v > self.ratio_max:
            ratio_scale = max(0.0, min(1.0, self.ratio_max / max(ratio_v, self.eps)))
            if ratio_scale < scale:
                scale = ratio_scale
                action = "ratio_scale" if scale > 0 else "ratio_freeze"

        return {
            "scale": float(scale),
            "cos": cos_v,
            "ratio": ratio_v,
            "g_sup": float(sup_norm.detach().cpu().item()),
            "g_phys": float(phys_norm.detach().cpu().item()),
            "action": action,
        }

    def control_gradients(
        self,
        sup_loss: torch.Tensor,
        phys_loss: torch.Tensor,
        params: Iterable[torch.nn.Parameter],
    ) -> dict:
        """Merge gradients with conflict control and assign ``param.grad``.

        Modes:
        - ``safety_projection``: project the desired physics gradient
          ``u0 = lambda * g_phys`` to the closest vector satisfying
          ``<g_sup, u> >= -delta * ||g_sup||^2``. This is the main CGTC rule.
        - ``pcgrad``: if physics conflicts with supervision, remove only the
          component of the physics gradient that opposes supervised descent.
        - ``project``: keep only the positive projection of physics onto the
          supervised gradient direction. This is stricter and represents
          "same-direction physics injection".
        - ``freeze_conflict``: freeze physics when cosine is below
          ``cos_freeze``; otherwise keep it with optional norm cap.
        """
        params = [p for p in params if p.requires_grad]
        if (not self.enabled) or not params:
            sup_loss.backward()
            return {
                "scale": 1.0,
                "cos": float("nan"),
                "ratio": float("nan"),
                "g_sup": float("nan"),
                "g_phys": float("nan"),
                "g_phys_controlled": float("nan"),
                "action": "off",
            }

        g_sup = torch.autograd.grad(
            sup_loss,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        g_phys = torch.autograd.grad(
            phys_loss,
            params,
            retain_graph=False,
            create_graph=False,
            allow_unused=True,
        )
        g_sup = list(g_sup)
        g_phys = list(g_phys)
        flat_sup = _flatten_aligned(g_sup, params)
        flat_phys = _flatten_aligned(g_phys, params)

        if flat_sup.numel() == 0 or flat_phys.numel() == 0:
            for p, g in zip(params, g_sup):
                p.grad = None if g is None else g.detach().clone()
            return {
                "scale": 1.0,
                "cos": float("nan"),
                "ratio": float("nan"),
                "g_sup": float("nan"),
                "g_phys": float("nan"),
                "g_phys_controlled": float("nan"),
                "action": "no_grad",
            }

        sup_norm = flat_sup.norm().clamp_min(self.eps)
        phys_norm = flat_phys.norm().clamp_min(self.eps)
        dot = torch.dot(flat_sup, flat_phys)
        cos = dot / (sup_norm * phys_norm)
        cos_v = float(cos.detach().cpu().item())
        ratio_v = float((phys_norm / sup_norm).detach().cpu().item())

        controlled = flat_phys
        action = "pass"
        mode = self.gradient_mode
        if mode in {"safety", "safety_projection", "budget_projection"}:
            boundary = -self.degradation_budget * (sup_norm * sup_norm)
            if dot < boundary:
                controlled = (
                    flat_phys + ((boundary - dot) / (sup_norm * sup_norm)) * flat_sup
                )
                action = "safety_project"
            else:
                controlled = flat_phys
                action = "safe_pass"
        elif mode in {"project", "projection", "positive_projection"}:
            coeff = torch.clamp(dot / (sup_norm * sup_norm), min=0.0)
            controlled = coeff * flat_sup
            action = (
                "project_positive"
                if float(coeff.detach().cpu().item()) > 0.0
                else "freeze"
            )
        elif mode in {"freeze", "freeze_conflict"}:
            if math.isfinite(cos_v) and cos_v < self.cos_freeze:
                controlled = torch.zeros_like(flat_phys)
                action = "freeze"
        else:
            # PCGrad-style conflict removal. If dot < 0, remove the component
            # of g_phys that would increase the supervised objective.
            if float(dot.detach().cpu().item()) < 0.0:
                controlled = flat_phys - (dot / (sup_norm * sup_norm)) * flat_sup
                action = "remove_conflict"

        scale = 1.0
        controlled_norm = controlled.norm().clamp_min(self.eps)

        if (
            self.gradient_mode
            not in {
                "project",
                "projection",
                "positive_projection",
                "safety",
                "safety_projection",
                "budget_projection",
            }
            and math.isfinite(cos_v)
            and cos_v < self.cos_scale
            and action != "freeze"
        ):
            denom = max(self.cos_scale - self.cos_freeze, self.eps)
            frac = (cos_v - self.cos_freeze) / denom
            cos_scale = self.scale_min + (1.0 - self.scale_min) * max(
                0.0, min(1.0, frac)
            )
            scale *= float(cos_scale)
            action = action if action != "pass" else "cos_scale"

        ratio_controlled = float((controlled_norm / sup_norm).detach().cpu().item())
        if (
            self.ratio_max > 0.0
            and math.isfinite(ratio_controlled)
            and ratio_controlled > self.ratio_max
        ):
            ratio_scale = max(
                0.0, min(1.0, self.ratio_max / max(ratio_controlled, self.eps))
            )
            scale *= ratio_scale
            action = action if action != "pass" else "ratio_cap"

        controlled = controlled * float(scale)
        descent_margin = float(
            (torch.dot(flat_sup, controlled) / (sup_norm * sup_norm))
            .detach()
            .cpu()
            .item()
        )
        merged = flat_sup + controlled
        merged_grads = _unflatten_like(merged, params)
        for param, grad in zip(params, merged_grads):
            param.grad = grad.detach().clone()

        controlled_norm_final = controlled.norm().clamp_min(self.eps)
        return {
            "scale": float(scale),
            "cos": cos_v,
            "ratio": ratio_v,
            "g_sup": float(sup_norm.detach().cpu().item()),
            "g_phys": float(phys_norm.detach().cpu().item()),
            "g_phys_controlled": float(controlled_norm_final.detach().cpu().item()),
            "descent_margin": descent_margin,
            "degradation_budget": float(self.degradation_budget),
            "action": action,
        }
