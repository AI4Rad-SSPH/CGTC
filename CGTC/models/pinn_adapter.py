# -*- coding: utf-8 -*-
"""
tpinn_adapter.py
Adapt CGTC's (B,N,3) + {"p","u","v","w"} to SteadyIncompressiblePINN's
(B,3,N) + (B,4,N) interface; the returned dict keys fully follow the original PINN.
"""
from __future__ import annotations
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from models.pinn import SteadyIncompressiblePINN

__all__ = ["PINNAdapter", "build_pinn"]


class PINNAdapter(nn.Module):
    """
    Adapter: only performs dimension conversion and channel packing; optionally manages
    the PINN's norm_mode/norm_cfg and dynamic lambdas (λ).

    Inputs:
        preds: dict containing keys "p","u","v","w", supporting tensor shapes:
               (B,N) or (B,1,N) or (B,N,1)
        xyz_bnc: torch.Tensor, shape (B,N,3)

    Typical usage:
        adapter.update_lambdas(lambda_cont_now, lambda_mom_now)
        out = adapter.loss(preds, xyz_bnc)
    """
    def __init__(self, *, norm_mode: str = "none", norm_cfg: Optional[Dict] = None, **pinn_kwargs: Any):
        super().__init__()
        # Pass through norm_mode / norm_cfg
        self.pinn = SteadyIncompressiblePINN(norm_mode=norm_mode, norm_cfg=(norm_cfg or {}), **pinn_kwargs)

    # ---- Dynamically update lambdas (optional, but recommended instead of rebuilding PINN every epoch) ----
    @torch.no_grad()
    def update_lambdas(self, lambda_cont: Optional[float] = None, lambda_mom: Optional[float] = None):
        if lambda_cont is not None:
            self.pinn.lambda_cont = float(lambda_cont)
        if lambda_mom is not None:
            self.pinn.lambda_mom = float(lambda_mom)

    @staticmethod
    def _to_b1n(t: torch.Tensor) -> torch.Tensor:
        """
        Unify (B,N) / (B,1,N) / (B,N,1) to (B,1,N), preserving gradients.
        """
        assert t.dim() in (2, 3), f"pred tensor must be 2D or 3D, got {t.shape}"
        if t.dim() == 2:
            # (B,N) -> (B,1,N)
            return t.unsqueeze(1)
        # 3D:
        if t.size(1) == 1:      # (B,1,N)
            return t
        if t.size(2) == 1:      # (B,N,1) -> (B,1,N)
            return t.transpose(1, 2)
        raise AssertionError(f"Expect (B,1,N) or (B,N,1) for 3D, got {t.shape}")

    @staticmethod
    def _pack_pred(preds: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        dict -> (B,4,N), channel order fixed as [p,u,v,w], preserving the computation graph.
        """
        for k in ("p", "u", "v", "w"):
            assert k in preds, f"preds missing key: '{k}'"
        p = PINNAdapter._to_b1n(preds["p"]).contiguous()
        u = PINNAdapter._to_b1n(preds["u"]).contiguous()
        v = PINNAdapter._to_b1n(preds["v"]).contiguous()
        w = PINNAdapter._to_b1n(preds["w"]).contiguous()
        # (B,4,N), preserve gradients
        y = torch.cat([p, u, v, w], dim=1)
        return y

    @staticmethod
    def _pack_xyz(xyz_bnc: torch.Tensor) -> torch.Tensor:
        """
        (B,N,3) -> (B,3,N), preserving the computation graph.
        """
        assert xyz_bnc.dim() == 3 and xyz_bnc.size(-1) == 3, f"xyz must be (B,N,3), got {xyz_bnc.shape}"
        return xyz_bnc.transpose(1, 2).contiguous()

    def loss(self, preds: Dict[str, torch.Tensor], xyz_bnc: torch.Tensor,
             batch_stats: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """
        Unified entry point for both training and validation.
        Returned keys are exactly the same as SteadyIncompressiblePINN.forward.
        """
        device = xyz_bnc.device
        dtype  = xyz_bnc.dtype

        y_pred_b4n = self._pack_pred(preds).to(device=device, dtype=dtype)
        xyz_bcn    = self._pack_xyz(xyz_bnc).to(device=device, dtype=dtype)

        # Do NOT use no_grad; PINN losses must backprop to preds (except for custom hook on p)
        return self.pinn(xyz_bcn, y_pred_b4n, batch_stats=batch_stats)

    # Alias: convenient for some frameworks calling .forward
    def forward(self, preds: Dict[str, torch.Tensor], xyz_bnc: torch.Tensor,
                batch_stats: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        return self.loss(preds, xyz_bnc, batch_stats=batch_stats)


def _getattr_safe(obj: Any, name: str, default: Any) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def build_pinn(cfg: Any,
               *,
               norm_mode: Optional[str] = None,
               norm_cfg: Optional[Dict] = None,
               # Allow an initial lambda from outside, then update every epoch via update_lambdas
               lambda_cont_init: Optional[float] = None,
               lambda_mom_init: Optional[float] = None) -> PINNAdapter:
    """
    Factory: read hyperparameters from cfg and instantiate PINNAdapter (wrapping SteadyIncompressiblePINN).

    Compatible field names:
      cfg.pinn.k / k_neighbors
      cfg.pinn.samples / m_samples
      cfg.pinn.lambda_mom
      cfg.pinn.rho / nu_eff
      cfg.mixed.use / cfg.mixed.wall_sigma
    """
    p = _getattr_safe(cfg, "pinn", None)
    m = _getattr_safe(cfg, "mixed", None)

    # Compatible field names
    k_neighbors = _getattr_safe(p, "k", _getattr_safe(p, "k_neighbors", 16))
    m_samples   = _getattr_safe(p, "samples", _getattr_safe(p, "m_samples", 4096))
    lambda_mom  = _getattr_safe(p, "lambda_mom", 0.0 if p is None else 0.0)
    rho         = _getattr_safe(p, "rho", 1.0)
    nu_eff      = _getattr_safe(p, "nu_eff", 0.0)

    # Residual spatial weighting: consistent with training
    res_mode  = "mixed" if _getattr_safe(m, "use", False) else "uniform"
    res_alpha = None  # Filled by Trainer each epoch for more accurate PINN injection; keep None here
    res_sigma = _getattr_safe(m, "wall_sigma", 0.08)

    # Initial lambdas (in actual training, recommended to update each epoch: adapter.update_lambdas(...))
    lambda_cont = 0.0 if lambda_cont_init is None else float(lambda_cont_init)
    lambda_mom  = float(lambda_mom_init) if (lambda_mom_init is not None) else float(lambda_mom)

    adapter = PINNAdapter(
        k_neighbors=int(k_neighbors),
        m_samples=int(m_samples),
        lambda_cont=lambda_cont,
        lambda_mom=lambda_mom,
        lambda_mom_floor=_getattr_safe(p, "lambda_mom_floor", 1e-4),
        vel_magnitude_weight=_getattr_safe(p, "vel_mag_weight", None),
        vel_gradient_weight=_getattr_safe(p, "vel_grad_weight", None),
        rho=float(rho),
        nu_eff=float(nu_eff),
        residual_weight_mode=res_mode,
        residual_alpha=res_alpha,
        residual_sigma=float(res_sigma),
        norm_mode=(norm_mode or "none"),
        norm_cfg=(norm_cfg or {}),
        ridge_init=_getattr_safe(p, "ridge_init", 1e-6),
        ridge_retry=_getattr_safe(p, "ridge_retry", 3),
    )
    return adapter
