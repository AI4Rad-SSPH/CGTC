# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from typing import Optional, Dict
from models.pointnet2pp import PointNet2Regressor as _PN2Reg
from models.pointTransformer import PointTransformerRegressor as _PTReg

__all__ = ["PointNet2Adapter", "PointTransformerAdapter", "build_backbone"]


class PointNet2Adapter(nn.Module):
    """
    Adapter: convert CGTC unified input (B,N,3)/(B,N,C0) to PointNet2 format (B,3,N)/(B,C0,N).
    Output is changed to dict: {"p","u","v","w"}, each tensor has shape (B,N).
    — Only performs dimension transpose and channel split; does not change any training strategy/architecture.
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.net = _PN2Reg(**kwargs)

    def forward(
        self,
        xyz_bnc: torch.Tensor,
        feat0_bnc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        xyz_bnc:   (B,N,3)
        feat0_bnc: (B,N,C0)
        Returns: dict{"p","u","v","w"}, each (B,N)
        """
        assert xyz_bnc.dim() == 3 and xyz_bnc.size(-1) == 3, \
            f"xyz must be (B,N,3), got {tuple(xyz_bnc.shape)}"

        # Convert to model input format (B,3,N) / (B,C0,N)
        xyz_bcn = xyz_bnc.transpose(1, 2).contiguous()
        feat0 = None
        if feat0_bnc is not None:
            assert (
                feat0_bnc.dim() == 3
                and feat0_bnc.size(0) == xyz_bnc.size(0)
                and feat0_bnc.size(1) == xyz_bnc.size(1)
            ), (
                "feat0 must align with xyz on (B,N,*), "
                f"got {tuple(feat0_bnc.shape)} vs {tuple(xyz_bnc.shape)}"
            )
            feat0 = feat0_bnc.transpose(1, 2).contiguous()

        # Model output: (B,4,N), channel order [p,u,v,w]
        out_b4n = self.net(xyz_bcn, feat0)  # (B,4,N)
        assert out_b4n.dim() == 3 and out_b4n.size(1) == 4, \
            f"backbone must output (B,4,N), got {tuple(out_b4n.shape)}"

        p = out_b4n[:, 0, :]  # (B,N)
        u = out_b4n[:, 1, :]
        v = out_b4n[:, 2, :]
        w = out_b4n[:, 3, :]

        return {
            "p": p.contiguous(),
            "u": u.contiguous(),
            "v": v.contiguous(),
            "w": w.contiguous(),
        }


class PointTransformerAdapter(nn.Module):
    """
    PointTransformer adapter:
      - Input still uses CGTC unified format (B,N,3)/(B,N,C0)
      - PointTransformerRegressor interface is consistent with PointNet2Regressor:
          input (B,3,N)/(B,C0,N), output (B,4,N) with channel order [p,u,v,w]
      - Only performs dimension transpose and channel split; does not modify training logic.
    """
    def __init__(self, **kwargs):
        super().__init__()
        if _PTReg is None:
            raise ImportError(
                "PointTransformerRegressor is not available. "
                "Please ensure `pointTransformer.py` is in "
                "Rotate.models or models and defines PointTransformerRegressor."
            )
        self.net = _PTReg(**kwargs)

    def forward(
        self,
        xyz_bnc: torch.Tensor,
        feat0_bnc: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        xyz_bnc:   (B,N,3)
        feat0_bnc: (B,N,C0) — optional
        Returns: dict{"p","u","v","w"}, each (B,N)
        """
        assert xyz_bnc.dim() == 3 and xyz_bnc.size(-1) == 3, \
            f"xyz must be (B,N,3), got {tuple(xyz_bnc.shape)}"

        # Convert to PointTransformer interface format (B,3,N)/(B,C0,N)
        xyz_bcn = xyz_bnc.transpose(1, 2).contiguous()
        feat0 = None
        if feat0_bnc is not None:
            assert (
                feat0_bnc.dim() == 3
                and feat0_bnc.size(0) == xyz_bnc.size(0)
                and feat0_bnc.size(1) == xyz_bnc.size(1)
            ), (
                "feat0 must align with xyz on (B,N,*), "
                f"got {tuple(feat0_bnc.shape)} vs {tuple(xyz_bnc.shape)}"
            )
            feat0 = feat0_bnc.transpose(1, 2).contiguous()

        out_b4n = self.net(xyz_bcn, feat0)  # expected (B,4,N)
        assert out_b4n.dim() == 3 and out_b4n.size(1) == 4, \
            f"backbone must output (B,4,N), got {tuple(out_b4n.shape)}"

        p = out_b4n[:, 0, :]
        u = out_b4n[:, 1, :]
        v = out_b4n[:, 2, :]
        w = out_b4n[:, 3, :]

        return {
            "p": p.contiguous(),
            "u": u.contiguous(),
            "v": v.contiguous(),
            "w": w.contiguous(),
        }


def build_backbone(cfg):
    """
    Unified factory. In config:
      models.backbone.name: pointnet2pp_ssg / pointtransformer
      models.backbone.args: {... original hyperparameters ...}

    Returns:
      - PointNet2Adapter or PointTransformerAdapter
      - Unified interface:
          forward(xyz_bnc, feat0_bnc=None) -> dict{"p","u","v","w"}
    """
    name = getattr(getattr(cfg, "models", None), "backbone", None)
    if name is None:
        backbone_name = "pointnet2pp_ssg"
        args = {}
    else:
        backbone_name = getattr(
            cfg.models.backbone, "name", "pointnet2pp_ssg"
        ).lower()
        args = dict(getattr(cfg.models.backbone, "args", {}))

    # ---------------- PointNet++ SSG ----------------
    if backbone_name in ("pointnet2pp_ssg", "pn2", "pointnet2"):
        # Keep consistent with the defaults in pointnet2pp.get_model
        defaults = dict(
            out_channels=4,
            p_drop=0.3,
            npoint1=2048,
            npoint2=512,
            npoint3=128,
            k1=16,
            k2=16,
            k3=16,
            c1=128,
            c2=256,
            c3=512,
            groups_gn=32,
            use_pe=False,
            use_msg=False,
            in_ch0=0,
            p_head_ch=(128, 64),
            uvw_head_ch=(128, 64),
            use_graph_refine=True,
            refine_k=16,
            refine_layers=2,
            refine_hidden=128,
            refine_residual=True,
        )
        defaults.update(args)
        return PointNet2Adapter(**defaults)

    # ---------------- PointTransformer ----------------
    if backbone_name in ("pointtransformer", "point_transformer", "pt", "pt_reg"):
        # Keep consistent with the constructor of PointTransformerRegressor implemented above
        defaults = dict(
            out_channels=4,
            p_drop=0.3,
            dim=128,
            depth=4,
            k_neighbors=16,
            groups_gn=32,
            in_ch0=0,
            p_head_ch=(128, 64),
            uvw_head_ch=(128, 64),
            use_graph_refine=True,
            refine_k=16,
            refine_layers=2,
            refine_hidden=128,
            refine_residual=True,
        )
        defaults.update(args)
        return PointTransformerAdapter(**defaults)

    raise ValueError(f"Unknown backbone: {backbone_name}")
