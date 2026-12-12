"""Point-cloud regression with dynamic EdgeConv neighborhoods."""

import torch
from torch import nn


def _gn(channels: int, groups: int = 32) -> nn.GroupNorm:
    groups = int(groups)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(max(groups, 1), channels)


class Conv1dGNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, groups_gn: int = 32, act: bool = True):
        layers: list[nn.Module] = [
            nn.Conv1d(in_ch, out_ch, 1, bias=False),
            _gn(out_ch, groups_gn),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class Conv2dGNAct(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, groups_gn: int = 32, act: bool = True):
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            _gn(out_ch, groups_gn),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


def _knn_idx(points_bnc: torch.Tensor, k: int) -> torch.Tensor:
    n = points_bnc.size(1)
    k = min(int(k), n)
    with torch.no_grad():
        dist = torch.cdist(points_bnc.float(), points_bnc.float())
        return dist.topk(k=k, dim=-1, largest=False).indices


def _gather_bcn(x_bcn: torch.Tensor, idx_bnk: torch.Tensor) -> torch.Tensor:
    """Index the same neighbors without materializing an N by N gradient."""
    b = x_bcn.shape[0]
    batch = torch.arange(b, device=x_bcn.device)[:, None, None]
    values = x_bcn.transpose(1, 2)[batch, idx_bnk]
    return values.permute(0, 3, 1, 2).contiguous()


def _dict_output(out_b4n: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "p": out_b4n[:, 0, :].contiguous(),
        "u": out_b4n[:, 1, :].contiguous(),
        "v": out_b4n[:, 2, :].contiguous(),
        "w": out_b4n[:, 3, :].contiguous(),
    }


class DualRegressionHead(nn.Module):
    def __init__(
        self,
        in_ch: int,
        p_head_ch: tuple[int, int] = (128, 64),
        uvw_head_ch: tuple[int, int] = (128, 64),
        p_drop: float = 0.3,
        groups_gn: int = 32,
    ):
        super().__init__()
        ph1, ph2 = p_head_ch
        uh1, uh2 = uvw_head_ch
        self.p_head = nn.Sequential(
            Conv1dGNAct(in_ch, ph1, groups_gn),
            nn.Dropout(float(p_drop)),
            Conv1dGNAct(ph1, ph2, groups_gn),
            nn.Conv1d(ph2, 1, 1),
        )
        self.uvw_head = nn.Sequential(
            Conv1dGNAct(in_ch, uh1, groups_gn),
            nn.Dropout(float(p_drop)),
            Conv1dGNAct(uh1, uh2, groups_gn),
            nn.Conv1d(uh2, 3, 1),
        )
        nn.init.zeros_(self.p_head[-1].weight)
        nn.init.zeros_(self.p_head[-1].bias)
        nn.init.zeros_(self.uvw_head[-1].weight)
        nn.init.zeros_(self.uvw_head[-1].bias)

    def forward(self, x_bcn: torch.Tensor) -> dict[str, torch.Tensor]:
        out = torch.cat([self.p_head(x_bcn), self.uvw_head(x_bcn)], dim=1)
        return _dict_output(out)


class EdgeConvBlock(nn.Module):
    """DGCNN core: dynamic graph EdgeConv with max aggregation."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 16, groups_gn: int = 32):
        super().__init__()
        self.k = int(k)
        self.mlp = nn.Sequential(
            Conv2dGNAct(in_ch * 2, out_ch, groups_gn),
            Conv2dGNAct(out_ch, out_ch, groups_gn),
        )

    def forward(self, x_bcn: torch.Tensor) -> torch.Tensor:
        idx = _knn_idx(x_bcn.transpose(1, 2).contiguous(), self.k)
        nbr = _gather_bcn(x_bcn, idx)
        center = x_bcn.unsqueeze(-1).expand_as(nbr)
        edge = torch.cat([center, nbr - center], dim=1)
        return self.mlp(edge).max(dim=-1).values


class DGCNNRegressor(nn.Module):
    def __init__(
        self,
        out_channels: int = 4,
        k: int = 12,
        channels: tuple[int, int, int] = (64, 64, 128),
        emb_dim: int = 192,
        p_drop: float = 0.3,
        groups_gn: int = 32,
        in_ch0: int = 0,
        p_head_ch: tuple[int, int] = (128, 64),
        uvw_head_ch: tuple[int, int] = (128, 64),
    ):
        super().__init__()
        assert out_channels == 4
        c1, c2, c3 = channels
        self.blocks = nn.ModuleList(
            [
                EdgeConvBlock(3 + int(in_ch0), c1, k, groups_gn),
                EdgeConvBlock(c1, c2, k, groups_gn),
                EdgeConvBlock(c2, c3, k, groups_gn),
            ]
        )
        self.fuse = Conv1dGNAct(c1 + c2 + c3, emb_dim, groups_gn)
        self.global_fuse = Conv1dGNAct(emb_dim * 2, emb_dim, groups_gn)
        self.head = DualRegressionHead(
            emb_dim, p_head_ch, uvw_head_ch, p_drop, groups_gn
        )

    def forward(self, xyz_bnc: torch.Tensor, feat0_bnc: torch.Tensor | None = None):
        x = xyz_bnc.transpose(1, 2).contiguous()
        if feat0_bnc is not None:
            x = torch.cat([x, feat0_bnc.transpose(1, 2).contiguous()], dim=1)
        outs = []
        for block in self.blocks:
            x = block(x)
            outs.append(x)
        x = self.fuse(torch.cat(outs, dim=1))
        # DGCNN segmentation-style decoding uses both local EdgeConv features
        # and a global shape descriptor broadcast to every point.
        g = x.max(dim=-1, keepdim=True).values.expand_as(x)
        return self.head(self.global_fuse(torch.cat([x, g], dim=1)))
