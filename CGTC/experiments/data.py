"""Frozen independent cases and legacy sampled-case normalization."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..models.pinn import _knn_indices, _least_squares_grad
from .operators import grid_residual, submitted_continuity
from .prepare import read_table


@lru_cache(maxsize=128)
def cached_table(path):
    return read_table(path)


class CaseDataset(Dataset):
    def __init__(self, root, records, seed, split):
        self.root = root
        self.records = sorted(records, key=lambda r: int(Path(r).stem))
        self.seed, self.split, self.epoch = seed, split, 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        # The reference loader skips the first numeric row even in headerless tables.
        table = cached_table(self.root / self.records[index])[1:]
        if len(table) < 4096:
            raise ValueError("case requires 4096 distinct source points")
        state = (
            self.seed + index
            if self.split != "train"
            else int(
                np.random.SeedSequence([self.seed, self.epoch, index]).generate_state(
                    1
                )[0]
            )
        )
        rng = np.random.RandomState(state)
        order = np.arange(len(table))
        rng.shuffle(order)
        second = np.arange(len(table))
        rng.shuffle(second)
        ids = order[second[:4096]]
        last = np.arange(4096)
        rng.shuffle(last)
        ids = ids[last]
        values = np.array(table[ids], dtype=np.float64, copy=True)
        low, high = values.min(0), values.max(0)
        span = high - low
        span[span < 1e-12] = 1.0
        normalized = (values - low) / span
        return {
            "xyz": torch.tensor(normalized[:, :3].T, dtype=torch.float32),
            "physical_xyz": torch.tensor(values[:, :3].T, dtype=torch.float64),
            "target": torch.tensor(normalized[:, 3:7].T, dtype=torch.float32),
            "stats": {
                "x_min": torch.tensor(low[:3]),
                "x_span": torch.tensor(high[:3] - low[:3]),
                "y_min": torch.tensor(low[3:7]),
                "y_span": torch.tensor(high[3:7] - low[3:7]),
            },
        }


class PDEView(Dataset):
    def __init__(self, root, paths):
        self.root = root
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        data = pde_arrays(self.root / path)
        coordinates = data["coordinates"].copy()
        coordinates[:, 0] = (coordinates[:, 0] + 1) / 2
        condition = data["condition"].astype("float32")
        features = np.concatenate(
            [data["initial_values"], np.broadcast_to(condition, (4096, 11))], axis=1
        )
        if not data["label_mask"].all():
            raise ValueError("all 4096 labels required")
        return {
            "xyz": torch.from_numpy(coordinates),
            "features": torch.from_numpy(features.copy()),
            "target": torch.from_numpy(data["labels"].copy()),
            "label_mask": torch.from_numpy(data["label_mask"].copy()),
            "grid_index": torch.from_numpy(data["grid_index"].astype("int64")),
        }


@lru_cache(maxsize=550)
def pde_arrays(path):
    """Store decoded queries for repeated epochs."""
    with np.load(path, allow_pickle=False) as d:
        return {key: d[key].copy() for key in d.files}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def hist_jsd(pred, ref, bins=80, lo=0.0, hi=math.sqrt(3)):
    p = (
        np.histogram(np.clip(pred, lo, hi), bins=bins, range=(lo, hi))[0].astype(float)
        + 1e-12
    )
    q = (
        np.histogram(np.clip(ref, lo, hi), bins=bins, range=(lo, hi))[0].astype(float)
        + 1e-12
    )
    p /= p.sum()
    q /= q.sum()
    m = (p + q) / 2
    return float((np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))) / 2)


def status(jsd, mass):
    if jsd > 0.20 or mass > 0.30:
        return "Collapsed"
    return "Stable" if jsd <= 0.05 and mass <= 0.1 else "Degraded"


def physical_divergence(xyz, prediction, stats, physical_xyz=None):
    """Submitted evaluation MLS in physical coordinates, all 4096 queries."""
    positions = (
        (xyz.double() * stats["x_span"][:, :, None] + stats["x_min"][:, :, None])
        .transpose(1, 2)
        .float()
    )
    if physical_xyz is not None:
        positions = physical_xyz.transpose(1, 2).float()
    raw = (
        prediction.double() * stats["y_span"][:, :, None] + stats["y_min"][:, :, None]
    ).float()
    out = []
    for b in range(len(xyz)):
        query = positions[b : b + 1]
        idx = _knn_indices(query, query, 24)
        g = [
            _least_squares_grad(
                query, query, raw[b : b + 1, c + 1], idx, ridge=1e-6, ridge_retry=3
            )
            for c in range(3)
        ]

        out.append(sum(g[c][..., c] for c in range(3)).reshape(-1))
    return torch.cat(out)


class Task:
    def __init__(self, root, manifest, device):
        self.name = manifest["task"]
        self.seed = manifest["seed"]
        self.device = torch.device(device)
        self.normalization = manifest["normalization"]
        self.data_id = digest(manifest)
        self.datasets = {}
        for split, records in manifest["splits"].items():
            if self.name == "aneumo":
                dataset = CaseDataset(root, records, self.seed, split)
            else:
                dataset = PDEView(root, records)
            self.datasets[split] = dataset

    def loader(self, split, epoch=0):
        if split == "train":
            self.datasets[split].epoch = epoch
        return DataLoader(
            self.datasets[split],
            batch_size=8,
            shuffle=split == "train",
            drop_last=split == "train",
            num_workers=0,
            pin_memory=self.device.type == "cuda",
            generator=torch.Generator().manual_seed(self.seed + epoch),
        )

    def fields(self, model, batch, physics=True):
        if self.name == "aneumo":
            xyz = batch["xyz"].to(self.device)
            target = batch["target"].to(self.device)
            st = {k: v.to(self.device) for k, v in batch["stats"].items()}
            outputs = model(xyz.transpose(1, 2).contiguous())
            pred = torch.stack([outputs[x] for x in ["p", "u", "v", "w"]], 1)
            raw = pred.double() * st["y_span"][:, :, None] + st["y_min"][:, :, None]
            loss, res = (
                submitted_continuity(
                    xyz, pred, {k: v.float() for k, v in st.items()}, 4096
                )
                if physics
                else (None, None)
            )
        else:
            xyz = batch["xyz"].to(self.device)
            feat = batch["features"].to(self.device)
            truth = batch["target"].squeeze(-1).to(self.device)
            if not bool(batch["label_mask"].all()):
                raise ValueError("all PDE labels required")
            pred = model(xyz, feat)["u"]
            target = (truth - self.normalization["minimum"]) / self.normalization[
                "span"
            ]
            raw = pred * self.normalization["span"] + self.normalization["minimum"]
            res = (
                grid_residual(
                    raw, batch["grid_index"].to(self.device), feat[:, 0, 1:], self.name
                )
                if physics
                else None
            )
            loss = res.square().mean() if res is not None else None
        if pred.shape[-1] != 4096 or target.shape != pred.shape:
            raise ValueError("invalid prediction/target shape")
        if res is not None and res.numel() != pred.shape[0] * 4096:
            raise ValueError("physical query count differs from 4096")
        return pred, target, raw, res, loss

    def objectives(self, model, batch, physics=True):
        pred, target, _, _, loss = self.fields(model, batch, physics)
        return (pred - target).square().mean(), loss

    def evaluate(self, model, split, full=False):
        if split == "test" and not getattr(self, "test_authorized", False):
            raise RuntimeError("test read before selection freeze")
        mode = model.training
        model.eval()
        errors = []
        raw_errors = []
        residuals = []
        losses = []
        speeds = []
        truth_speeds = []
        offset = 0
        objective_sum = 0.0
        objective_points = 0
        raw_square = 0.0
        reference_square = 0.0
        try:
            with torch.no_grad():
                for batch in self.loader(split):
                    pred, target, raw, res, loss = self.fields(
                        model, batch, physics=split != "train_reference"
                    )
                    err = (pred - target).abs()
                    objective_sum += float((pred - target).double().square().sum())
                    objective_points += pred.numel()
                    if self.name == "aneumo":
                        st = {k: v.to(self.device) for k, v in batch["stats"].items()}
                        reference = (
                            target.double() * st["y_span"][:, :, None]
                            + st["y_min"][:, :, None]
                        )
                        errors.append(err.double().sum((0, 2)).cpu().numpy())
                        raw_errors.append(
                            (raw - reference).abs().sum((0, 2)).cpu().numpy()
                        )
                        ps, ts = pred[:, 1:].norm(dim=1), target[:, 1:].norm(dim=1)
                        if full:
                            residuals.append(
                                physical_divergence(
                                    batch["xyz"].to(self.device),
                                    pred,
                                    st,
                                    batch["physical_xyz"].to(self.device),
                                )
                                .cpu()
                                .numpy()
                            )
                    else:
                        reference = (
                            target * self.normalization["span"]
                            + self.normalization["minimum"]
                        )
                        errors.append(np.array([float(err.double().sum())]))
                        raw_errors.append(
                            np.array([float((raw - reference).abs().double().sum())])
                        )
                        ps, ts = raw, reference
                    chosen = slice(1, None) if self.name == "aneumo" else slice(None)
                    raw_difference = (
                        raw[:, chosen] - reference[:, chosen]
                        if self.name == "aneumo"
                        else raw - reference
                    )
                    raw_reference = (
                        reference[:, chosen] if self.name == "aneumo" else reference
                    )
                    raw_square += float(raw_difference.double().square().sum())
                    reference_square += float(raw_reference.double().square().sum())
                    if res is not None:
                        if self.name != "aneumo" or not full:
                            residuals.append(res.cpu().numpy().reshape(-1))
                        losses.append((float(loss), pred.shape[0]))
                    speeds.append(ps.cpu().numpy().reshape(-1))
                    truth_speeds.append(ts.cpu().numpy().reshape(-1))
                    offset += pred.shape[0] * 4096
        finally:
            model.train(mode)
        e = np.sum(errors, 0) / offset
        raw_e = np.sum(raw_errors, 0) / offset
        p = np.concatenate(speeds)
        t = np.concatenate(truth_speeds)
        rr = np.concatenate(residuals) if residuals else np.zeros(0)
        primary = float(e[1:].mean()) if self.name == "aneumo" else float(e[0])
        jsd = (
            hist_jsd(p, t)
            if self.name == "aneumo"
            else hist_jsd(
                p, t, lo=self.normalization["minimum"], hi=self.normalization["maximum"]
            )
        )
        mass = float(np.mean(p < 0.2)) if self.name == "aneumo" else None
        result = {
            "primary_error": primary,
            "primary_objective": objective_sum / max(objective_points, 1),
            "v_mae": primary if self.name == "aneumo" else None,
            "u_mae": primary if self.name != "aneumo" else None,
            "p_mae": float(e[0]) if self.name == "aneumo" else None,
            "source_unit_mae": float(raw_e[1:].mean())
            if self.name == "aneumo"
            else float(raw_e[0]),
            "physical_pressure_mae": float(raw_e[0]) if self.name == "aneumo" else None,
            "physics_mse": sum(v * n for v, n in losses) / sum(n for _, n in losses)
            if losses
            else None,
            "physics_p95": float(np.quantile(np.abs(rr), 0.95)) if len(rr) else None,
            "lp95_units": "physical_continuity"
            if self.name == "aneumo" and full
            else "training_residual_units",
            "JSD": jsd,
            "M_0.2": mass,
            "Status": status(jsd, mass) if mass is not None else "N/A",
            "cases": offset // 4096,
            "points": offset,
            "physics_queries_per_case": 4096 if losses else 0,
            "relative_L2": math.sqrt(raw_square / max(reference_square, 1e-24)),
            "test_label_range_used_for_normalization": self.name == "aneumo",
        }
        return result
