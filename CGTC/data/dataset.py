# dataset.py

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


# ====================== Basic I/O ======================
def read_ti(fn: str) -> np.ndarray:
    """
    Read a txt file, skip the header row, split on whitespace, and return a float64 N x D array.
    Expected column order: x y z p u v w.
    """
    data: List[List[str]] = []
    with open(fn, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if i == 0:
                # Skip header row
                continue
            if not line:
                continue
            data.append(line.split())
    if not data:
        return np.empty((0, 0), dtype="float64")
    arr = np.asarray(data, dtype="float64")
    return arr


def read_csv(fn: str) -> np.ndarray:
    """
    Read a headerless out.csv, split rows by comma, and return a float64 N x 2 array.
    Each row: idx, num_points.
    """
    rows = []
    with open(fn, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                a, b = line.split(",")
                _ = float(a) + float(b)  # Basic validation
                rows.append([a, b])
            except Exception:
                continue
    if not rows:
        return np.empty((0, 2), dtype="float64")
    return np.asarray(rows, dtype="float64")


def list_numeric_txt_files(root: str | Path) -> List[Path]:
    """
    List all numerically named .txt files under root, sorted numerically.
    """
    root = Path(root)
    files: List[Path] = []
    for p in root.iterdir():
        if p.is_file() and p.suffix.lower() == ".txt":
            try:
                _ = int(p.stem)
                files.append(p)
            except ValueError:
                pass
    files.sort(key=lambda x: int(x.stem))
    return files


# ====================== Statistics helpers ======================
def norm_data(datapath: str | Path) -> Tuple[np.ndarray, np.ndarray, int, List[int]]:
    """
    Compute directory-level column min/max values, file count, and per-sample point counts.
    Only numerically named txt files are included.
    Returns:
        min_val: D-dimensional
        max_val: D-dimensional
        num_data: number of samples
        num_points: per-sample point-count list
    """
    datapath = Path(datapath)
    txts = list_numeric_txt_files(datapath)
    if not txts:
        # Fallback to avoid downstream failures
        return (np.zeros(7, dtype=np.float64), np.ones(7, dtype=np.float64), 0, [])

    min_val = None
    max_val = None
    num_points: List[int] = []

    for fp in txts:
        arr = read_ti(str(fp))  # NxD
        if arr.size == 0:
            continue
        cur_min = arr.min(axis=0)
        cur_max = arr.max(axis=0)
        if min_val is None:
            min_val = cur_min
            max_val = cur_max
        else:
            min_val = np.minimum(min_val, cur_min)
            max_val = np.maximum(max_val, cur_max)
        num_points.append(arr.shape[0])

    if min_val is None:  # all files are empty
        return (np.zeros(7, dtype=np.float64), np.ones(7, dtype=np.float64), 0, [])

    return (
        np.asarray(min_val, dtype=np.float64),
        np.asarray(max_val, dtype=np.float64),
        len(num_points),
        num_points,
    )


def build_out_csv_from_dir(txt_dir: str | Path, out_csv_path: str | Path) -> None:
    """
    Build a headerless out.csv with idx and num_points from numerically named txt files in txt_dir.
    This prevents the Dataset from reading missing files.
    """
    txt_dir = Path(txt_dir)
    out_csv_path = Path(out_csv_path)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[List[int]] = []
    for fp in list_numeric_txt_files(txt_dir):
        arr = read_ti(str(fp))
        npts = int(arr.shape[0]) if arr.ndim >= 1 else 0
        rows.append([int(fp.stem), npts])

    if not rows:
        raise RuntimeError(
            f"[ERR] {txt_dir} has no usable numerically named txt files."
        )

    df = pd.DataFrame(rows, columns=["idx", "num_points"])
    df.to_csv(out_csv_path, index=False, header=False)
    print(f"[OK] Generated out.csv -> {out_csv_path}(total {len(df)} rows)")


# ====================== Core Dataset ======================
class pointdata(Dataset):
    """
    Read samples according to out.csv entries.
      - Input:data[:,0:3] -> (x,y,z), normalized by the min/max of the sampled point set
      - Return:(3,point_number), (4,point_number) plus per-sample min/max statistics with 14 values
      - Supports robustness and OOD perturbations under controlled random sources for reproducibility
    """

    def __init__(
        self,
        input_path: str,
        out_csv_path: str,
        data_info: dict,
        point_number: int,
        *,
        perturb: Optional[dict] = None,
        deterministic: bool = False,
        base_seed: int = 0,
    ):
        self._input_path = str(input_path)
        self._label_idx_np = read_csv(out_csv_path)  # Nx2(idx,num_points)
        self._data_info = dict(data_info) if data_info is not None else {}
        self.point_number = int(point_number)
        self.deterministic = bool(deterministic)
        self.base_seed = int(base_seed)

        perturb = perturb or {}
        self.subsample_ratio = float(
            np.clip(perturb.get("subsample_ratio", 1.0), 0.0, 1.0)
        )
        self.coord_noise_sigma = float(perturb.get("coord_noise_sigma", 0.0))
        self.field_noise_sigma = float(perturb.get("field_noise_sigma", 0.0))
        self.occlusion_ratio = float(
            np.clip(perturb.get("occlusion_ratio", 0.0), 0.0, 1.0)
        )
        self.occlusion_min = float(
            np.clip(perturb.get("occlusion_min", 0.05), 0.0, 1.0)
        )
        self.occlusion_max = float(
            np.clip(
                max(self.occlusion_min, perturb.get("occlusion_max", 0.25)), 0.0, 1.0
            )
        )
        self.scale_factor = float(perturb.get("scale_factor", 1.0))
        self.rotation_enabled = bool(perturb.get("ood_rotation_enabled", False))
        self.rotation_deg = float(max(0.0, perturb.get("ood_rot_deg", 0.0)))

        # Use an instance-level random generator to avoid multi-process conflicts
        # Training uses an unseeded generator per process; validation can use index-fixed sampling.
        self._rng = np.random.RandomState(seed=None)

        # Available sample count follows the number of out.csv rows
        self._data_info["num_data"] = self._label_idx_np.shape[0]

    def __len__(self) -> int:
        return int(self._data_info["num_data"])

    def __getitem__(self, index: int):
        rng = (
            np.random.RandomState(self.base_seed + int(index))
            if self.deterministic
            else self._rng
        )
        # Read sample index and file
        file_no = int(self._label_idx_np[index, 0])
        path_txt = os.path.join(self._input_path, f"{file_no}.txt")
        data = read_ti(path_txt)  # NxD

        rng.shuffle(data)

        if data.size == 0:
            raise RuntimeError(f"[ERR] Empty sample: {path_txt}")

        # Split inputs and targets
        xyz_full = data[:, 0:3].astype(np.float64)  # (N,3) -> x,y,z
        label_full = data[:, [3, 4, 5, 6]].astype(np.float64)  # (N,4) -> p,u,v,w

        xyz = xyz_full
        label = label_full

        # Occlusion: remove a randomly sampled bounding box
        if self.occlusion_ratio > 0.0 and xyz.shape[0] > 0:
            total_points = xyz.shape[0]
            if total_points <= 1:
                target_remove = 0
            else:
                target_remove = int(np.round(total_points * self.occlusion_ratio))
                target_remove = int(np.clip(target_remove, 1, total_points - 1))

            if target_remove > 0:
                bbox_min = xyz.min(axis=0)
                bbox_max = xyz.max(axis=0)
                span = np.maximum(bbox_max - bbox_min, 1e-6)

                ratio_scale = float(np.cbrt(self.occlusion_ratio))
                ratio_scale = float(
                    np.clip(ratio_scale, self.occlusion_min, self.occlusion_max)
                )
                if self.occlusion_max > self.occlusion_min:
                    jitter = 0.5 * (self.occlusion_max - self.occlusion_min)
                    low = max(self.occlusion_min, ratio_scale - jitter)
                    high = min(self.occlusion_max, ratio_scale + jitter)
                    side_scale = float(rng.uniform(low, high))
                else:
                    side_scale = ratio_scale

                side = span * side_scale
                half = side / 2.0

                center = np.empty(3, dtype=np.float64)
                lower_bounds = bbox_min + half
                upper_bounds = bbox_max - half
                for axis in range(3):
                    low = lower_bounds[axis]
                    high = upper_bounds[axis]
                    if low >= high:
                        center[axis] = 0.5 * (bbox_min[axis] + bbox_max[axis])
                    else:
                        center[axis] = rng.uniform(low, high)

                lo = center - half
                hi = center + half
                lo = np.maximum(lo, bbox_min)
                hi = np.minimum(hi, bbox_max)

                mask = np.all((xyz >= lo) & (xyz <= hi), axis=1)
                removed_idx = np.flatnonzero(mask)
                keep_idx = np.flatnonzero(~mask)

                if removed_idx.size < target_remove and keep_idx.size > 0:
                    extra = rng.choice(
                        keep_idx, size=target_remove - removed_idx.size, replace=False
                    )
                    mask[extra] = True
                elif removed_idx.size > target_remove:
                    restore = rng.choice(
                        removed_idx,
                        size=removed_idx.size - target_remove,
                        replace=False,
                    )
                    mask[restore] = False

                keep = ~mask
                if keep.sum() > 0:
                    xyz = xyz[keep]
                    label = label[keep]

        # Subsample
        if 0.0 < self.subsample_ratio < 1.0 and xyz.shape[0] > 0:
            target = max(1, int(np.floor(xyz.shape[0] * self.subsample_ratio)))
            idx = rng.choice(xyz.shape[0], size=target, replace=False)
            xyz = xyz[idx]
            label = label[idx]

        # Coordinate scaling
        if not np.isclose(self.scale_factor, 1.0):
            xyz = xyz * self.scale_factor

        # Noise
        if self.coord_noise_sigma > 0.0:
            xyz = xyz + rng.normal(0.0, self.coord_noise_sigma, size=xyz.shape)
        if self.field_noise_sigma > 0.0:
            label = label + rng.normal(0.0, self.field_noise_sigma, size=label.shape)

        # OOD rotation
        if self.rotation_enabled and self.rotation_deg > 0.0 and xyz.shape[0] > 0:
            max_rad = np.deg2rad(self.rotation_deg)
            angles = rng.uniform(-max_rad, max_rad, size=3)
            cx, cy, cz = np.cos(angles)
            sx, sy, sz = np.sin(angles)
            rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            rot = rz @ ry @ rx
            xyz = (rot @ xyz.T).T

        n_points = xyz.shape[0]
        if n_points == 0:
            raise RuntimeError(
                f"[ERR] Sample became empty after perturbation: {path_txt}"
            )

        if n_points >= self.point_number:
            idx = np.arange(n_points)
            rng.shuffle(idx)
            idx = idx[: self.point_number]
            xyz = xyz[idx]
            label = label[idx]
        else:
            extra_idx = rng.choice(
                n_points, size=self.point_number - n_points, replace=True
            )
            xyz = np.concatenate([xyz, xyz[extra_idx]], axis=0)
            label = np.concatenate([label, label[extra_idx]], axis=0)

        shuffle_idx = np.arange(self.point_number)
        rng.shuffle(shuffle_idx)
        xyz = xyz[shuffle_idx]
        label = label[shuffle_idx]

        # Per-sample min/max matched to the final sampled point set
        xyz_min = xyz.min(axis=0, keepdims=False)
        xyz_max = xyz.max(axis=0, keepdims=False)
        lab_min = label.min(axis=0, keepdims=False)
        lab_max = label.max(axis=0, keepdims=False)

        xyz_rng = xyz_max - xyz_min
        lab_rng = lab_max - lab_min
        xyz_rng[xyz_rng < 1e-12] = 1.0
        lab_rng[lab_rng < 1e-12] = 1.0

        xyz = (xyz - xyz_min) / xyz_rng
        label = (label - lab_min) / lab_rng

        # Transpose to (C,N)
        xyz = xyz.T.copy()  # (3, n_take)
        label = label.T.copy()  # (4, n_take)

        # Pack per-sample statistics for PINN denormalization
        stats = np.concatenate(
            [
                xyz_min.astype(np.float64),
                xyz_max.astype(np.float64),
                lab_min.astype(np.float64),
                lab_max.astype(np.float64),
            ],
            axis=0,
        )

        # Return float64 arrays for DataLoader
        return (
            xyz.astype(np.float64),
            label.astype(np.float64),
            stats.reshape(-1).astype(np.float64),
        )
