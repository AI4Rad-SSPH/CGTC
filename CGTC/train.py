# -*- coding: utf-8 -*-
"""
python CGTC/train.py \
  --cfg CGTC/configs/default.yaml \
  --root . \
  --case ICA_ste \
  --tag demo \
  --device cuda:0 \
  --pts 4096 \
  --batch 8 \
  --workers 4
"""

from __future__ import annotations
import os
import yaml
import torch
import pickle
import random
import numpy as np
from types import SimpleNamespace as NS
from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from CGTC.models.backbone import build_backbone

from CGTC.training.trainer import Trainer
from CGTC.training.utils import ensure_dir, plot_training_curves
from CGTC.data.dataset import pointdata, norm_data, build_out_csv_from_dir


DEFAULT_CFG_PATH = Path(__file__).resolve().parent / "configs" / "default.yaml"


# ----------------- config loading and normalization -----------------
def dict2ns(d):
    """Recursively convert dict -> SimpleNamespace; keep non-dict types unchanged."""
    if isinstance(d, dict):
        return NS(**{k: dict2ns(v) for k, v in d.items()})
    return d


def ns2dict(ns):
    """Recursively convert SimpleNamespace -> dict; return other types unchanged."""
    if isinstance(ns, NS):
        return {k: ns2dict(getattr(ns, k)) for k in vars(ns)}
    return ns


def load_cfg(yaml_path: str) -> Any:
    with open(yaml_path, "r") as f:
        cfg = dict2ns(yaml.safe_load(f))
    # Normalize: ensure models.backbone.args is a dict to avoid dict() errors in build_backbone
    if hasattr(cfg, "models") and hasattr(cfg.models, "backbone"):
        if hasattr(cfg.models.backbone, "args"):
            args_obj = cfg.models.backbone.args
            if isinstance(args_obj, NS):
                cfg.models.backbone.args = ns2dict(args_obj)
    return cfg


# ----------------- path organization -----------------
def make_paths(root: Path, case: str, tag: str) -> NS:
    tmp_root = root / "results" / "temp_results" / case / tag
    data_root = root / "data" / "dataset" / case
    paths = NS(
        # data
        train_txt=data_root / "train",
        val_txt=data_root / "test",
        train_tmp=tmp_root / "dataset_temp_results" / "train",
        val_tmp=tmp_root / "dataset_temp_results" / "test",
        train_csv=tmp_root / "dataset_temp_results" / "train" / "out.csv",
        val_csv=tmp_root / "dataset_temp_results" / "test" / "out_test.csv",
        train_pkl=tmp_root / "dataset_temp_results" / "train" / "data.pkl",
        val_pkl=tmp_root / "dataset_temp_results" / "test" / "test_data.pkl",
        # outputs
        save_dir=tmp_root / "weight",
        weight_dir=tmp_root / "weight",
        final_reco=tmp_root / "weight" / "final_reco.pth",
        csv_path=tmp_root / "train_val_metrics.csv",
        curve_dir=tmp_root / "curves",
        curve_png=tmp_root / "curves" / "loss_curve.png",
    )
    # Create base directories
    for d in [paths.train_tmp, paths.val_tmp, paths.save_dir, paths.curve_dir]:
        ensure_dir(d)
    return paths


# ----------------- data preparation -----------------
def ensure_info(txt_dir: Path, pkl_path: Path):
    if not pkl_path.exists():
        min_val, max_val, num_data, num_points = norm_data(str(txt_dir))
        pkl_path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(
            {
                "input_min": min_val,
                "input_max": max_val,
                "num_data": num_data,
                "num_points": num_points,
            },
            open(pkl_path, "wb"),
        )


def build_datasets(
    paths: NS, points_per_sample: int, *, perturb_train=None, perturb_val=None
):
    # out.csv
    if not paths.train_csv.exists():
        build_out_csv_from_dir(paths.train_txt, paths.train_csv)
    if not paths.val_csv.exists():
        build_out_csv_from_dir(paths.val_txt, paths.val_csv)
    # data.pkl
    ensure_info(paths.train_txt, paths.train_pkl)
    ensure_info(paths.val_txt, paths.val_pkl)
    # load info
    train_info = pickle.load(open(paths.train_pkl, "rb"))
    val_info = pickle.load(open(paths.val_pkl, "rb"))

    # datasets
    ds_train = pointdata(
        str(paths.train_txt),
        str(paths.train_csv),
        train_info,
        int(points_per_sample),
        perturb=perturb_train,
    )
    ds_val = pointdata(
        str(paths.val_txt),
        str(paths.val_csv),
        val_info,
        int(points_per_sample),
        perturb=perturb_val,
    )
    return ds_train, ds_val, train_info, val_info


# ----------------- random seed -----------------
def set_seed(seed: int = 2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _make_worker_init_fn(base_seed: int):
    def _worker_init(worker_id: int):
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _worker_init


# ----------------- main pipeline -----------------
def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", type=str, default=str(DEFAULT_CFG_PATH),
                    help="Path to the YAML config file")
    ap.add_argument("--root", type=str, required=True,
                    help="Project root directory (contains data/ and results/)")
    ap.add_argument("--case", type=str, required=True, help="e.g., C1")
    ap.add_argument("--tag", type=str, required=True, help="e.g., cgtc_test")
    # overrides
    ap.add_argument("--device", type=str, default=None, help="e.g., cuda:0")
    ap.add_argument("--pts", type=int, default=None, help="Points per sample (override YAML)")
    ap.add_argument("--batch", type=int, default=2, help="batch size")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    ap.add_argument("--seed", type=int, default=2025, help="random seed")

    # ========= multi-objective gradient solver (PCGrad / CAGrad) related =========
    ap.add_argument(
        "--mo_solver",
        type=str,
        default=None,
        choices=["sum", "pcgrad", "cagrad"],
        help="multi-objective gradient solver (default sum = plain weighted sum)",
    )
    ap.add_argument(
        "--cagrad_alpha",
        type=float,
        default=None,
        help="Interpolation factor between mean grad and min-norm grad in CAGrad (0~1, default 0.5)",
    )

    # Robust / OOD perturbation controls
    ap.add_argument("--subsample_ratio", type=float, default=None)
    ap.add_argument("--coord_noise_sigma", type=float, default=None)
    ap.add_argument("--field_noise_sigma", type=float, default=None)
    ap.add_argument("--occlusion_ratio", type=float, default=None)
    ap.add_argument("--occlusion_min", type=float, default=None)
    ap.add_argument("--occlusion_max", type=float, default=None)
    ap.add_argument("--scale_factor", type=float, default=None)
    ap.add_argument("--ood_rotation", action="store_true", help="Enable out-of-distribution rotation for training data")
    ap.add_argument("--ood_rot_deg", type=float, default=None)
    # Separate control for validation/test
    ap.add_argument(
        "--apply_to_val",
        action="store_true",
        help="Apply the training perturbations to the validation set as well",
    )
    ap.add_argument(
        "--apply_to_test",
        action="store_true",
        help="Apply the training perturbations to the test set as well",
    )
    ap.add_argument("--val_subsample_ratio", type=float, default=None)
    ap.add_argument("--val_coord_noise_sigma", type=float, default=None)
    ap.add_argument("--val_field_noise_sigma", type=float, default=None)
    ap.add_argument("--val_occlusion_ratio", type=float, default=None)
    ap.add_argument("--val_occlusion_min", type=float, default=None)
    ap.add_argument("--val_occlusion_max", type=float, default=None)
    ap.add_argument("--val_scale_factor", type=float, default=None)
    ap.add_argument("--val_ood_rotation", action="store_true", help="Validation-set OOD rotation")
    ap.add_argument("--val_ood_rot_deg", type=float, default=None)
    ap.add_argument("--test_subsample_ratio", type=float, default=None)
    ap.add_argument("--test_coord_noise_sigma", type=float, default=None)
    ap.add_argument("--test_field_noise_sigma", type=float, default=None)
    ap.add_argument("--test_occlusion_ratio", type=float, default=None)
    ap.add_argument("--test_occlusion_min", type=float, default=None)
    ap.add_argument("--test_occlusion_max", type=float, default=None)
    ap.add_argument("--test_scale_factor", type=float, default=None)
    ap.add_argument("--test_ood_rotation", action="store_true", help="Test-set OOD rotation")
    ap.add_argument("--test_ood_rot_deg", type=float, default=None)
    args = ap.parse_args()

    # load config
    cfg = load_cfg(args.cfg)

    # override device/pts
    if args.device is not None:
        cfg.train.device = args.device
    if args.pts is not None:
        # If cfg does not define data_points, this is only used for passing args within main
        cfg.data_points = int(args.pts)

    # ========= write multi-objective gradient solver config into cfg.mo =========
    if not hasattr(cfg, "mo"):
        cfg.mo = NS()

    # solver type: sum / pcgrad / cagrad
    if args.mo_solver is not None:
        cfg.mo.solver = args.mo_solver
    else:
        if not hasattr(cfg.mo, "solver"):
            cfg.mo.solver = "sum"

    # CAGrad alpha (0~1; larger => more "conflict-avoiding")
    if args.cagrad_alpha is not None:
        cfg.mo.cagrad_alpha = float(args.cagrad_alpha)
    else:
        if not hasattr(cfg.mo, "cagrad_alpha"):
            cfg.mo.cagrad_alpha = 0.5

    # Robust/perturbation parameter parsing
    robust_cfg = {}
    if hasattr(cfg, "robust"):
        robust_cfg = ns2dict(cfg.robust)
    perturb_keys = [
        "subsample_ratio",
        "coord_noise_sigma",
        "field_noise_sigma",
        "occlusion_ratio",
        "occlusion_min",
        "occlusion_max",
        "scale_factor",
    ]

    base_rotation = robust_cfg.get("ood_rotation", {}) if isinstance(robust_cfg, dict) else {}
    base_apply_val = bool(robust_cfg.get("apply_to_val", False)) if isinstance(robust_cfg, dict) else False
    base_apply_test = bool(robust_cfg.get("apply_to_test", False)) if isinstance(robust_cfg, dict) else False

    def build_split(prefix: str, *, inherit: dict | None, apply_flag: bool) -> dict:
        target: dict = {}
        if inherit:
            target.update(inherit)
        # merge default config
        for key in perturb_keys:
            if prefix == "":
                base_val = robust_cfg.get(key) if isinstance(robust_cfg, dict) else None
            else:
                base_val = (
                    target.get(key) if apply_flag
                    else robust_cfg.get(key) if isinstance(robust_cfg, dict)
                    else None
                )
            cli_name = f"{prefix}{key}" if prefix else key
            cli_val = getattr(args, cli_name, None)
            if cli_val is not None:
                target[key] = cli_val
            elif key not in target and base_val is not None:
                target[key] = base_val
        # rotation
        if prefix == "":
            rot_enabled = bool(base_rotation.get("enabled", False))
            if getattr(args, "ood_rotation"):
                rot_enabled = True
            rot_deg = float(base_rotation.get("max_deg", 0.0))
            if args.ood_rot_deg is not None:
                rot_deg = args.ood_rot_deg
        else:
            inherited = inherit.get("ood_rotation_enabled", False) if inherit else False
            rot_enabled = bool(inherited) if apply_flag else bool(base_rotation.get("enabled", False))
            if getattr(args, f"{prefix}ood_rotation"):
                rot_enabled = True
            rot_deg = inherit.get("ood_rot_deg", base_rotation.get("max_deg", 0.0)) if inherit else base_rotation.get("max_deg", 0.0)
            cli_deg = getattr(args, f"{prefix}ood_rot_deg", None)
            if cli_deg is not None:
                rot_deg = cli_deg
        target["ood_rotation_enabled"] = bool(rot_enabled)
        target["ood_rot_deg"] = float(rot_deg)
        return target

    train_perturb = build_split("", inherit={}, apply_flag=True)

    val_override_present = any(
        getattr(args, f"val_{k}") is not None for k in perturb_keys
    ) or args.val_ood_rotation or (args.val_ood_rot_deg is not None)
    apply_to_val = base_apply_val or args.apply_to_val or val_override_present
    val_inherit = train_perturb if apply_to_val else {}
    val_perturb = build_split("val_", inherit=val_inherit, apply_flag=apply_to_val)
    if not apply_to_val and not val_override_present:
        val_perturb = {}

    test_override_present = any(
        getattr(args, f"test_{k}") is not None for k in perturb_keys
    ) or args.test_ood_rotation or (args.test_ood_rot_deg is not None)
    apply_to_test = base_apply_test or args.apply_to_test or test_override_present
    test_inherit = train_perturb if apply_to_test else {}
    test_perturb = build_split("test_", inherit=test_inherit, apply_flag=apply_to_test)
    if not apply_to_test and not test_override_present:
        test_perturb = {}

    # locate and prepare
    ROOT = Path(args.root)
    paths = make_paths(ROOT, args.case, args.tag)

    # random seed
    set_seed(args.seed)

    # DataLoader options
    PTS = int(args.pts if args.pts is not None else 16384)
    BATCH_SIZE = int(args.batch)
    NUM_WORKERS = int(args.workers)
    pin = (str(cfg.train.device).startswith("cuda") and torch.cuda.is_available())

    # datasets
    ds_train, ds_val, train_info, val_info = build_datasets(
        paths,
        PTS,
        perturb_train=train_perturb if train_perturb else None,
        perturb_val=val_perturb if val_perturb else None,
    )

    loader_kwargs = dict(
        num_workers=NUM_WORKERS,
        pin_memory=pin,
        persistent_workers=(NUM_WORKERS > 0),
        worker_init_fn=_make_worker_init_fn(args.seed),
    )
    if NUM_WORKERS > 0:
        loader_kwargs["prefetch_factor"] = 2
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True, **loader_kwargs)
    dl_val = DataLoader(ds_val, batch_size=BATCH_SIZE, shuffle=False, **loader_kwargs)

    # Build backbone & teacher (keep args as dict)
    robust_meta = {
        "train": train_perturb,
        "val": val_perturb,
        "test": test_perturb,
    }
    if not hasattr(cfg, "runtime"):
        cfg.runtime = NS()
    cfg.runtime.robust = dict2ns(robust_meta)
    cfg.runtime.seed = args.seed

    mcfg = NS()
    mcfg.models = cfg.models
    if hasattr(mcfg.models.backbone, "args") and isinstance(mcfg.models.backbone.args, NS):
        # double safety: if load_cfg didn't restore args to dict, convert again here
        def _ns2dict(ns):
            return {
                k: _ns2dict(getattr(ns, k)) if isinstance(getattr(ns, k), NS) else getattr(ns, k)
                for k in vars(ns)
            }

        mcfg.models.backbone.args = _ns2dict(mcfg.models.backbone.args)

    model = build_backbone(mcfg).to(cfg.train.device)
    teacher = build_backbone(mcfg).to(cfg.train.device) if getattr(cfg.teacher, "use", False) else None

    print(f"[INFO] device={cfg.train.device}")
    total = sum(p.numel() for p in model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[INFO] params: {total:.2f}M (trainable {trainable:.2f}M)")

    # Trainer
    def _extract_norm_cfg(info):
        base = {
            "rho": float(getattr(cfg.pinn, "rho", 1.0)),
            "nu_eff": float(getattr(cfg.pinn, "nu_eff", 0.0)),
        }
        if not info:
            return base
        inp_min = info.get("input_min")
        inp_max = info.get("input_max")
        if inp_min is None or inp_max is None:
            return base
        inp_min = [float(x) for x in inp_min]
        inp_max = [float(x) for x in inp_max]
        if len(inp_min) >= 7 and len(inp_max) >= 7:
            base.update(
                {
                    "x_min": inp_min[0:3],
                    "x_max": inp_max[0:3],
                    "y_min": inp_min[3:7],
                    "y_max": inp_max[3:7],
                }
            )
        return base

    pinn_norm_cfg = _extract_norm_cfg(train_info)
    trainer = Trainer(model, teacher, cfg, pinn_norm_cfg=pinn_norm_cfg, robust_meta=robust_meta)
    hist = trainer.run(dl_train, dl_val, paths, cfg)

    # training curves
    plot_training_curves(
        hist,
        paths.curve_dir,
        paths.curve_png,
        calib_epoch=max(5, cfg.pinn.warmup + getattr(cfg.pinn, "calib_delay", 5)),
        calib_mult=cfg.pinn.calib_mult,
        div_target=cfg.pinn.div_target,
    )

    print("\n[OK] Training finished:")
    print(f"  - metrics CSV : {paths.csv_path}")
    print(f"  - curves PNG  : {paths.curve_png}")
    print(f"  - weights dir : {paths.save_dir}")
    print(f"  - final_reco  : {paths.final_reco}")


if __name__ == "__main__":
    # Ensure the package root is in PYTHONPATH (for absolute imports)
    os.environ.setdefault("PYTHONPATH", str(Path(__file__).resolve().parent))
    main()
