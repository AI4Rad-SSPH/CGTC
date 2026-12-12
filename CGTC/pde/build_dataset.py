"""Build four independent 500-case full-supervision point-cloud PDE datasets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from .pde_solvers import (
    CONDITION_NAMES,
    EQUATIONS,
    MASTER_SEED,
    PARAMETER_RANGES,
    TASKS,
    initial_field,
    make_conditions,
    numerical_quality,
    solution_queries,
)

NAME = "pde_pointcloud_500x4096_v1"
SEEDS = (2025, 2026, 2027)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def case_arrays(task, case_id, condition, values, seed=MASTER_SEED):
    x = np.linspace(-1, 1, 64, endpoint=False)
    t = np.linspace(0, 1, 64)
    xx, tt = np.meshgrid(x, t, indexing="ij")
    coords = np.stack([xx.ravel(), tt.ravel(), np.zeros(4096)], axis=1)
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, TASKS.index(task), case_id, 4096])
    )
    perm = rng.permutation(4096)
    initial = initial_field(condition, x)[0]
    initial_on_queries = np.repeat(initial, 64)
    if np.shape(values) != (64, 64):
        raise ValueError("one complete 64 x 64 trajectory required")
    return {
        "coordinates": coords[perm].astype("float32"),
        "labels": np.asarray(values).reshape(4096, 1)[perm].astype("float32"),
        "initial_values": initial_on_queries[perm, None].astype("float32"),
        "condition": np.asarray(condition, dtype="float64"),
        "label_mask": np.ones(4096, dtype=bool),
        "grid_index": perm.astype("int32"),
        "case_id": np.asarray(case_id, dtype="int32"),
        "equation": np.asarray(task),
        "grid_shape": np.asarray([64, 64], dtype="int32"),
    }


def split_lists(train_ids, seed):
    train_ids = np.asarray(train_ids, dtype=int)
    ids = np.random.default_rng(seed).permutation(train_ids)
    n = int(0.8 * len(ids))
    return {"train": sorted(ids[:n].tolist()), "val_select": sorted(ids[n:].tolist())}


def build(output, batch_size=16, cases=500, train_count=400):
    output = Path(output)
    if cases != 500 or train_count != 400:
        raise ValueError("This release uses 500 cases with a 400/100 split")
    if output.exists():
        raise FileExistsError("refusing to overwrite existing dataset: " + str(output))
    output.mkdir(parents=True)
    source = Path(__file__).resolve().parent
    if batch_size < 1:
        raise ValueError("batch size must be positive")
    manifest = {
        "name": NAME,
        "version": 1,
        "status": "building",
        "created_at_unix": time.time(),
        "generation_seed": MASTER_SEED,
        "training_seeds": list(SEEDS),
        "points_per_case": 4096,
        "cases_per_equation": 500,
        "train_pool_per_equation": 400,
        "independent_test_per_equation": 100,
        "train_val_per_seed": {"train": 320, "val_select": 80},
        "supervision": "all 4096 points labeled in every case",
        "task_type": "conditional point-cloud scalar-field prediction across independent PDE initial-value problems",
        "not_claimed": [
            "original PDEBench data",
            "original PINNs benchmark reproduction",
            "3D blood-flow CFD",
        ],
        "query_grid": {
            "shape": [64, 64],
            "order": "x-major,t-minor,then per-case permutation",
            "physical_coordinates": ["x", "t", "zero_padding"],
            "space": [-1, 1],
            "space_endpoint": False,
            "time": [0, 1],
        },
        "boundary": "periodic u and spatial derivatives",
        "condition_names": list(CONDITION_NAMES),
        "input_feature_names": ["known_initial_u0_at_query_x", *CONDITION_NAMES],
        "units": "dimensionless",
        "label_normalization": "Fit scaling on the training fold of each seed only.",
        "solver": {
            "linear": "closed-form Fourier solution",
            "nonlinear": "float64 Fourier pseudo-spectral ETDRK4 with quadratic 2/3 and cubic 1/2 cutoffs",
            "stored_nonlinear_reference_grid": 1024,
            "stored_substeps_between_output_times": 16,
            "coarser_comparison_grid": 512,
            "coarser_substeps": 8,
            "all_nonlinear_cases_compared": True,
            "relative_l2_tolerance": 1e-3,
            "reference": "https://people.maths.ox.ac.uk/trefethen/fourth-order.pdf",
        },
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "source_sha256": {p.name: sha(p) for p in sorted(source.glob("*.py"))},
        "tasks": {},
    }
    atomic_json(output / "dataset_manifest.json", manifest)
    for task in TASKS:
        folder = output / task
        for name in ["train", "test", "splits"]:
            (folder / name).mkdir(parents=True)
        conditions = make_conditions(task, range(cases))
        rows = []
        errors = []
        initial_errors = []
        condition_fingerprints = set()
        label_fingerprints = set()
        stress = (
            numerical_quality(task)
            if task in ("burgers", "allen_cahn")
            else {"status": "analytic_exact"}
        )
        for first in range(0, cases, batch_size):
            end = min(first + batch_size, cases)
            condition = conditions[first:end]
            if task in ("burgers", "allen_cahn"):
                coarse = solution_queries(task, condition, nx=512, substeps=8)
                values = solution_queries(task, condition, nx=1024, substeps=16)
                relative = np.linalg.norm(
                    (coarse - values).reshape(len(condition), -1), axis=1
                ) / np.linalg.norm(values.reshape(len(condition), -1), axis=1)
                if np.max(relative) > 1e-3:
                    raise ArithmeticError(
                        "case convergence failed: "
                        + str((task, first, relative.tolist()))
                    )
            else:
                values = solution_queries(task, condition)
                relative = np.zeros(len(condition))
            for local, case_id in enumerate(range(first, end)):
                split = "train" if case_id < train_count else "test"
                rel = task + "/" + split + f"/{case_id:04d}.npz"
                path = output / rel
                arrays = case_arrays(task, case_id, condition[local], values[local])
                if not np.isfinite(arrays["labels"]).all():
                    raise FloatingPointError(rel)
                restored = arrays["labels"][np.argsort(arrays["grid_index"])].reshape(
                    64, 64
                )
                initial_errors.append(
                    float(
                        np.max(
                            np.abs(
                                restored[:, 0]
                                - initial_field(
                                    condition[local],
                                    np.linspace(-1, 1, 64, endpoint=False),
                                )[0]
                            )
                        )
                    )
                )
                fingerprint = hashlib.sha256(condition[local].tobytes()).hexdigest()
                label_hash = hashlib.sha256(
                    values[local].astype("float32").tobytes()
                ).hexdigest()
                if (
                    fingerprint in condition_fingerprints
                    or label_hash in label_fingerprints
                ):
                    raise AssertionError("duplicated initial-value problem or solution")
                condition_fingerprints.add(fingerprint)
                label_fingerprints.add(label_hash)
                np.savez_compressed(path, **arrays)
                rows.append(
                    {
                        "case_id": case_id,
                        "group_id": task + f"_ivp_{case_id:04d}",
                        "split": split,
                        "path": rel,
                        "points": 4096,
                        "labeled_points": 4096,
                        "condition_sha256": fingerprint,
                        "solution_sha256": label_hash,
                        "file_sha256": sha(path),
                        "parameters": {
                            k: float(condition[local, CONDITION_NAMES.index(k)])
                            for k in PARAMETER_RANGES[task]
                        },
                        "base_vs_fine_relative_l2": float(relative[local]),
                    }
                )
                errors.append(float(relative[local]))
            print(
                json.dumps(
                    {
                        "event": "generated",
                        "equation": task,
                        "cases": end,
                        "total": cases,
                    }
                ),
                flush=True,
            )
        with (folder / "cases.csv").open("w", newline="", encoding="utf-8") as handle:
            columns = [
                "case_id",
                "group_id",
                "split",
                "path",
                "points",
                "labeled_points",
                "condition_sha256",
                "solution_sha256",
                "file_sha256",
                "base_vs_fine_relative_l2",
            ]
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        for seed in SEEDS:
            split = split_lists(range(train_count), seed)
            data = {
                "seed": seed,
                "train": [rows[i]["path"] for i in split["train"]],
                "val_select": [rows[i]["path"] for i in split["val_select"]],
                "test": [rows[i]["path"] for i in range(train_count, cases)],
                "split_unit": "independent initial condition and PDE parameter case",
                "normalization_fit_allowed": "train only",
                "feedback_and_selection_test_access": False,
            }
            atomic_json(folder / "splits" / f"seed{seed}.json", data)
        quality = {
            "analytic_exact": task in ("advection", "reaction_diffusion"),
            "all_case_base_vs_fine_relative_l2": errors,
            "maximum_relative_l2": max(errors),
            "maximum_initial_error_float32": max(initial_errors),
            "predeclared_stress_checks": stress,
            "status": "passed",
        }
        atomic_json(folder / "quality.json", quality)
        task_metadata = {
            "equation": EQUATIONS[task],
            "parameters": PARAMETER_RANGES[task],
            "initial": "four random sine and four random cosine coefficients;harmonic amplitude sum in[0.3,0.9]",
            "initials_and_parameters": "independent deterministic random draw for every case",
            "cases": rows,
            "quality_path": task + "/quality.json",
        }
        atomic_json(folder / "metadata.json", task_metadata)
        manifest["tasks"][task] = {
            "equation": EQUATIONS[task],
            "cases": 500,
            "train": 400,
            "test": 100,
            "unique_conditions": len(condition_fingerprints),
            "unique_solutions": len(label_fingerprints),
            "maximum_base_vs_fine_relative_l2": max(errors),
            "metadata_sha256": sha(folder / "metadata.json"),
        }
        atomic_json(output / "dataset_manifest.json", manifest)
    manifest["status"] = "generated_pending_validation"
    manifest["generation_finished_at_unix"] = time.time()
    atomic_json(output / "dataset_manifest.json", manifest)
    from .validate_dataset import validate

    verification = validate(output)
    atomic_json(output / "verification.json", verification)
    manifest["status"] = "complete"
    manifest["verification_sha256"] = sha(output / "verification.json")
    atomic_json(output / "dataset_manifest.json", manifest)
    print(
        json.dumps(
            {"event": "complete", "root": str(output), "verification": verification}
        ),
        flush=True,
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    build(args.output, batch_size=args.batch_size)
