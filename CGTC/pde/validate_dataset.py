"""Read every case and independently audit labels, identities, splits and hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .pde_solvers import TASKS, analytic_solution, initial_field


def validate(root):
    if not __debug__:
        raise RuntimeError("Run validation with Python assertions enabled")
    root = Path(root)
    manifest = json.loads((root / "dataset_manifest.json").read_text())
    if manifest["status"] not in ("generated_pending_validation", "complete"):
        raise ValueError("generation not complete")
    assert set(manifest["tasks"]) == set(TASKS)
    report = {
        "status": "passed",
        "checked_at_unix": time.time(),
        "equations": {},
        "checks": [
            "read all 2000 case files",
            "4096 finite labeled points per case",
            "no label masking",
            "condition and physical coordinate alignment",
            "all initial conditions match",
            "linear labels match analytic solutions",
            "nonlinear base/finer convergence for every case",
            "file hashes",
            "unique initial-value problems and solutions",
            "three seeded group-disjoint splits",
            "independent fixed test IDs across seeds",
        ],
    }
    count = 0
    points = 0
    bytes_total = 0
    for task in TASKS:
        folder = root / task
        meta = json.loads((folder / "metadata.json").read_text())
        rows = meta["cases"]
        assert len(rows) == 500
        assert len(list((folder / "train").glob("*.npz"))) == 400
        assert len(list((folder / "test").glob("*.npz"))) == 100
        cond_hashes = set()
        label_hashes = set()
        observed_paths = set()
        max_ic = 0
        max_analytic = 0
        for row in rows:
            rel = Path(row["path"])
            if (
                rel.parent not in (Path(task) / "train", Path(task) / "test")
                or rel.suffix != ".npz"
            ):
                raise ValueError("Expected a relative case path inside this task")
            path = root / rel
            observed_paths.add(row["path"])
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == row["file_sha256"], path
            bytes_total += len(raw)
            with np.load(path, allow_pickle=False) as data:
                xyz = data["coordinates"]
                labels = data["labels"]
                condition = data["condition"]
                grid = data["grid_index"]
                assert (
                    xyz.shape == (4096, 3)
                    and labels.shape == (4096, 1)
                    and data["initial_values"].shape == (4096, 1)
                )
                assert (
                    np.isfinite(xyz).all()
                    and np.isfinite(labels).all()
                    and np.isfinite(condition).all()
                )
                assert (
                    condition.shape == (11,)
                    and data["label_mask"].shape == (4096,)
                    and data["label_mask"].all()
                )
                assert (
                    int(data["case_id"]) == row["case_id"]
                    and str(data["equation"]) == task
                )
                np.testing.assert_array_equal(np.sort(grid), np.arange(4096))
                assert (
                    np.all(xyz[:, 2] == 0)
                    and xyz[:, 0].min() == -1
                    and xyz[:, 1].min() == 0
                    and xyz[:, 1].max() == 1
                )
                np.testing.assert_allclose(
                    data["initial_values"][:, 0],
                    initial_field(condition, xyz[:, 0])[0],
                    atol=6e-8,
                )
                recovered = labels[np.argsort(grid)].reshape(64, 64)
                restored_xyz = xyz[np.argsort(grid)].reshape(64, 64, 3)
                x = np.linspace(-1, 1, 64, endpoint=False)
                t = np.linspace(0, 1, 64)
                np.testing.assert_allclose(
                    restored_xyz[:, :, 0],
                    np.broadcast_to(x[:, None], (64, 64)),
                    atol=1e-7,
                )
                np.testing.assert_allclose(
                    restored_xyz[:, :, 1],
                    np.broadcast_to(t[None, :], (64, 64)),
                    atol=1e-7,
                )
                ic_error = float(
                    np.max(np.abs(recovered[:, 0] - initial_field(condition, x)[0]))
                )
                max_ic = max(max_ic, ic_error)
                assert ic_error <= 6e-8
                if task in ("advection", "reaction_diffusion"):
                    error = float(
                        np.max(
                            np.abs(
                                recovered - analytic_solution(task, condition, x, t)[0]
                            )
                        )
                    )
                    max_analytic = max(max_analytic, error)
                    assert error <= 6e-8
                condition_hash = hashlib.sha256(condition.tobytes()).hexdigest()
                solution_hash = hashlib.sha256(
                    recovered.astype("float32").tobytes()
                ).hexdigest()
                assert (
                    condition_hash == row["condition_sha256"]
                    and solution_hash == row["solution_sha256"]
                )
                cond_hashes.add(condition_hash)
                label_hashes.add(solution_hash)
            count += 1
            points += 4096
        assert len(cond_hashes) == len(label_hashes) == 500
        previous_test = None
        train_folds = []
        for seed in [2025, 2026, 2027]:
            s = json.loads((folder / "splits" / f"seed{seed}.json").read_text())
            train = set(s["train"])
            val = set(s["val_select"])
            test = set(s["test"])
            assert (len(train), len(val), len(test)) == (320, 80, 100)
            assert not (train & val or train & test or val & test)
            assert train | val | test == observed_paths
            assert all(
                Path(name).parent == Path(task) / "train" for name in train | val
            )
            assert all(Path(name).parent == Path(task) / "test" for name in test)
            if previous_test is not None:
                assert previous_test == test
            previous_test = test
            train_folds.append(train)
        assert train_folds[0] != train_folds[1] and train_folds[1] != train_folds[2]
        q = json.loads((folder / "quality.json").read_text())
        assert q["status"] == "passed"
        assert len(q["all_case_base_vs_fine_relative_l2"]) == 500
        assert max(q["all_case_base_vs_fine_relative_l2"]) <= 1e-3
        assert (
            hashlib.sha256((folder / "metadata.json").read_bytes()).hexdigest()
            == manifest["tasks"][task]["metadata_sha256"]
        )
        report["equations"][task] = {
            "cases": 500,
            "train_pool": 400,
            "test": 100,
            "per_seed_train": 320,
            "per_seed_validation": 80,
            "points_per_case": 4096,
            "unique_initial_value_problems": len(cond_hashes),
            "unique_solution_fields": len(label_hashes),
            "maximum_initial_error_float32": max_ic,
            "maximum_analytic_error_float32": max_analytic
            if task in ("advection", "reaction_diffusion")
            else None,
            "maximum_base_vs_fine_relative_l2": q["maximum_relative_l2"],
        }
    assert count == 2000 and points == 8192000
    report.update(
        total_case_files=count, total_labeled_points=points, case_bytes=bytes_total
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()
    print(json.dumps(validate(args.root), indent=2))
