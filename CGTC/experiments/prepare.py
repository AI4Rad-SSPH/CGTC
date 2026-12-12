"""Build disjoint local folds for the matched-budget point-cloud experiments."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .runtime import json_write


def read_table(path):
    """Accept a seven-column numeric table with an optional column header."""
    with path.open() as source:
        first = source.readline().strip()
    delimiter = "," if "," in first else None
    try:
        [float(x) for x in first.split(delimiter)]
        skip = 0
    except ValueError:
        if first.lower().replace(",", " ").split() != "x y z p u v w".split():
            raise ValueError("Expected the header x y z p u v w") from None
        skip = 1
    values = np.loadtxt(path, delimiter=delimiter, skiprows=skip, ndmin=2)
    if values.shape[1] != 7 or len(values) < 4097 or not np.isfinite(values).all():
        raise ValueError("Each case needs at least 4097 finite rows of x y z p u v w")
    return values


def partition(train, validation, test, seed):
    order = np.random.RandomState(seed + 771).permutation(len(validation))
    pool = [validation[i] for i in order]
    size = len(pool) // 4
    if not size or len(train) < 8 or not test:
        raise ValueError("Need at least 8 training, 4 validation and 1 test cases")
    return {
        "train": train,
        "train_reference": train,
        "controller_A": pool[:size],
        "controller_B": pool[size : 2 * size],
        "val_select": pool[2 * size :],
        "test": test,
    }


def aneumo_manifest(root, seed):
    # Optional source identifiers are used for ordering only. Never serialize them.
    relation = root / "relation.csv"
    if relation.is_file():
        with relation.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        identifiers = {r["case_id"] for r in rows}
        if len(identifiers) != len(rows) or "" in identifiers:
            raise ValueError("Expected one distinct identifier per source case")
        if any(
            r["split"] not in {"train", "test"} or not r["new_idx"].isdigit()
            for r in rows
        ):
            raise ValueError("Invalid split or file number in relation table")
        cases = [
            (r["split"], r["new_idx"] + ".txt")
            for r in sorted(rows, key=lambda r: r["case_id"])
        ]
    else:
        cases = [
            (part, p.name)
            for part in ("train", "test")
            for p in sorted((root / part).glob("*.txt"))
        ]
    available = {
        (part, p.name)
        for part in ("train", "test")
        for p in (root / part).glob("*.txt")
    }
    if not available:
        raise FileNotFoundError(
            "Place numeric .txt cases under train/ and test/ in the Aneumo data folder"
        )
    if len(set(cases)) != len(cases) or set(cases) != available:
        raise ValueError(
            "Source table must match all development and test files exactly"
        )
    records = {"train": [], "test": []}
    for part, name in cases:
        if not Path(name).stem.isdigit():
            raise ValueError("Use numeric filenames for de-identified cases")
        records[part].append(f"{part}/{name}")
    pool = records["train"]
    order = np.random.default_rng(seed).permutation(len(pool))
    n = int(0.8 * len(pool))
    val = sorted([pool[i] for i in order[n:]], key=lambda path: int(Path(path).stem))
    splits = partition([pool[i] for i in order[:n]], val, records["test"], seed)
    source_hash = hashlib.sha256()
    geometries = {}
    for part, paths in splits.items():
        if part == "train_reference":
            continue
        for item in paths:
            table = read_table(root / item)
            source_hash.update(table.tobytes())
            xyz = table[1:, :3]
            ordered = xyz[np.lexsort((xyz[:, 2], xyz[:, 1], xyz[:, 0]))]
            digest = hashlib.sha256(ordered.tobytes()).digest()
            if geometries.setdefault(digest, part) != part:
                raise ValueError(
                    "Identical sampled geometry occurs in different partitions"
                )
    return {
        "splits": splits,
        "normalization": "sampled_case_minmax_including_targets",
        "fingerprint": source_hash.hexdigest(),
    }


def pde_manifest(root, task, seed):
    manifest = root / "dataset_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            "Build the controlled PDE data first with python -m CGTC.pde.build_dataset --output data/pde"
        )
    info = json.loads(manifest.read_text())
    if info["status"] != "complete" or task not in info["tasks"]:
        raise ValueError("PDE dataset is incomplete")
    fold = json.loads((root / task / "splits" / f"seed{seed}.json").read_text())
    splits = partition(fold["train"], fold["val_select"], fold["test"], seed)
    if [
        len(splits[s])
        for s in ("train", "controller_A", "controller_B", "val_select", "test")
    ] != [320, 20, 20, 40, 100]:
        raise ValueError("Expected 320/20/20/40/100 disjoint cases")
    files = set()
    fingerprint = hashlib.sha256()
    for split, paths in splits.items():
        if split == "train_reference":
            continue
        part = "test" if split == "test" else "train"
        for rel in paths:
            if Path(rel).parent != Path(task) / part or rel in files:
                raise ValueError("Duplicate or incompatible PDE case path")
            files.add(rel)
            fingerprint.update(hashlib.sha256((root / rel).read_bytes()).digest())
    low, high = float("inf"), -float("inf")
    for rel in splits["train"]:
        with np.load(root / rel, allow_pickle=False) as field:
            labels = field["labels"]
            if (
                labels.shape != (4096, 1)
                or not field["label_mask"].all()
                or not np.isfinite(labels).all()
            ):
                raise ValueError("Expected 4096 fully supervised finite labels")
            low, high = min(low, float(labels.min())), max(high, float(labels.max()))
    return {
        "splits": splits,
        "normalization": {
            "minimum": low,
            "maximum": high,
            "span": max(high - low, 1e-12),
        },
        "fingerprint": fingerprint.hexdigest(),
    }


def prepare(root, task, seed, output):
    manifest = (
        aneumo_manifest(root, seed)
        if task == "aneumo"
        else pde_manifest(root, task, seed)
    )
    manifest.update(task=task, seed=seed)
    saved = output / "split.json"
    if saved.exists() and json.loads(saved.read_text()) != manifest:
        raise ValueError(
            "Data changed since the split was frozen. Choose a new output folder."
        )
    json_write(saved, manifest)
    return manifest
