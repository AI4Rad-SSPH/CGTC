"""Matched-budget DGCNN experiments on local cases and controlled PDEs."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch

from .core.seed import set_seed
from .experiments.data import Task
from .experiments.prepare import prepare
from .experiments.runtime import json_write, replayable_objectives
from .models.dgcnn import DGCNNRegressor
from .optmethod import METHODS, OptimizationEngine
from .pde.build_dataset import SEEDS
from .pde.pde_solvers import TASKS

MIN_EPOCHS, PATIENCE, DELTA = 50, 30, 1e-5
MAX_EPOCHS, COMMON = 250, 100


def method_options(task, method, anchor):
    options = {"seed": task.seed, "clip_norm": 1.0}
    if method == "sup":
        return options
    target = (
        0.18
        if task.name == "aneumo"
        else max(1e-12, 0.5 * anchor["physics_reference_mse"])
    )
    if method in {"fixed", "adaptive", "soap"}:
        options["weight"] = 0.05
    if method == "cgtc":
        options["cgtc_overrides"] = {"control.target": target}
    elif method == "nmt":
        options["reference_loss"] = anchor["reference_training_primary"]
    elif method in {"adaptive", "dpm", "pid_lagrangian"}:
        options[
            {"adaptive": "target", "dpm": "epsilon", "pid_lagrangian": "bound"}[method]
        ] = target
    return options


def train_epoch(task, model, engine, epoch):
    """Run one shuffled pass and collect feedback only for methods that use it."""
    model.train()
    torch.manual_seed(task.seed + 1009 * epoch)
    stats, fit, physics = [], [], []
    for batch in task.loader("train", epoch):

        def objectives(batch=batch):
            return task.objectives(model, batch, physics=engine.method != "sup")

        if engine.method in {"famo", "nmt"}:
            losses, closure = replayable_objectives(model, objectives)
        else:
            losses, closure = objectives(), None
        info = engine.step(*losses, closure=closure, epoch=epoch)
        fit.append(losses[0].item())
        if losses[1] is not None:
            physics.append(losses[1].item())
        if engine.method == "cgtc":
            stats.append(info)
    if not fit:
        raise ValueError("Training needs at least one full batch")
    record = {
        "train_mse": fmean(fit),
        "physics_mse": fmean(physics) if physics else None,
    }
    if engine.method == "adaptive":
        engine.observe(residual=record["physics_mse"], epoch=epoch)
        record["weight"] = engine.weight
    if engine.method == "cgtc":
        q = task.evaluate(model, "controller_A")["physics_mse"]
        if not math.isfinite(q):
            raise FloatingPointError("Non-finite controller residual")
        metrics = {}
        for key, name in [
            ("cos", "guard_cos"),
            ("ratio", "guard_ratio"),
            ("descent_margin", "descent_margin"),
        ]:
            values = [
                float(row[key])
                for row in stats
                if key in row and math.isfinite(row[key])
            ]
            if values:
                metrics[name] = fmean(values)
        state = engine.observe(residual=q, epoch=epoch, train_metrics=metrics)
        record.update(
            metrics,
            feedback=q,
            coefficient=state["lambda"],
            event=state["control"]["event"]["action"],
        )
    return record


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_anchor(folder, task):
    summary = folder / "summary.json"
    if not summary.is_file():
        raise FileNotFoundError("Complete --stage anchor for this task and seed first")
    anchor = json.loads(summary.read_text())
    if (
        anchor["data_id"] != task.data_id
        or not anchor["early_stopped"]
        or anchor["epochs"] < MIN_EPOCHS
        or anchor["method"] != "sup"
        or anchor["sha256"] != checksum(folder / "best.pt")
    ):
        raise ValueError("Anchor data, convergence or weights do not match")
    return anchor


def run(task, stage, method, folder):
    """Use a validation-selected supervisor and a fixed comparison checkpoint."""
    set_seed(task.seed)
    model = DGCNNRegressor(in_ch0=0 if task.name == "aneumo" else 12).to(task.device)
    anchor_dir = folder / "anchor"
    if stage == "anchor":
        method = "sup"
        anchor = None
        output = anchor_dir
    else:
        anchor = load_anchor(anchor_dir, task)
        output = folder / stage / method
        if stage == "warm":
            model.load_state_dict(
                torch.load(
                    anchor_dir / "best.pt", map_location=task.device, weights_only=True
                )
            )
    output.mkdir(parents=True, exist_ok=False)
    options = method_options(task, method, anchor)
    prelude = anchor["epochs"] if stage == "cold" else 0
    maximum = MAX_EPOCHS if stage == "anchor" else prelude + COMMON
    best = significant = math.inf
    stale = 0
    summary = {
        "method": method,
        "stage": stage,
        "task": task.name,
        "seed": task.seed,
        "data_id": task.data_id,
        "anchor_sha256": anchor["sha256"] if anchor else None,
        "prelude_epochs": prelude,
    }
    for epoch in range(1, maximum + 1):
        if epoch == 1 or epoch == prelude + 1:
            # Only weights cross the cold-start phase boundary.
            engine = OptimizationEngine(
                model.parameters(), method, lr=1e-4, weight_decay=1e-4, options=options
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                engine.optimizer, T_max=250, eta_min=1e-5
            )
            json_write(output / "configuration.json", engine.effective_configuration())
        local = epoch - prelude if epoch > prelude else epoch
        record = train_epoch(task, model, engine, local)
        record.update(
            epoch=epoch, local_epoch=local, lr=engine.optimizer.param_groups[0]["lr"]
        )
        scheduler.step()
        error = task.evaluate(model, "val_select")["primary_error"]
        if not math.isfinite(error):
            raise FloatingPointError("Non-finite validation error")
        record["validation_mae"] = error
        with (output / "history.jsonl").open("a") as stream:
            print(json.dumps(record, allow_nan=False), file=stream)
        print(
            f"{stage}/{method} {epoch}/{maximum} validation MAE {error:.6f}", flush=True
        )
        if stage == "anchor":
            if error < best:
                best = error
                summary["selected_epoch"] = epoch
                torch.save(model.state_dict(), output / "best.pt")
            if significant - error > DELTA:
                significant, stale = error, 0
            else:
                stale += 1
            if epoch >= MIN_EPOCHS and stale >= PATIENCE:
                break
    summary["epochs"] = epoch
    if stage == "anchor":
        if stale < PATIENCE or epoch < MIN_EPOCHS:
            raise RuntimeError(
                "Anchor reached the cap without validation early stopping. No anchor released."
            )
        model.load_state_dict(
            torch.load(output / "best.pt", map_location=task.device, weights_only=True)
        )
        summary.update(
            early_stopped=True,
            validation_mae=best,
            sha256=checksum(output / "best.pt"),
            reference_training_primary=task.evaluate(model, "train_reference")[
                "primary_objective"
            ],
            physics_reference_mse=task.evaluate(model, "controller_A")["physics_mse"],
        )
    else:
        torch.save(model.state_dict(), output / "common.pt")
        summary.update(selected_epoch=epoch, sha256=checksum(output / "common.pt"))
        json_write(output / "selection.json", summary)
        task.test_authorized = True
        summary["test"] = task.evaluate(model, "test", full=True)
    json_write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["aneumo", *TASKS], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=2025)
    parser.add_argument("--stage", choices=["anchor", "warm", "cold"], required=True)
    parser.add_argument("--method", choices=sorted(METHODS))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--data", type=Path, help="Local input directory for this benchmark"
    )
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.stage == "anchor" and args.method not in (None, "sup"):
        parser.error("The anchor always uses --method sup")
    root = args.data or Path(
        "data/dataset/aneumo" if args.task == "aneumo" else "data/pde"
    )
    folder = args.output / args.task / f"seed{args.seed}"
    task = Task(root, prepare(root, args.task, args.seed, folder), args.device)
    print(json.dumps(run(task, args.stage, args.method or "cgtc", folder), indent=2))


if __name__ == "__main__":
    main()
