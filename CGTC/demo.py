"""Offline CPU walkthrough on two distinct advection trajectories."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .core.seed import set_seed
from .experiments.data import Task
from .models.dgcnn import DGCNNRegressor
from .optmethod import OptimizationEngine
from .pde.build_dataset import case_arrays
from .pde.pde_solvers import make_conditions, solution_queries


def demo(root):
    task = "advection"
    conditions = make_conditions(task, range(2))
    fields = solution_queries(task, conditions)
    for i, condition in enumerate(conditions):
        np.savez(root / f"{i}.npz", **case_arrays(task, i, condition, fields[i]))
    lo, hi = float(fields[0].min()), float(fields[0].max())
    manifest = {
        "task": task,
        "seed": 2025,
        "normalization": {"minimum": lo, "maximum": hi, "span": hi - lo},
        "splits": {"example": ["0.npz"], "controller_A": ["1.npz"]},
    }
    data = Task(root, manifest, "cpu")
    model = DGCNNRegressor(
        in_ch0=12,
        k=4,
        channels=(8, 8, 16),
        emb_dim=32,
        p_head_ch=(16, 8),
        uvw_head_ch=(16, 8),
        groups_gn=4,
        p_drop=0.0,
    )
    batch = next(iter(data.loader("example")))
    sup = OptimizationEngine(model.parameters(), "sup")
    sup.step(*data.objectives(model, batch, physics=False))
    print("Supervised update  |  4,096 labeled points")
    engine = OptimizationEngine(model.parameters(), "cgtc", options={"clip_norm": 1.0})
    for epoch in range(1, 4):
        primary, auxiliary = data.objectives(model, batch)
        info = engine.step(primary, auxiliary, epoch=epoch)
        q = data.evaluate(model, "controller_A")["physics_mse"]
        if not np.isfinite(q):
            raise FloatingPointError("Non-finite feedback")
        state = engine.observe(residual=q, epoch=epoch)
        print(
            f"CGTC step {epoch}  |  fit {primary.item():.5f}  |  feedback {q:.5f}  |  "
            f"cos {info['cos']:+.3f}  |  lambda {state['lambda']:.6f}  |  "
            f"{state['control']['event']['action']}"
        )
    return state


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    set_seed(2025)
    with TemporaryDirectory() as folder:
        demo(Path(folder))
