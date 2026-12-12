"""Exercise data boundaries and the anchor lifecycle with small CPU fixtures."""

import json

import numpy as np
import pytest
import torch

from CGTC import run as runner
from CGTC.experiments.data import Task
from CGTC.experiments.prepare import prepare
from CGTC.models.dgcnn import DGCNNRegressor


def test_local_flow_tables(tmp_path):
    rng = np.random.default_rng(8)
    for split, n in [("train", 16), ("test", 1)]:
        (tmp_path / split).mkdir()
        for i in range(n):
            np.savetxt(tmp_path / split / f"{i}.txt", rng.random((4097, 7)), fmt="%.7f")
    manifest = prepare(tmp_path, "aneumo", 2025, tmp_path)
    task = Task(tmp_path, manifest, "cpu")
    assert len(task.datasets["train"]) == 12
    assert len(task.datasets["val_select"]) == 2
    assert len(task.datasets["controller_A"]) == 1
    model = DGCNNRegressor(k=4, channels=(8, 8, 16), emb_dim=32, groups_gn=4)
    with pytest.raises(RuntimeError, match="test read"):
        task.evaluate(model, "test")
    batch = next(iter(task.loader("controller_A")))
    assert batch["target"].shape == (1, 4, 4096)
    primary, physics = task.objectives(model, batch)
    assert torch.isfinite(primary + physics)
    measurement = task.evaluate(model, "val_select", full=True)
    assert measurement["lp95_units"] == "physical_continuity"
    assert measurement["points"] == 8192
    assert str(tmp_path) not in (tmp_path / "split.json").read_text()


class TinyTask:
    name = "advection"
    seed = 2025
    device = "cpu"
    data_id = "toy-fold"
    test_authorized = False

    def loader(self, split, epoch):
        yield torch.ones(2, 1)

    def objectives(self, model, batch, physics):
        y = model(batch)
        return y.square().mean(), (1 - y).square().mean() if physics else None

    def evaluate(self, model, split, full=False):
        if split == "test":
            assert self.test_authorized and full
        return {"primary_error": 0.25, "primary_objective": 0.15, "physics_mse": 0.1}


def test_budget_and_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "DGCNNRegressor", lambda in_ch0: torch.nn.Linear(1, 1))
    task = TinyTask()
    with pytest.raises(FileNotFoundError):
        runner.run(task, "warm", "cgtc", tmp_path)
    anchor = runner.run(task, "anchor", "sup", tmp_path)
    assert anchor["epochs"] == 50 and anchor["selected_epoch"] == 1
    assert not task.test_authorized
    for mode, method, epochs in [
        ("warm", "cgtc", 100),
        ("warm", "fixed", 100),
        ("cold", "cgtc", 150),
    ]:
        result = runner.run(TinyTask(), mode, method, tmp_path)
        assert result["anchor_sha256"] == anchor["sha256"]
        assert result["epochs"] == epochs
        rows = [
            json.loads(s)
            for s in (tmp_path / mode / method / "history.jsonl")
            .read_text()
            .splitlines()
        ]
        assert rows[-100]["local_epoch"] == 1 and rows[-1]["local_epoch"] == 100
    task.data_id = "different-fold"
    with pytest.raises(ValueError, match="do not match"):
        runner.load_anchor(tmp_path / "anchor", task)


def test_cap_does_not_release_an_unconverged_anchor(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MAX_EPOCHS", 2)
    monkeypatch.setattr(runner, "DGCNNRegressor", lambda in_ch0: torch.nn.Linear(1, 1))
    with pytest.raises(RuntimeError, match="without validation early stopping"):
        runner.run(TinyTask(), "anchor", "sup", tmp_path)
    assert not (tmp_path / "anchor" / "summary.json").exists()
