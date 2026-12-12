"""Utilities for deterministic objective replay and atomic run records."""

import json
import os
import tempfile
from pathlib import Path

import torch


def replayable_objectives(model, objective_function):
    """Replay stochastic masks/BN inputs for post-step FAMO and NMT losses.

    Only buffers and RNG are restored, NEVER model parameters. The second
    forward observes updated weights while leaving the normal one-forward
    buffer/RNG evolution intact.
    """
    device = next(model.parameters()).device

    def capture():
        return (
            torch.get_rng_state(),
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            {n: b.clone() for n, b in model.named_buffers()},
        )

    def restore(state):
        torch.set_rng_state(state[0])
        if state[1] is not None:
            torch.cuda.set_rng_state(state[1], device)
        with torch.no_grad():
            for n, b in model.named_buffers():
                b.copy_(state[2][n])

    initial = capture()
    losses = objective_function()

    def closure():
        current = capture()
        try:
            restore(initial)
            return objective_function()
        finally:
            restore(current)

    return losses, closure


def json_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)
