"""Rebuild the matched comparisons from the released atlas and controller traces."""

import argparse
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "exports"
PDE = BASE.parent / "pde"
INK = "#102B43"
STEEL = "#516A7D"
TEAL = "#007967"
RUST = "#AD4C2A"
BLUE = "#446A97"
MIST = "#EDF4F6"
LINES = "#D3E0E5"
TASKS = {
    "advection": "Advection",
    "reaction_diffusion": "Reaction–diff.",
    "burgers": "Burgers",
    "allen_cahn": "Allen–Cahn",
}
SEEDS = [2025, 2026, 2027]


def style():
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": STEEL,
            "axes.edgecolor": LINES,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "xtick.color": STEEL,
            "ytick.color": STEEL,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "grid.color": LINES,
            "grid.linewidth": 0.65,
            "grid.alpha": 0.65,
            "figure.facecolor": "white",
            "svg.fonttype": "none",
            "svg.hashsalt": "cgtc-evidence",
            "pdf.fonttype": 42,
        }
    )


def text(fig, x, y, s, size=10.5, color=INK, bold=False, align="left"):
    return fig.text(
        x,
        y,
        s,
        fontsize=size,
        ha=align,
        va="center",
        color=color,
        fontweight="bold" if bold else "normal",
    )


def box(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x, y),
            w,
            h,
            transform=fig.transFigure,
            facecolor=color,
            edgecolor="none",
            zorder=0.1,
        )
    )


def save(fig, stem):
    fig.savefig(OUT / (stem + ".png"), dpi=220, metadata={"Software": None})
    fig.savefig(OUT / (stem + ".svg"), metadata={"Creator": "CGTC", "Date": None})
    svg = OUT / (stem + ".svg")
    svg.write_text(
        "".join(line.rstrip() + "\n" for line in svg.read_text().splitlines(True))
    )
    plt.close(fig)


def paired():
    data = pd.read_csv(PDE / "data/metrics.csv")
    a = data[(data.block == "A1") & (data.checkpoint == "common_budget")].copy()
    keys = ["task", "seed", "method"]
    assert len(a) == 192 and a.epoch.eq(100).all() and not a.duplicated(keys).any()
    assert set(a.task) == set(TASKS) and set(a.seed) == set(SEEDS)
    assert (
        a.groupby("method").size().eq(12).all() and (a[["mae", "lp95"]] > 0).all().all()
    )
    reference = a[a.method == "Supervised"].set_index(["task", "seed"])
    a = a.join(
        reference[["mae", "lp95"]].add_suffix("_sup"),
        on=["task", "seed"],
        validate="many_to_one",
    )
    assert a.mae_sup.notna().all() and len(reference) == 12
    a["mae_change_pct"] = 100 * (a.mae / a.mae_sup - 1)
    a["residual_drop_pct"] = 100 * (1 - a.lp95 / a.lp95_sup)
    a = a[a.method != "Supervised"].copy()
    for budget in [0, 2, 5, 10, 20]:
        a[f"within_{budget}pct"] = (a.mae_change_pct <= budget) & (
            a.residual_drop_pct > 0
        )
    a[
        keys
        + ["mae", "mae_sup", "lp95", "lp95_sup", "mae_change_pct", "residual_drop_pct"]
        + [k for k in a if k.startswith("within_")]
    ].to_csv(BASE / "data/paired_pde.csv", index=False, float_format="%.10g")
    return a


def comparison(a):
    """Read each row from matched prediction errors to the residual reduction."""
    if not (a.residual_drop_pct > 0).all():
        raise ValueError("The legend assumes every nominal run lowered its residual.")
    fig = plt.figure(figsize=(11.6, 7.36))
    text(
        fig,
        0.025,
        0.949,
        "How often do methods preserve the supervised fit?",
        17.2,
        INK,
        True,
    )
    text(fig, 0.026, 0.891, "MAE relative to supervised continuation", 10, STEEL)
    for x, label, mark, color in [
        (0.374, "Lower or equal", "o", TEAL),
        (0.558, "Up to 5% higher", "D", BLUE),
        (0.769, "Over 5% higher", "x", RUST),
    ]:
        fig.add_artist(
            Line2D(
                [x],
                [0.891],
                transform=fig.transFigure,
                marker=mark,
                markersize=6.7,
                markeredgewidth=1.65 if mark == "x" else 0,
                color=color,
            )
        )
        text(fig, x + 0.018, 0.891, label, 10, STEEL)
    xs = [0.241, 0.360, 0.478, 0.591]
    row_height = 0.0457
    text(fig, 0.026, 0.816, "Method", 10.2, STEEL, True)
    for x, label in zip(xs, TASKS.values()):
        text(fig, x, 0.816, label, 9.55, STEEL, True, "center")
    for x, label in [
        (0.701, "ΔMAE ≤ 5%"),
        (0.812, "Worst ΔMAE"),
        (0.927, "Median drop"),
    ]:
        text(fig, x, 0.816, label, 9.35, STEEL, True, "center")
    methods = list(a.method.unique())
    assert methods[-1] == "CGTC"
    for i, name in enumerate(methods):
        y = 0.761 - i * row_height
        is_ours = name == "CGTC"
        if is_ours or i % 2 == 0:
            box(
                fig,
                0.017,
                y - row_height * 0.49,
                0.965,
                row_height * 0.98,
                "#E1F3EE" if is_ours else "#F4F7F9",
            )
        g = a[a.method == name].set_index(["task", "seed"])
        col = TEAL if is_ours else INK
        text(fig, 0.026, y, name, 10.35, col, is_ours)
        for x, task in zip(xs, TASKS):
            for dx, seed in zip([-0.024, 0, 0.024], SEEDS):
                delta = g.loc[(task, seed), "mae_change_pct"]
                marker, color = (
                    ("o", TEAL)
                    if delta <= 0
                    else (("D", BLUE) if delta <= 5 else ("x", RUST))
                )
                fig.add_artist(
                    Line2D(
                        [x + dx],
                        [y],
                        transform=fig.transFigure,
                        marker=marker,
                        markersize=6.4,
                        markeredgewidth=1.6 if marker == "x" else 0,
                        color=color,
                    )
                )
        text(
            fig, 0.701, y, f"{int(g.within_5pct.sum())} / 12", 10.5, col, True, "center"
        )
        text(
            fig,
            0.812,
            y,
            f"{g.mae_change_pct.max():+.2f}%",
            10.5,
            col,
            is_ours,
            "center",
        )
        text(
            fig,
            0.927,
            y,
            f"{g.residual_drop_pct.median():.1f}%",
            10.5,
            col,
            is_ours,
            "center",
        )
    box(fig, 0.018, 0.792, 0.963, 0.0017, LINES)
    text(
        fig,
        0.026,
        0.063,
        "Each group follows seeds 2025, 2026 and 2027. All 180 comparisons lowered the residual percentile.",
        10,
        STEEL,
    )
    text(
        fig,
        0.026,
        0.030,
        "Median drop is the median percentage reduction in the 95th percentile of absolute residuals across the 12 pairs.",
        10,
        STEEL,
    )
    save(fig, "paired_pde")


def feedback():
    """Plot actual events separately from the permission to update the PID."""
    f = pd.read_csv(BASE / "data/feedback.csv")
    assert len(f) == 1500 and not f.duplicated(["task", "seed", "epoch"]).any()
    colors = {"pass": "#98BFB9", "dampen_pid": "#517398", "freeze_backoff": "#AE5737"}
    fig = plt.figure(figsize=(11.6, 6.6))
    text(fig, 0.026, 0.945, "When does the controller back off?", 17.5, INK, True)
    for x, label, key in [
        (0.027, "Pass", "pass"),
        (0.15, "Attenuate", "dampen_pid"),
        (0.314, "Freeze and back off", "freeze_backoff"),
    ]:
        box(fig, x, 0.879, 0.014, 0.021, colors[key])
        text(fig, x + 0.021, 0.889, label, 10, STEEL)
    text(fig, 0.972, 0.89, "Each cell is one epoch", 10, STEEL, False, "right")
    x0 = 0.233
    span = 0.584
    for n in [1, 20, 40, 60, 80, 100]:
        x = x0 + span * (n - 0.5) / 100
        text(fig, x, 0.824, str(n), 9.5, STEEL, False, "center")
    text(fig, 0.026, 0.824, "Task", 10, STEEL, True)
    text(fig, 0.185, 0.824, "Seed", 10, STEEL, True, "center")
    text(fig, 0.91, 0.824, "PID updates", 10, STEEL, True, "center")
    for j, (task, name) in enumerate({"aneumo": "Aneumo", **TASKS}.items()):
        mid = 0.735 - 0.142 * j
        text(fig, 0.026, mid, name, 10.3, INK, True)
        for seed, offset in zip(SEEDS, [0.038, 0, -0.038]):
            y = mid + offset
            g = f[(f.task == task) & (f.seed == seed)].sort_values("epoch")
            assert list(g.epoch) == list(range(1, 101))
            text(fig, 0.185, y, str(seed), 9.1, STEEL, False, "center")
            text(
                fig, 0.91, y, f"{int(g.updated.sum())} / 100", 10, INK, False, "center"
            )
            until = 0
            ema = None
            for row in g.itertuples():
                ema = row.score if ema is None else 0.3 * row.score + 0.7 * ema
                severity = max(row.score, ema)
                action = (
                    "freeze_backoff"
                    if severity >= 0.75
                    else ("dampen_pid" if severity >= 0.25 else "pass")
                )
                if action == "freeze_backoff":
                    until = row.epoch + 3
                assert math.isclose(ema, row.ema, abs_tol=1e-10)
                assert action == row.action and (row.epoch > until) == bool(row.updated)
                box(
                    fig,
                    x0 + span * (row.epoch - 1) / 100,
                    y - 0.016,
                    span / 100 + 0.00005,
                    0.032,
                    colors[action],
                )
    box(fig, 0.02, 0.799, 0.96, 0.0015, LINES)
    text(
        fig,
        0.026,
        0.05,
        "Each freeze event resets the PID and blocks its updates for three more epochs. Network training continues.",
        10,
        STEEL,
    )
    save(fig, "feedback")


def wave(animate):
    """Use the distributed 16-bit fields without changing amplitudes or sample order."""
    sys.path.insert(0, str(PDE))
    from render import INDEX, field

    style()
    ref = field(INDEX["references"]["burgers2025"], 400)
    runs = [r for r in INDEX["runs"] if r["task"] == "burgers" and r["seed"] == 2025]
    choices = [
        ("sup", {}, "Supervised", STEEL),
        ("pcgrad", {}, "PCGrad  ·  ×1", RUST),
        ("pcgrad", {"auxiliary_loss_scale": 0.001}, "PCGrad  ·  ×0.001", BLUE),
        ("cgtc", {}, "CGTC", TEAL),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(11.6, 3.71), sharey=True, dpi=128)
    fig.subplots_adjust(left=0.062, right=0.976, wspace=0.15, bottom=0.21, top=0.65)
    text(
        fig,
        0.027,
        0.913,
        "One Burgers trajectory, four training settings",
        16.4,
        INK,
        True,
    )
    stamp = text(fig, 0.973, 0.914, "", 14, TEAL, True, "right")
    text(
        fig,
        0.028,
        0.807,
        "Case 400    /    Seed 2025    /    Epoch 100    /    Spatial profiles over x",
        10,
        STEEL,
    )
    fig.legend(
        [
            Line2D([], [], color=INK, lw=2.3),
            Line2D([], [], color=STEEL, ls="--", lw=2.3),
        ],
        ["Reference", "Prediction"],
        ncol=2,
        loc="center right",
        bbox_to_anchor=(0.985, 0.807),
        fontsize=10,
    )
    box(fig, 0.026, 0.741, 0.95, 0.003, LINES)
    x = np.arange(64) / 32 - 1
    curves = []
    for ax, (method, params, name, color) in zip(axs, choices):
        block = "P1" if params else "A1"
        match = [
            r
            for r in runs
            if r["block"] == block and r["params"] == params and r["method"] == method
        ]
        assert len(match) == 1
        f = next(f for f in match[0]["fields"] if "common_budget" in f["modes"])
        u = field(f, 400)
        assert (
            f["epoch"] == 100
            and np.max(abs(u - 0.5)) < 0.35
            and np.max(abs(ref - 0.5)) < 0.35
        )
        assert abs(abs(u - ref).mean() - f["cases"][0]) < 2e-5
        ax.set(
            xlim=(-1, 1),
            ylim=(0.15, 0.85),
            xticks=[-1, 0, 1],
            yticks=[0.2, 0.4, 0.6, 0.8],
        )
        ax.tick_params(length=0, pad=4)
        ax.grid(True)
        ax.set_title(name, loc="left", color=color, weight="bold", size=11.5, pad=8)
        a = ax.plot(x, ref[0], color=INK, lw=2.3)[0]
        b = ax.plot(x, u[0], color=color, lw=2.25, ls=(0, (4, 2)))[0]
        curves.append((a, b, u))
        ax.text(
            0.5,
            -0.34,
            f"Case MAE  {f['cases'][0]:.4f}",
            ha="center",
            va="center",
            color=color,
            fontsize=10.5,
            weight="bold",
            transform=ax.transAxes,
        )
    axs[0].set_ylabel("Normalized field", fontsize=9.2)

    def set_frame(j):
        stamp.set_text(f"t = {j / 63:.3f}")
        for a, b, u in curves:
            a.set_ydata(ref[j])
            b.set_ydata(u[j])

    if animate:
        frames = []
        for j in range(64):
            set_frame(j)
            fig.canvas.draw()
            frame = Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            )
            frames.append(frame.quantize(colors=192, method=Image.Quantize.MEDIANCUT))
        frames[0].save(
            OUT / "burgers_profiles.gif",
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=[900] + [115] * 62 + [850],
            optimize=True,
        )
    set_frame(0)
    save(fig, "burgers_profiles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animate", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    style()
    comparison(paired())
    feedback()
    wave(args.animate)
