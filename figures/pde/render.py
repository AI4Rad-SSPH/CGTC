"""Render the complete 16-method comparisons using only the offline atlas files."""

import argparse
import base64
import json
import re
import zlib
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from PIL import Image

BASE = Path(__file__).resolve().parent
OUT = BASE / "plots"
OUT.mkdir(exist_ok=True)
DATA = BASE / "data"
INDEX = json.loads(
    (DATA / "index.js").read_text(encoding="utf-8").removeprefix("const ATLAS=")
)
TASKS = {
    "advection": "Advection",
    "reaction_diffusion": "Reaction–diffusion",
    "burgers": "Burgers",
    "allen_cahn": "Allen–Cahn",
}
INK, MUTED, TEAL, LINE = "#102B43", "#4D637A", "#007C72", "#CEDDE6"
FIELD = LinearSegmentedColormap.from_list(
    "field",
    ["#12335F", "#287DB6", "#88CDDA", "#F7F6EC", "#F9C476", "#DF6943", "#852841"],
)
ERROR = LinearSegmentedColormap.from_list(
    "error", ["#101F38", "#36467C", "#834787", "#DB5E71", "#FCAD63", "#FFF7BE"]
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "svg.fonttype": "none",
        "svg.hashsalt": "CGTC",
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": LINE,
        "axes.linewidth": 0.5,
        "pdf.fonttype": 42,
    }
)


@lru_cache(maxsize=3)
def group(name):
    return json.loads(
        (DATA / (name + ".js"))
        .read_text(encoding="ascii")
        .strip()
        .removeprefix("deliverGroup(")
        .removesuffix(")")
    )


def field(item, case):
    code = item["file"]
    if INDEX["groups"]:
        payload = group(INDEX["groups"][code])[code]
    else:
        payload = re.fullmatch(
            r"deliver\('" + code + r"','([A-Za-z0-9+/=]+)'\)",
            (DATA / (code + ".js")).read_text(encoding="ascii").strip(),
        )[1]
    values = np.frombuffer(
        zlib.decompress(base64.b64decode(payload)), dtype="<u2"
    ).reshape(-1, 64, 64)
    codes = np.cumsum(values[INDEX["positions"].index(case)], axis=-1, dtype="<u2")
    return (
        item["lo"] + codes.astype("float64") * ((item["hi"] - item["lo"]) / 65535)
    ).T


def labels(fig, x, y, s, size=9, color=INK, bold=False, ha="left"):
    return fig.text(
        x,
        y,
        s,
        size=size,
        color=color,
        weight="bold" if bold else "normal",
        ha=ha,
        va="center",
    )


def rule(fig, y):
    fig.add_artist(
        plt.Line2D(
            [0.025, 0.975], [y, y], lw=0.7, color=LINE, transform=fig.transFigure
        )
    )


def draw(fig, pos, arr, err=False):
    ax = fig.add_axes(pos)
    ax.imshow(
        arr,
        origin="lower",
        interpolation="nearest",
        cmap=ERROR if err else FIELD,
        vmin=0 if err else -0.1,
        vmax=0.85 if err else 1.1,
        aspect="auto",
    )
    ax.set_axis_off()


def guide(fig, x, heading, cmap, lo, hi, ticks):
    labels(fig, x, 0.902, heading, 9, INK, True)
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(lo, hi), cmap=cmap),
        cax=fig.add_axes([x, 0.874, 0.279, 0.012]),
        ticks=ticks,
        orientation="horizontal",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=1.7, pad=2)


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=300, metadata={"Software": None})
    svg = OUT / (name + ".svg")
    fig.savefig(svg, dpi=220, metadata={"Creator": "CGTC", "Date": None})
    svg.write_text(
        "".join(
            line.rstrip() + "\n"
            for line in svg.read_text(encoding="utf-8").splitlines()
        ),
        encoding="utf-8",
    )
    plt.close(fig)


def selection(task, case, seed, checkpoint):
    ref = field(INDEX["references"][task + str(seed)], case)
    items = []
    for r in INDEX["runs"]:
        if r["task"] != task or r["seed"] != seed or r["block"] != "A1":
            continue
        entry = next(f for f in r["fields"] if checkpoint in f["modes"])
        pred = field(entry, case)
        score = entry["cases"][case - 400]
        assert abs(abs(pred - ref).mean() - score) < 2e-5
        items.append((INDEX["names"][r["method"]], pred, score))
    assert len(items) == 16 and items[-1][0] == "CGTC"
    return ref, items


def panels(task, ref, items, tag, name):
    fig = plt.figure(figsize=(10.5, 7.88), facecolor="white")
    labels(fig, 0.025, 0.967, TASKS[task] + "   /   16 methods", 15, INK, True)
    labels(fig, 0.975, 0.967, tag, 8.8, TEAL, True, "right")
    rule(fig, 0.939)
    draw(fig, [0.025, 0.834, 0.068, 0.091], ref)
    labels(fig, 0.109, 0.9, "Reference", 9.6, INK, True)
    labels(fig, 0.109, 0.87, "Time ↑    Space →", 8.45, MUTED)
    guide(
        fig,
        0.308,
        "Left   /   Prediction",
        FIELD,
        -0.1,
        1.1,
        [-0.1, 0.2, 0.5, 0.8, 1.1],
    )
    guide(
        fig,
        0.678,
        "Right   /   Absolute error",
        ERROR,
        0,
        0.85,
        [0, 0.2, 0.4, 0.6, 0.85],
    )
    rule(fig, 0.824)
    for i, (label, u, score) in enumerate(items):
        row, col = divmod(i, 4)
        x = 0.025 + col * 0.242
        y = 0.645 - row * 0.187
        if label == "CGTC":
            fig.add_artist(
                Rectangle(
                    (x - 0.007, y - 0.009),
                    0.237,
                    0.185,
                    transform=fig.transFigure,
                    lw=1.1,
                    facecolor="#ECFAF7",
                    edgecolor=TEAL,
                    zorder=-1,
                )
            )
        labels(fig, x, y + 0.16, label, 8.75, TEAL if label == "CGTC" else INK, True)
        labels(fig, x + 0.223, y + 0.16, f"{score:.4f}", 8.4, MUTED, False, "right")
        draw(fig, [x, y, 0.109, 0.145], u)
        draw(fig, [x + 0.114, y, 0.109, 0.145], abs(u - ref), True)
    rule(fig, 0.051)
    labels(
        fig,
        0.025,
        0.025,
        "Values show normalized MAE for this test case. All pairs use the same field and absolute-error scales.",
        8.7,
        MUTED,
    )
    save(fig, name)


def animate(task, ref, items, tag, name):
    fig = plt.figure(figsize=(11.6, 7.8), dpi=104, facecolor="#0B2033")
    labels(fig, 0.033, 0.951, TASKS[task] + "   /   16 methods", 15, "white", True)
    labels(fig, 0.968, 0.953, tag, 9.3, "#7AE5D3", True, "right")
    labels(fig, 0.033, 0.897, "Reference", 9.4, "#F7FAFF", True)
    labels(fig, 0.135, 0.897, "Prediction", 9.4, "#FFB64E", True)
    labels(
        fig,
        0.26,
        0.897,
        "Space x from −1 to 1     /     Normalized field",
        9.1,
        "#BFD3E2",
    )
    clock = labels(fig, 0.968, 0.897, "", 10, "white", True, "right")
    tracks = []
    x = np.arange(64) / 32 - 1
    for i, (label, u, _) in enumerate(items):
        row, col = divmod(i, 4)
        ax = fig.add_axes(
            [0.043 + col * 0.241, 0.688 - row * 0.208, 0.207, 0.128],
            facecolor="#103544" if label == "CGTC" else "#112C41",
        )
        ax.set_title(
            label,
            fontsize=9.8,
            color="#7AE5D3" if label == "CGTC" else "white",
            weight="bold",
            pad=5,
        )
        ax.set(xlim=(-1, 1), ylim=(-0.1, 1.1), xticks=[-1, 0, 1], yticks=[0, 0.5, 1])
        ax.tick_params(
            length=0,
            colors="#ADCAD5",
            labelsize=7.8,
            pad=3,
            labelbottom=row == 3,
            labelleft=col == 0,
        )
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(color="#345069", lw=0.45)
        for a, c, ls, lw in [(ref, "white", "-", 2.55), (u, "#FFB64E", "--", 1.65)]:
            tracks.append((ax.plot(x, a[0], lw=lw, color=c, ls=ls)[0], a))
    frames = []
    for j in range(64):
        clock.set_text(f"t = {j / 63:.3f}")
        for line, u in tracks:
            line.set_ydata(u[j])
        fig.canvas.draw()
        frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        frames.append(frame.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    frames[0].save(
        OUT / (name + ".gif"),
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[650] + [115] * 62 + [850],
        optimize=True,
    )
    plt.close(fig)


def all_cases():
    df = pd.read_csv(DATA / "case-mae.csv")
    fig = plt.figure(figsize=(10.5, 9.1))
    labels(fig, 0.026, 0.966, "Test error across all 100 cases", 15, INK, True)
    labels(
        fig, 0.975, 0.966, "16 METHODS    /    MEAN OF 3 SEEDS", 9, TEAL, True, "right"
    )
    rule(fig, 0.942)
    labels(
        fig,
        0.026,
        0.91,
        "Each column is one test case, ordered by ID. Lighter cells indicate larger normalized MAE.",
        8.8,
        MUTED,
    )
    names = list(INDEX["names"].values())
    for j, task in enumerate(TASKS):
        a = (
            df[df.equation == task]
            .groupby("method")[[str(i) for i in range(400, 500)]]
            .mean()
            .loc[names]
            .to_numpy()
        )
        assert a.shape == (16, 100)
        x = 0.158 + 0.489 * (j % 2)
        y = 0.53 - 0.408 * (j // 2)
        ax = fig.add_axes([x, y, 0.326, 0.311])
        ax.set_title(TASKS[task], size=10.2, color=INK, weight="bold", pad=6)
        im = ax.imshow(
            a,
            cmap=ERROR,
            norm=mpl.colors.PowerNorm(
                0.5,
                vmin=0,
                vmax=df.drop(columns=["equation", "method", "seed"]).to_numpy().max(),
            ),
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_yticks(range(16), names)
        ax.set_xticks([0, 25, 50, 75, 99], [400, 425, 450, 475, 499])
        ax.tick_params(length=0, labelsize=8.1, pad=4)
        ax.get_yticklabels()[-1].set_color(TEAL)
        ax.get_yticklabels()[-1].set_weight("bold")
        ax.axhline(14.5, color="white", lw=0.65)
    labels(fig, 0.025, 0.042, "Normalized case MAE", 8.8, INK, True)
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.263, 0.045, 0.708, 0.014]),
        orientation="horizontal",
        ticks=[0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, round(im.norm.vmax, 3)],
    )
    bar.ax.tick_params(labelsize=8, length=1.7, pad=2)
    save(fig, "all_cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=[2025, 2026, 2027], default=2025)
    parser.add_argument("--case", type=int, choices=INDEX["positions"], default=400)
    parser.add_argument(
        "--checkpoint",
        choices=["common_budget", "best", "last"],
        default="common_budget",
    )
    parser.add_argument("--animate", action="store_true")
    args = parser.parse_args()
    caption = {"common_budget": "EPOCH 100", "best": "VALIDATION BEST", "last": "LAST"}[
        args.checkpoint
    ]
    tag = f"SEED {args.seed}    /    CASE {args.case}    /    " + caption
    suffix = (
        ""
        if (args.seed, args.case, args.checkpoint) == (2025, 400, "common_budget")
        else f"_{args.seed}_{args.case}_{args.checkpoint}"
    )
    all_cases()
    for task in TASKS:
        ref, items = selection(task, args.case, args.seed, args.checkpoint)
        panels(task, ref, items, tag, task + suffix)
        if args.animate:
            animate(task, ref, items, tag, task + suffix)
