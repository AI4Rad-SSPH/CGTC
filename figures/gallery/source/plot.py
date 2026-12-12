"""Render the GitHub results gallery from the distributed numerical tables.

Run python figures/gallery/source/plot.py. Use --animate to include the GIF.
The vector exports contain editable labels. Field maps retain the sampled grid.
"""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "exports"
OUT.mkdir(exist_ok=True)
NAVY = "#102B43"
MUTED = "#4D637A"
TEAL = "#007C72"
RUST = "#B34320"
PALE = "#F1F6F8"
RULE = "#D2DFE4"
BLUE = "#325EAD"
GOLD = "#FFB64E"
TURQ = "#3DE1C3"
TASKS = {
    "aneumo": "Aneumo",
    "advection": "Advection",
    "reaction_diffusion": "Reaction–diffusion",
    "burgers": "Burgers",
    "allen_cahn": "Allen–Cahn",
}
PDES = list(TASKS)[1:]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "axes.linewidth": 0.65,
        "text.color": NAVY,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": RULE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "svg.fonttype": "none",
        "svg.hashsalt": "CGTC",
        "pdf.fonttype": 42,
        "savefig.transparent": False,
    }
)
FIELD = LinearSegmentedColormap.from_list(
    "field",
    ["#12335F", "#287DB6", "#88CDDA", "#F7F6EC", "#F9C476", "#DF6943", "#852841"],
)
ERROR = LinearSegmentedColormap.from_list(
    "error", ["#101F38", "#36467C", "#834787", "#DB5E71", "#FCAD63", "#FFF7BE"]
)
HEAT = LinearSegmentedColormap.from_list(
    "magnitude", ["#ECF5F6", "#ABDCD9", "#4AA8A0", "#136A70", "#0F374E"]
)


def read(name):
    return pd.read_csv(BASE / "data" / (name + ".csv"), keep_default_na=False)


def canvas(height):
    return plt.figure(figsize=(7.65, height), facecolor="white")


def put(fig, x, y, text, size=8, weight="normal", color=NAVY, ha="left", **kw):
    return fig.text(
        x, y, text, size=size, weight=weight, color=color, ha=ha, va="center", **kw
    )


def rule(fig, y, x=0.025, x2=0.975, color=RULE, lw=0.6):
    fig.add_artist(
        plt.Line2D([x, x2], [y, y], transform=fig.transFigure, color=color, lw=lw)
    )


def title(fig, name, tag):
    h = fig.get_figheight()
    put(fig, 0.025, 1 - 0.20 / h, name, 12, "bold")
    put(fig, 0.974, 1 - 0.20 / h, tag, 7.6, "bold", TEAL, "right")
    rule(fig, 1 - 0.39 / h)


def export(fig, name):
    svg = OUT / f"{name}.svg"
    fig.savefig(svg, dpi=300, metadata={"Date": None, "Creator": "CGTC"})
    svg.write_text(
        "".join(
            line.rstrip() + "\n"
            for line in svg.read_text(encoding="utf-8").splitlines()
        ),
        encoding="utf-8",
    )
    fig.savefig(OUT / f"{name}.png", dpi=300, metadata={"Software": None})
    plt.close(fig)


def ratios():
    frame = read("matched").query("start == 'Warm'")
    vals = []
    for name in TASKS:
        part = frame[frame.benchmark == name].set_index(["method", "seed"])
        relative = (
            part.loc["CGTC", ["mae", "lp95"]] / part.loc["Supervised", ["mae", "lp95"]]
            - 1
        ) * 100
        assert relative.index.tolist() == [2025, 2026, 2027]
        vals.append(relative)
    fig = canvas(2.98)
    title(fig, "CGTC vs. supervised continuation", "DGCNN    /    3 PAIRED SEEDS")
    bottom, top = 0.188, 0.715
    dy = (top - bottom) / 5
    for i, task in enumerate(TASKS.values()):
        put(
            fig, 0.025, top - (i + 0.5) * dy, task, 8.05, "bold" if i == 0 else "normal"
        )
        if i == 0:
            rule(fig, top - dy, color=RULE)
    for j, (metric, heading, limits, ticks) in enumerate(
        [
            ("mae", "Change in MAE", (-22, 19), [-20, -10, 0, 10]),
            ("lp95", "Change in $L_p^{95}$", (-61, 4), [-60, -40, -20, 0]),
        ]
    ):
        x = 0.257 + 0.383 * j
        put(fig, x, 0.788, heading, 8.85, "bold")
        ax = fig.add_axes([x, bottom, 0.257, top - bottom])
        ax.set(
            xlim=limits,
            ylim=(4.5, -0.5),
            yticks=[],
            xticks=ticks,
            xticklabels=[str(t) + "%" for t in ticks],
        )
        ax.axvspan(limits[0], 0, color="#F1F9F8", zorder=-3)
        ax.axvline(0, lw=0.9, color="#7992A0")
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0, pad=3)
        ax.grid(axis="x", color=RULE, lw=0.45, zorder=-2)
        for i, r in enumerate(vals):
            v = r[metric].values
            color = TEAL if v.mean() < 0 else RUST
            ax.plot([min(v), max(v)], [i, i], color="#8194A3", lw=1.15)
            ax.scatter(
                v,
                np.full(3, i),
                marker="o",
                s=14,
                fc="white",
                edgecolor="#586F83",
                lw=0.8,
                zorder=3,
            )
            ax.scatter(
                v.mean(), i, marker="D", s=28, fc=color, ec="white", lw=0.45, zorder=4
            )
            put(
                fig,
                x + 0.332,
                top - (i + 0.5) * dy,
                f"{v.mean():+.1f}%".replace("-", "−"),
                8.3,
                "bold",
                color,
                "right",
            )
    put(
        fig,
        0.025,
        0.044,
        "Open circles show individual seeds. Diamonds show their mean. Negative changes favor CGTC.",
        7.35,
        color=MUTED,
    )
    export(fig, "paired")


def transfer():
    df = read("relative")
    fig = canvas(4.78)
    title(
        fig,
        "Vascular settings and additional backbones",
        "SUPPLEMENT    /    TABLES 2 & 4",
    )
    for title_text, x in [
        ("Setting", 0.025),
        ("Backbone", 0.195),
        ("V-MAE change", 0.411),
        ("Residual reduction", 0.620),
        ("Status", 0.874),
    ]:
        put(fig, x, 0.866, title_text, 7.9, "bold")
    for top, table, caption in [
        (0.8, 4, "ANATOMICAL SETTINGS     /     3 SEEDS"),
        (0.423, 2, "ANEUMO     /     5 SEEDS"),
    ]:
        rows = df[df.table == table].reset_index(drop=True)
        put(fig, 0.025, top + 0.009, caption, 7.2, "bold", TEAL)
        dy = 0.0515
        for i, r in rows.iterrows():
            y = top - (i + 1) * dy
            if i % 2 == 0:
                fig.add_artist(
                    Rectangle(
                        (0.022, y - dy * 0.47),
                        0.955,
                        dy * 0.94,
                        color=PALE,
                        lw=0,
                        zorder=-1,
                    )
                )
            put(fig, 0.025, y, r.benchmark, 7.5)
            put(fig, 0.195, y, r.backbone, 7.5)
            for x, scale, value, sign, tx in [
                (0.486, 0.0080, r.v_mae_change_pct, -1, 0.572),
                (0.655, 0.00215, r.lp95_reduction_pct, 1, 0.839),
            ]:
                col = TEAL if value * sign > 0 else RUST
                fig.add_artist(
                    plt.Line2D(
                        [x, x],
                        [y - dy * 0.45, y + dy * 0.45],
                        lw=0.6,
                        transform=fig.transFigure,
                        color="#90A4AE",
                    )
                )
                fig.add_artist(
                    plt.Line2D(
                        [x, x + value * scale],
                        [y, y],
                        lw=3,
                        transform=fig.transFigure,
                        color=col,
                        solid_capstyle="butt",
                    )
                )
                put(
                    fig,
                    tx,
                    y,
                    f"{value:+.1f}%".replace("-", "−"),
                    7.35,
                    "bold",
                    col,
                    "right",
                )
            put(
                fig,
                0.874,
                y,
                r.status,
                7.4,
                "normal",
                TEAL if r.status == "Stable" else RUST,
            )
        if table == 4:
            rule(fig, 0.465)
    rule(fig, 0.105)
    put(
        fig,
        0.025,
        0.06,
        "Relative to supervision, lower V-MAE and higher residual reduction are better. Status is the most frequent seed outcome.",
        7.1,
        color=MUTED,
    )
    export(fig, "transfer")


def arrays():
    df = read("trajectories")
    for name in PDES:
        d = df[df.equation == name].sort_values(["time_index", "x_index"])
        assert len(d) == 4096 and not d.duplicated(["time_index", "x_index"]).any()
        yield (
            name,
            [
                d[k].to_numpy().reshape(64, 64)
                for k in ["reference", "supervised", "cgtc"]
            ],
        )


def maps():
    fig = canvas(6.32)
    title(fig, "Four controlled PDEs", "FIRST TEST CASE    /    SEED 2025")
    width = 0.144
    height = width * fig.get_figwidth() / fig.get_figheight()
    cols = [0.193, 0.343, 0.493, 0.681, 0.831]
    for x, label in zip(
        cols, ["Reference", "Supervised", "CGTC", "Supervised", "CGTC"]
    ):
        put(
            fig,
            x + width / 2,
            0.837,
            label,
            8.1,
            "bold",
            TEAL if label == "CGTC" else NAVY,
            "center",
        )
    for left, right, lab in [
        (cols[0], cols[2] + width, "NORMALIZED SOLUTION"),
        (cols[3], cols[4] + width, "ABSOLUTE ERROR"),
    ]:
        put(fig, (left + right) / 2, 0.897, lab, 7.55, "bold", MUTED, "center")
        rule(fig, 0.872, left, right)
    for i, (name, (ref, sup, ours)) in enumerate(arrays()):
        y = 0.811 - height - i * (height + 0.008)
        lab = TASKS[name]
        put(fig, 0.025, y + height * 0.53, lab, 7.55, "bold")
        for j, u in enumerate([ref, sup, ours, abs(sup - ref), abs(ours - ref)]):
            a = fig.add_axes([cols[j], y, width, height])
            a.imshow(
                u,
                cmap=FIELD if j < 3 else ERROR,
                vmin=0,
                vmax=1 if j < 3 else 0.22,
                interpolation="nearest",
                origin="lower",
                aspect="auto",
            )
            a.set_axis_off()
    for left, w, cmap, hi, ticks in [
        (0.193, 0.444, FIELD, 1, [0, 0.25, 0.5, 0.75, 1]),
        (0.681, 0.294, ERROR, 0.22, [0, 0.055, 0.11, 0.165, 0.22]),
    ]:
        cax = fig.add_axes([left, 0.049, w, 0.015])
        bar = fig.colorbar(
            mpl.cm.ScalarMappable(norm=Normalize(0, hi), cmap=cmap),
            cax=cax,
            orientation="horizontal",
            ticks=ticks,
        )
        bar.ax.tick_params(length=1.5, pad=2, labelsize=7.2)
        bar.outline.set_visible(False)
    put(fig, 0.025, 0.055, "Time ↑   Space →", 7.25, "bold", MUTED)
    export(fig, "fields")


def matrix():
    df = read("matched").query("start == 'Warm'")
    methods = df.method.unique().tolist()
    assert len(methods) == 16 and methods[-1] == "CGTC"
    fig = canvas(5.04)
    title(fig, "Sixteen methods on four controlled PDEs", "MEAN OF 3 SEEDS")
    top, bottom = 0.792, 0.113
    dy = (top - bottom) / len(methods)
    for i, method in enumerate(methods):
        put(
            fig,
            0.025,
            top - (i + 0.5) * dy,
            method,
            7.35,
            "bold" if method in ["CGTC", "Supervised"] else "normal",
            TEAL if method == "CGTC" else NAVY,
        )
    for j, name in enumerate(PDES):
        f = (
            df[df.benchmark == name]
            .groupby("method")[["mae", "lp95"]]
            .mean()
            .loc[methods]
        )
        x = 0.195 + 0.198 * j
        put(fig, x + 0.0925, 0.87, TASKS[name], 7.85, "bold", NAVY, "center")
        for k, metric in enumerate(("mae", "lp95")):
            left = x + 0.093 * k
            put(
                fig,
                left + 0.046,
                0.818,
                "MAE" if not k else "$L_p^{95}$",
                8.75 if k else 7.45,
                "bold",
                MUTED,
                "center",
            )
            v = f[metric].values
            colors = HEAT(1 - Normalize()(np.log(v)))
            for i, (value, fc) in enumerate(zip(v, colors)):
                y = top - (i + 1) * dy
                fig.add_artist(
                    Rectangle(
                        (left, y),
                        0.0927,
                        dy,
                        facecolor=fc,
                        ec="white",
                        lw=0.55,
                        zorder=-1,
                    )
                )
                col = NAVY if fc[1] > 0.635 else "white"
                put(
                    fig,
                    left + 0.046,
                    y + dy * 0.51,
                    f"{value:.4f}",
                    7.1,
                    "bold" if i == 15 else "normal",
                    col,
                    "center",
                )
    rule(fig, 0.096, color=TEAL, lw=1)
    put(
        fig,
        0.025,
        0.044,
        "Lower is better. Darker cells indicate smaller values on a separate log scale for each column.",
        7.25,
        color=MUTED,
    )
    export(fig, "methods")


def sensitivity():
    data = read("sensitivity")
    fig = canvas(3.05)
    title(
        fig, "Controller sensitivity on the validation split", "DGCNN    /    5 SEEDS"
    )
    for i, (field, header, fmt) in enumerate(
        [
            ("val_v_mae", "V-MAE", ".4f"),
            ("residual_mse", "Raw physics statistic", ".2f"),
            ("epoch", "Selected epoch", ".0f"),
        ]
    ):
        left = 0.084 + 0.308 * i
        grid = data.pivot(index="delta", columns="tau", values=field)
        a = fig.add_axes([left, 0.212, 0.252, 0.555])
        a.set_title(header, pad=7, fontsize=8.25, weight="bold")
        colors = HEAT(Normalize()(grid.values))
        a.imshow(colors, interpolation="nearest", aspect="auto")
        for (r, c), val in np.ndenumerate(grid.values):
            a.text(
                c,
                r,
                format(val, fmt),
                ha="center",
                va="center",
                size=7.05,
                color=NAVY if colors[r, c, 1] > 0.635 else "white",
            )
        a.add_patch(Rectangle((2.5, 2.5), 1, 1, lw=1.8, ec="#ED922D", fill=False))
        a.set_xticks(range(5), [f"{v:.2f}" for v in grid.columns])
        a.set_yticks(range(5), [f"{v:.2f}" for v in grid.index] if i == 0 else [""] * 5)
        a.tick_params(length=0, pad=2.7, labelsize=7.05)
        if i == 0:
            put(fig, 0.019, 0.50, "δ", 8.3, "bold", MUTED, "center")
        for s in a.spines.values():
            s.set_visible(False)
    put(
        fig,
        0.518,
        0.065,
        "Budget δ by residual target τ     /     Outline marks δ = 0.10 and τ = 0.18",
        7.5,
        "normal",
        MUTED,
        "center",
    )
    export(fig, "sensitivity")


def cost():
    data = read("cost")
    fig = canvas(3.67)
    title(fig, "Training time by backbone", "FULL RUN    /    5 SEEDS")
    methods = data.method.unique()
    for j, bb in enumerate(("DGCNN", "PointNet++")):
        d = data[data.backbone == bb].reset_index(drop=True)
        a = fig.add_axes([0.19 + 0.408 * j, 0.163, 0.355, 0.615])
        a.set_xlim(0, 9.5)
        a.set_ylim(11.5, -0.5)
        a.set_title(bb, fontsize=9, weight="bold", pad=7)
        a.set_xticks([0, 2, 4, 6, 8])
        a.set_yticks(range(12), methods if not j else [""] * 12)
        a.tick_params(length=0, pad=4)
        a.grid(axis="x", lw=0.5, color=RULE)
        for i, r in d.iterrows():
            col = TEAL if i == 11 else BLUE if i == 0 else "#577188"
            a.errorbar(
                r.hours,
                i,
                xerr=r.sd,
                marker="D" if i == 11 else "o",
                ms=4,
                capsize=2,
                lw=1.1,
                color=col,
            )
        for edge in a.spines.values():
            edge.set_visible(False)
    put(
        fig,
        0.57,
        0.042,
        "Hours   /   Mean ± one standard deviation",
        7.5,
        "normal",
        MUTED,
        "center",
    )
    export(fig, "cost")


def details():
    """Resolve each field into two measured spatial profiles and a time trace."""
    x = np.arange(64) / 32 - 1
    t = np.arange(64) / 63
    for name, (ref, sup, ours) in arrays():
        fig = canvas(4.72)
        title(fig, TASKS[name], "FIRST TEST CASE    /    SEED 2025")
        for j, (label, u) in enumerate(
            zip(
                ["Reference", "Supervised", "CGTC", "Supervised error", "CGTC error"],
                [ref, sup, ours, abs(sup - ref), abs(ours - ref)],
            )
        ):
            ax = fig.add_axes([0.048 + j * 0.188, 0.578, 0.17, 0.2755])
            ax.set_title(
                label,
                fontsize=7.8,
                color=TEAL if j in [2, 4] else NAVY,
                weight="bold",
                pad=6,
            )
            ax.imshow(
                u,
                cmap=FIELD if j < 3 else ERROR,
                vmin=0,
                vmax=1 if j < 3 else 0.22,
                origin="lower",
                interpolation="nearest",
                aspect="auto",
            )
            ax.set_xticks([0, 32, 63], ["−1", "0", ""])
            ax.set_yticks([0, 63], ["0", "1"] if not j else ["", ""])
            ax.tick_params(length=0, pad=2, labelsize=7.05)
            for edge in ax.spines.values():
                edge.set_visible(False)
        put(fig, 0.016, 0.716, "Time", 7.2, color=MUTED, ha="center", rotation=90)
        for left, text, cmap, high, ticks in [
            (0.063, "Normalized field", FIELD, 1, [0, 0.25, 0.5, 0.75, 1]),
            (0.599, "Absolute error", ERROR, 0.22, [0, 0.11, 0.22]),
        ]:
            put(fig, left, 0.482, text, 7.3, "bold", MUTED)
            cax = fig.add_axes(
                [left + 0.145, 0.472, 0.277 if left < 0.5 else 0.204, 0.017]
            )
            cb = fig.colorbar(
                mpl.cm.ScalarMappable(norm=Normalize(0, high), cmap=cmap),
                cax=cax,
                orientation="horizontal",
                ticks=ticks,
            )
            cb.ax.tick_params(labelsize=7.05, length=1.5, pad=1.5)
            cb.outline.set_visible(False)
        rule(fig, 0.409)
        for i, col in enumerate([21, 42, None]):
            ax = fig.add_axes([0.069 + i * 0.322, 0.125, 0.252, 0.197])
            ax.grid(color=RULE, lw=0.45)
            if col is not None:
                ax.plot(x, ref[col], color=NAVY, lw=2)
                ax.plot(x, sup[col], color=RUST, lw=1.25, ls="--")
                ax.plot(x, ours[col], color=TEAL, lw=1.2)
                ax.set(
                    xlim=(-1, 1),
                    ylim=(-0.01, 1.01),
                    xticks=[-1, 0, 1],
                    yticks=[0, 0.5, 1],
                )
                heading = f"Space profile at t = {col // 21}/3"
            else:
                for pred, color, ls in [(sup, RUST, "--"), (ours, TEAL, "-")]:
                    ax.plot(t, abs(pred - ref).mean(axis=1), lw=1.3, ls=ls, color=color)
                ax.set(
                    xlim=(0, 1),
                    xticks=[0, 0.5, 1],
                    ylim=(0, 0.07),
                    yticks=[0, 0.03, 0.06],
                )
                heading = "Spatial MAE over time"
            ax.set_title(heading, fontsize=7.8, weight="bold", pad=6)
            ax.tick_params(length=0, pad=3, labelsize=7.15)
            ax.spines[["top", "right"]].set_visible(False)
        for j, (label, color, ls) in enumerate(
            [("Reference", NAVY, "-"), ("Supervised", RUST, "--"), ("CGTC", TEAL, "-")]
        ):
            start = 0.032 + j * 0.151
            fig.add_artist(
                plt.Line2D(
                    [start, start + 0.033],
                    [0.034, 0.034],
                    lw=1.5,
                    color=color,
                    ls=ls,
                    transform=fig.transFigure,
                )
            )
            put(fig, start + 0.04, 0.034, label, 7.25, "bold", color)
        put(
            fig,
            0.972,
            0.034,
            f"Case MAE     Supervised  {abs(sup - ref).mean():.4f}      CGTC  {abs(ours - ref).mean():.4f}",
            7.3,
            color=MUTED,
            ha="right",
        )
        assert (
            max(abs(sup - ref).mean(axis=1).max(), abs(ours - ref).mean(axis=1).max())
            <= 0.07
        )
        export(fig, name)


def movie():
    """Animate the stored 64 time samples, with no temporal interpolation."""
    from PIL import Image

    rows = list(arrays())
    fig = plt.figure(figsize=(10.4, 4.28), dpi=112, facecolor="#0B2033")
    put(fig, 0.032, 0.898, "How the predicted fields evolve", 14, "bold", "white")
    timing = put(fig, 0.965, 0.895, "", 10, "bold", TURQ, "right", family="monospace")
    rule(fig, 0.829, 0.032, 0.967, "#39576C", 1)
    progress = plt.Line2D(
        [0.032, 0.032], [0.829, 0.829], transform=fig.transFigure, color=TURQ, lw=1.8
    )
    fig.add_artist(progress)
    artists = []
    x = np.arange(64) / 32 - 1
    for j, (name, values) in enumerate(rows):
        left = 0.049 + j * 0.239
        a = fig.add_axes([left, 0.266, 0.201, 0.407], facecolor="none")
        a.set_title(TASKS[name], color="white", size=10.2, weight="bold", pad=9)
        a.set_xlim(-1, 1)
        a.set_ylim(-0.01, 1.01)
        a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"] if not j else [""] * 3)
        a.set_xticks([-1, 0, 1])
        a.tick_params(length=0, pad=4, colors="#BFD3E2", labelsize=8)
        a.grid(lw=0.5, color="#33516A")
        for sp in a.spines.values():
            sp.set_visible(False)
        for v, col, ls, w in zip(
            values, ["#FFFFFF", GOLD, TURQ], ["-", (0, (4, 2)), "-"], [3.3, 1.5, 1.45]
        ):
            (line,) = a.plot(x, v[0], lw=w, ls=ls, color=col)
            artists.append((line, v))
    for j, (lab, c, ls) in enumerate(
        [("Reference", "white", "-"), ("Supervised", GOLD, "--"), ("CGTC", TURQ, "-")]
    ):
        start = 0.039 + 0.158 * j
        fig.add_artist(
            plt.Line2D(
                [start, start + 0.032],
                [0.089, 0.089],
                color=c,
                linestyle=ls,
                lw=1.8,
                transform=fig.transFigure,
            )
        )
        put(fig, start + 0.04, 0.089, lab, 9, "bold", c)
    put(
        fig,
        0.966,
        0.089,
        "Spatial coordinate x    /    Normalized solution u",
        8.7,
        "normal",
        "#BFD3E2",
        "right",
    )
    frames = []
    for t in range(64):
        for line, v in artists:
            line.set_ydata(v[t])
        timing.set_text(f"t = {t / 63:.3f}")
        progress.set_xdata([0.032, 0.032 + 0.935 * t / 63])
        fig.canvas.draw()
        frames.append(
            Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            ).quantize(colors=160, method=Image.Quantize.MEDIANCUT)
        )
    frames[0].save(
        OUT / "evolution.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[700] + [110] * 62 + [980],
        loop=0,
        optimize=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Also generate the time-resolved PDE figure",
    )
    args = parser.parse_args()
    for render in (ratios, transfer, maps, matrix, sensitivity, cost, details):
        render()
    if args.animate:
        movie()
