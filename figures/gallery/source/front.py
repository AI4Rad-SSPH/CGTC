"""Draw the README from published trajectories and paired scores. No training needed."""

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "exports"
PDE = BASE.parent / "pde"
sys.path.insert(0, str(PDE))
from render import INDEX, field

SKY, APRICOT, LAKE, ROSE, LILAC, LEMON, MINT, CORAL = PALETTE = [
    "#82B8F5",
    "#FFB46F",
    "#68D7D0",
    "#EE9DC9",
    "#BCA1ED",
    "#F7DF68",
    "#A5D990",
    "#F4837B",
]
INK, QUIET, LINE, PAPER = "#182339", "#48586D", "#D2D7DA", "#FAF9F4"
SERIF, SANS, MONO = "STIXGeneral", "DejaVu Sans", "DejaVu Sans Mono"
TINTS = {
    SKY: "#245993",
    APRICOT: "#9B4614",
    LAKE: "#04665F",
    LILAC: "#694492",
    CORAL: "#9A3534",
    MINT: "#38642D",
    LEMON: "#88610D",
    ROSE: "#8F3967",
}
REFERENCE = field(INDEX["references"]["burgers2025"], 400)


def canvas(w, h, density=2):
    fig = plt.figure(figsize=(w / 72, h / 72), dpi=72 * density, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, s, size=15, font=SANS, color=INK, weight="normal", ha="left", **kw):
    return ax.text(
        x,
        y,
        s,
        ha=ha,
        va="center",
        size=size,
        family=font,
        weight=weight,
        color=color,
        **kw,
    )


def rule(ax, x1, y1, x2, y2, color=LINE, lw=1, **kw):
    return ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="butt", **kw)[
        0
    ]


def block(ax, x, y, w, h, color, **kw):
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", **kw))


def export(fig, path):
    fig.savefig(path, dpi=fig.dpi, metadata={"Software": None})
    plt.close(fig)


def ribbons(ax, dx=0, dy=0):
    """Oblique stack of eight sampled time profiles. Decorative depth and shading."""
    # Draw each real sampled cross-section as a pleated sheet.
    times = [0, 4, 9, 15, 23, 33, 46, 63]
    t = np.arange(64) / 63
    for i in range(7, -1, -1):
        z = 7 - i
        val = REFERENCE[times[z]]
        x = dx + 17 + 21 * i + t * 427
        y = dy + 258 - 12.8 * i - (val - 0.5) * 343 - 26 * t
        # Each rib on the sheet passes through a spatial sample.
        low = y + 36
        ax.fill(
            np.r_[x, x[::-1]],
            np.r_[y, low[::-1]],
            color=PALETTE[z],
            ec=INK,
            lw=0.8,
            zorder=10 * z + 1,
        )
        for j in range(63):
            k = slice(j, j + 2)
            dark = max(0, (val[j] - val[j + 1]) * 4)
            ax.fill(
                np.r_[x[k], x[k][::-1]],
                np.r_[y[k], low[k][::-1]],
                color=INK,
                alpha=dark,
                ec="none",
                zorder=10 * z + 2,
            )
        for xx, yy in zip(x, y):
            rule(ax, xx, yy, xx, yy + 36, INK, 0.5, alpha=0.38, zorder=10 * z + 3)
        ax.plot(x, y, color=INK, lw=1.05, zorder=10 * z + 4)
        for end in [0, -1]:
            ax.scatter(
                x[end],
                y[end],
                s=12,
                facecolor=PAPER,
                edgecolor=INK,
                lw=0.85,
                zorder=10 * z + 5,
            )


def seals(ax, x, y, side):
    """Place the two institution marks in the original colors."""
    for i, filename in enumerate(("donghua.png", "sixth.png")):
        left = x + i * (side + 16)
        mark = plt.imread(BASE / "assets" / filename)
        ax.imshow(
            mark,
            extent=(left, left + side, y + side, y),
            interpolation="lanczos",
            aspect="auto",
        )


def cover_banner(mobile=False):
    fig, ax = canvas(1100, 730 if mobile else 462)
    for i, c in enumerate(PALETTE):
        block(ax, 48 + i * 10, 40, 8, 13, c)
    label(ax, 145, 47, "AAAI 2027", 15, MONO, weight="bold")
    label(ax, 41, 147, "CGTC", 131, SANS, weight="bold")
    label(ax, 49, 242, "Constraint-Guided", 34, SERIF)
    label(ax, 49, 281, "Training Control", 34, SERIF)
    for x in [464, 1053]:
        for y in [45, 306]:
            rule(ax, x - 5, y, x + 5, y, QUIET, 0.8)
            rule(ax, x, y - 5, x, y + 5, QUIET, 0.8)
    ribbons(ax, 452, -20)
    rule(ax, 48, 325, 1053, 325)
    credits = [
        ("CO-FIRST AUTHORS", "Yao Zeng & Zhuo Li"),
        ("CORRESPONDING AUTHORS", "Ruipeng Zhang & Yuehua Li"),
    ]
    institutions = "Donghua University   ·   Shanghai Sixth People’s Hospital"
    signature = "SSHP · AI4Rad"
    if mobile:
        for x, (role, names) in zip((48, 566), credits):
            label(ax, x, 383, role, 27, MONO, QUIET, weight="bold")
            label(ax, x, 445, names, 41, SERIF)
        label(ax, 48, 520, institutions, 34, SANS, QUIET)
        seals(ax, 48, 577, 112)
        rule(ax, 332, 593, 332, 673, LINE, 2)
        label(ax, 375, 635, signature, 38, SANS, weight="bold")
    else:
        seals(ax, 48, 351, 79)
        rule(ax, 242, 366, 242, 415, LINE, 1.2)
        label(ax, 261, 391, signature, 19.5, SANS, weight="bold")
        for x, (role, names) in zip((464, 754), credits):
            label(ax, x, 355, role, 14, MONO, QUIET, weight="bold")
            label(ax, x, 386, names, 25, SERIF)
        label(ax, 464, 423, institutions, 19, SANS, QUIET)
    export(fig, OUT / ("cover_mobile.png" if mobile else "cover.png"))


def cover():
    cover_banner()
    cover_banner(mobile=True)
    fig, ax = canvas(630, 324)
    ribbons(ax, 0, -19)
    fig.patch.set_alpha(0)
    export(fig, PDE / "profiles.png")


def examples(eight=False):
    """Use default settings in the eight-method comparison and a separate PCGrad sweep in the four panels."""
    if eight:
        choices = [
            ("sup", {}, "Supervised", SKY),
            ("fixed", {}, "Fixed PINN", APRICOT),
            ("famo", {}, "FAMO", LAKE),
            ("pcgrad", {}, "PCGrad", ROSE),
            ("config", {}, "ConFIG", LILAC),
            ("dcgd", {}, "DCGD", LEMON),
            ("pid_lagrangian", {}, "PID Lagrangian", MINT),
            ("cgtc", {}, "CGTC", CORAL),
        ]
    else:
        choices = [
            ("sup", {}, "Supervised", SKY),
            ("pcgrad", {}, "PCGrad ×1", APRICOT),
            ("pcgrad", {"auxiliary_loss_scale": 0.001}, "PCGrad ×0.001", LILAC),
            ("cgtc", {}, "CGTC", LAKE),
        ]
    for key, params, name, hue in choices:
        block_id = "P1" if params else "A1"
        (run,) = [
            r
            for r in INDEX["runs"]
            if (r["task"], r["seed"], r["block"], r["method"], r["params"])
            == ("burgers", 2025, block_id, key, params)
        ]
        (record,) = [f for f in run["fields"] if "common_budget" in f["modes"]]
        u = field(record, 400)
        assert (
            record["epoch"] == 100
            and abs(np.abs(REFERENCE - u).mean() - record["cases"][0]) < 2e-5
        )
        assert u.min() > 0.15 and u.max() < 0.85
        yield name, hue, u, record["cases"][0]


def profiles(animate, compact=False, eight=False):
    w, h, cols = (580, 748, 2) if compact else (1100, 395, 4)
    if eight:
        h += 306 * (4 // cols)
    fig, ax = canvas(w, h, 1.5)
    stem = ("wave8" if eight else "wave") + ("_mobile" if compact else "")
    entries = list(examples(eight))
    label(ax, 31, 36, "Burgers", 29, SERIF, weight="bold")
    label(ax, 146, 36, "/   CASE 400", 15, MONO, QUIET)
    clock = label(ax, w - 31, 36, "", 18, MONO, ha="right")
    start = 30 if compact else 380
    top = 79 if compact else 36
    for offset, kind in [(0, "Reference"), (158, "Prediction"), (321, "Error")]:
        x = start + offset
        if kind == "Error":
            swatch = 28 / len(entries)
            for k, (_, hue, _, _) in enumerate(entries):
                block(ax, x + k * swatch, top - 7, swatch, 14, hue, alpha=0.75)
        else:
            rule(ax, x, top, x + 30, top, INK, 2.4, ls="--" if offset else "-")
        label(ax, x + 40, top, kind, 16)
    rule(ax, 30, top + 32, w - 30, top + 32)
    artists = []
    step = (w - 55) / cols
    for i, (name, color, u, mae) in enumerate(entries):
        x = 56 + step * (i % cols)
        y = top + 98 + 306 * (i // cols)
        block(ax, x - 1, y - 46, 12, 17, color)
        label(ax, x + 22, y - 37, name, 17.5, SANS, weight="bold")
        xx = np.linspace(x, x + step - 48, 65)[:-1]
        for val in [0.2, 0.4, 0.6, 0.8]:
            yy = y + (0.85 - val) * 220
            rule(ax, x, yy, x + step - 48, yy, LINE, 0.9, zorder=0.1)
            if not i % cols:
                label(ax, x - 9, yy, f"{val:.1f}", 13, MONO, QUIET, ha="right")
        for coord, loc in [("−1", x), ("0", x + (step - 48) / 2), ("1", x + step - 48)]:
            label(ax, loc, y + 169, coord, 13, MONO, QUIET, ha="center")
        label(ax, x, y + 204, "MAE", 15, MONO, QUIET)
        label(
            ax,
            x + step - 48,
            y + 204,
            f"{mae:.4f}",
            20,
            MONO,
            weight="bold",
            ha="right",
        )
        (ref,) = ax.plot(xx, xx, color=INK, lw=2.7)
        (pred,) = ax.plot(xx, xx, color=TINTS[color], lw=2.8, ls=(0, (3.6, 2)))
        gap = ax.fill_between(xx, xx, xx, color=color, alpha=0.63, linewidth=0)
        artists.append((ref, pred, gap, xx, y, u))
    rule(ax, 30, h - 29, w - 30, h - 29, LINE, 2)
    pointer = rule(ax, 30, h - 29, 30, h - 29, INK, 3)

    def draw(j):
        clock.set_text(f"t = {j / 63:.3f}")
        pointer.set_xdata([30, 30 + (w - 60) * j / 63])
        for a, b, gap, xx, y, u in artists:
            yy = y + (0.85 - REFERENCE[j]) * 220
            zz = y + (0.85 - u[j]) * 220
            a.set_ydata(yy)
            b.set_ydata(zz)
            gap.set_verts([np.column_stack([np.r_[xx, xx[::-1]], np.r_[yy, zz[::-1]]])])

    for k in range(len(entries) // cols - 1):
        row_y = top + 331 + k * 306
        rule(ax, 30, row_y, w - 30, row_y)
    if animate:
        frames = []
        for j in range(64):
            draw(j)
            fig.canvas.draw()
            frame = Image.fromarray(
                np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            )
            frames.append(frame.quantize(colors=192, method=Image.Quantize.MEDIANCUT))
        frames[0].save(
            OUT / (stem + ".gif"),
            save_all=True,
            append_images=frames[1:],
            duration=[850] + [120] * 62 + [850],
            loop=0,
            optimize=True,
        )
    draw(0)
    export(fig, OUT / (stem + ".png"))


def acceptance():
    """Typeset the announcement on the same paper and palette as the cover."""
    fig, ax = canvas(1100, 186)
    for k, c in enumerate(PALETTE):
        block(ax, 466 + 21 * k, 25, 17, 5, c)
    label(ax, 550, 64, "CGTC has been accepted to the", 23, SERIF, ha="center")
    label(
        ax,
        550,
        111,
        "AAAI 2027 Main Technical Track!",
        40,
        SERIF,
        weight="bold",
        ha="center",
    )
    label(
        ax,
        550,
        155,
        "Thank you to everyone who contributed to this work.",
        15,
        SANS,
        QUIET,
        ha="center",
    )
    # Two small bursts, with different lengths and staggered confetti on each side.
    for side in [0, 1]:
        cx = 103 if not side else 997
        cy = 91
        for k, c in enumerate(PALETTE):
            theta = (k + 0.38 + side * 0.18) * np.pi / 4
            d = 26 + 8 * (k % 2)
            outer = d + 13 + 6 * ((k + side) % 2)
            rule(
                ax,
                cx + d * np.cos(theta),
                cy + d * np.sin(theta),
                cx + outer * np.cos(theta),
                cy + outer * np.sin(theta),
                c,
                6,
            )
        theta = np.arange(8) * np.pi / 4
        radius = np.tile([18, 5], 4)
        ax.fill(
            cx + radius * np.cos(theta),
            cy + radius * np.sin(theta),
            color=INK,
            linewidth=0,
        )
        for k, (x, y) in enumerate(
            [(38, 37), (152, 31), (177, 89), (64, 155), (154, 146), (36, 109)]
        ):
            xx = 1100 - x if side else x
            ax.scatter(
                xx,
                y,
                s=30 if k % 2 else 46,
                marker="o" if k % 2 else "D",
                color=PALETTE[(k * 3 + side + 1) % 8],
                lw=0,
            )
    export(fig, OUT / "accepted.png")


def paired_overview():
    """Use within-seed changes. The task means need no common residual scale."""
    table = pd.read_csv(BASE / "data/matched.csv").query(
        "start == 'Warm' and epochs == 100"
    )
    scores = table.set_index(["benchmark", "seed", "method"])[["mae", "lp95"]]
    changes = 100 * (
        scores.xs("CGTC", level="method") / scores.xs("Supervised", level="method") - 1
    )
    assert changes.index.is_unique and changes.shape == (15, 2)
    benchmarks = [
        ("aneumo", "Aneumo"),
        ("advection", "Advection"),
        ("reaction_diffusion", "Reaction–diffusion"),
        ("burgers", "Burgers"),
        ("allen_cahn", "Allen–Cahn"),
    ]
    fig, ax = canvas(1100, 423)
    label(ax, 34, 43, "Paired change", 29, SERIF, weight="bold")
    label(ax, 280, 43, "Prediction MAE", 21, weight="bold")
    label(ax, 708, 43, "Residual   $L_p^{95}$", 21, weight="bold")
    label(ax, 34, 88, "DGCNN    /    3 SEEDS", 14, MONO, QUIET)
    for col, x0, w, lo, hi, ticks in [
        ("mae", 280, 262, -20, 20, [-20, 0, 20]),
        ("lp95", 708, 250, -60, 0, [-60, -30, 0]),
    ]:

        def project(x, x0=x0, w=w, lo=lo, hi=hi):
            return x0 + w * (x - lo) / (hi - lo)

        for tick in ticks:
            q = project(tick)
            label(
                ax, q, 88, f"{tick:+}%" if tick else "0%", 14, MONO, QUIET, ha="center"
            )
            rule(
                ax,
                q,
                111,
                q,
                365,
                "#7C8894" if tick == 0 else LINE,
                1,
                ls="-" if tick == 0 else ":",
            )
        for i, (key, name) in enumerate(benchmarks):
            y = 137 + 50 * i
            if col == "mae":
                label(ax, 34, y, name, 18, weight="bold" if i == 0 else "normal")
            values = changes.loc[key, col].to_numpy()
            assert len(values) == 3
            mean = values.mean()
            positive = mean > 0
            c = APRICOT if positive else LAKE
            rule(ax, project(0), y, project(mean), y, c, 12, zorder=2.2)
            for j, value in enumerate(values):
                ax.scatter(
                    project(value),
                    y + (j - 1) * 6,
                    s=48,
                    facecolor=PAPER,
                    edgecolor=INK,
                    lw=1.4,
                    zorder=3,
                )
            label(
                ax,
                x0 + w + 100,
                y,
                f"{mean:+.1f}%".replace("-", "−"),
                20,
                MONO,
                TINTS[c],
                "bold",
                "right",
            )
    rule(ax, 34, 110, 1066, 110)
    rule(ax, 34, 365, 1066, 365)
    ax.scatter(39, 393, s=48, fc=PAPER, ec=INK, lw=1.4)
    label(ax, 55, 393, "One seed", 15, color=QUIET)
    for x, hue, txt in [(172, LAKE, "Mean decrease"), (368, APRICOT, "Mean increase")]:
        block(ax, x, 388, 24, 10, hue)
        label(ax, x + 35, 393, txt, 15, color=QUIET)
    label(
        ax,
        1066,
        393,
        "CGTC relative to supervised continuation",
        15,
        color=QUIET,
        ha="right",
    )
    export(fig, OUT / "overview.png")
    fig, ax = canvas(562, 566)
    for i, (key, name) in enumerate(benchmarks):
        y = 95 + i * 93
        label(ax, 26, y, name, 21, weight="bold")
        for col, x, lo, hi in [("mae", 243, -20, 20), ("lp95", 410, -60, 0)]:
            values = changes.loc[key, col].to_numpy()

            def px(v, x=x, lo=lo, hi=hi):
                return x + 126 * (v - lo) / (hi - lo)

            v = values.mean()
            c = APRICOT if v > 0 else LAKE
            rule(ax, x, y + 16, x + 126, y + 16, LINE, 2)
            rule(ax, px(0), y + 5, px(0), y + 27, INK, 1)
            rule(ax, px(0), y + 16, px(v), y + 16, c, 11)
            for j, value in enumerate(values):
                ax.scatter(
                    px(value),
                    y + 16 + (j - 1) * 5,
                    s=45,
                    fc=PAPER,
                    ec=INK,
                    lw=1.5,
                    zorder=5,
                )
            label(
                ax,
                x + 63,
                y - 13,
                f"{v:+.1f}%".replace("-", "−"),
                21,
                MONO,
                TINTS[c],
                "bold",
                "center",
            )
        rule(ax, 25, y + 47, 537, y + 47)
    label(ax, 26, 33, "Paired change", 24, SERIF, weight="bold")
    label(ax, 305, 33, "MAE", 20, weight="bold", ha="center")
    label(ax, 473, 33, "Residual", 20, weight="bold", ha="center")
    rule(ax, 25, 56, 537, 56)
    label(ax, 26, 541, "MAE   −20 to +20%        Residual   −60 to 0%", 17, color=QUIET)
    export(fig, OUT / "overview_mobile.png")


def matched_tables():
    """Publish the full warm and cold comparisons in one scannable location."""
    frame = pd.read_csv(BASE / "data/matched.csv")
    tasks = {
        "aneumo": "Aneumo",
        "advection": "Advection",
        "reaction_diffusion": "Reaction–diffusion",
        "burgers": "Burgers",
        "allen_cahn": "Allen–Cahn",
    }
    lines = [
        "# Matched DGCNN results",
        "",
        "For each task and seed, we selected one supervised checkpoint by validation MAE. All 16 methods started from that checkpoint with fresh optimizer and method states. We evaluated them after 100 more epochs. The tables report the mean ± sample standard deviation over seeds 2025, 2026 and 2027.",
        "",
        "![Paired changes from supervised continuation](../figures/gallery/exports/overview.png)",
        "",
        "Each dot compares CGTC with supervised continuation for one seed. The bars average the three percentage changes. Residual units differ across equations.",
        "",
        "The [per-seed scores](../figures/gallery/data/matched.csv) include both warm and cold starts. The [training protocol](experiments.md#matched-comparisons) describes checkpoint selection and the budget for each comparison.",
        "",
    ]

    def tab(group, task, count):
        rows = frame[(frame.start == group) & (frame.benchmark == task)]
        assert len(rows) == count * 3 and not rows.duplicated(["method", "seed"]).any()
        assert group == "Cold" or rows.epochs.eq(100).all()
        metrics = ["mae", "lp95"] + (["jsd"] if task == "aneumo" else [])
        lines.extend(
            [
                "| Method | "
                + ("V-MAE" if task == "aneumo" else "MAE")
                + " | Lₚ⁹⁵ |"
                + (" JSD |" if task == "aneumo" else ""),
                "|:---|" + "---:|" * len(metrics),
            ]
        )
        for method, g in rows.groupby("method", sort=False):
            assert sorted(g.seed) == [2025, 2026, 2027]

            def fmt(v):
                return f"{v:.4f}" if v >= 0.0001 or v == 0 else f"{v:.2e}"

            values = [f"{fmt(g[k].mean())} ± {fmt(g[k].std(ddof=1))}" for k in metrics]
            title = "**CGTC**" if method == "CGTC" else method
            lines.append("| " + title + " | " + " | ".join(values) + " |")
        assert lines[-1].startswith("| **CGTC**")
        lines.append("")

    for task, title in tasks.items():
        lines.extend(["## " + title.replace("–", "-"), ""])
        if task == "aneumo":
            lines.extend(
                [
                    "V-MAE measures normalized velocity error. Lₚ⁹⁵ measures the tail of absolute divergence in physical coordinates. JSD compares speed distributions. The evaluation uses per-case target ranges from labeled test cases. See the [normalization protocol](experiments.md#aneumo).",
                    "",
                ]
            )
        elif task == "advection":
            lines.extend(
                [
                    "For all four controlled equations, MAE measures error in the normalized scalar field. We compute the 95th percentile of the absolute equation residual in the original units. The same 100 test cases per equation are held out across all three seeds.",
                    "",
                ]
            )
        tab("Warm", task, 16)
    lines.extend(
        [
            "## Cold starts",
            "",
            "We also trained four methods from random initialization on Aneumo and Burgers. For each seed, the cold run lasted as long as the supervised stage and the 100 subsequent epochs combined.",
            "",
        ]
    )
    for task in ["aneumo", "burgers"]:
        epochs = (
            frame[(frame.start == "Cold") & (frame.benchmark == task)]
            .groupby("seed")
            .epochs
        )
        assert (epochs.nunique() == 1).all()
        lines.extend(
            [
                "### " + tasks[task] + " from scratch",
                "",
                "Seeds 2025, 2026 and 2027 ran for "
                + ", ".join(str(v) for v in epochs.first().tolist()[:2])
                + f" and {epochs.first().iloc[2]} epochs, respectively.",
                "",
            ]
        )
        tab("Cold", task, 4)
    lines.extend(
        [
            "The [PDE supplement](controlled-pdes.md) includes the field maps for all 16 methods and the Burgers sensitivity experiments.",
            "",
        ]
    )
    (BASE.parents[1] / "docs").mkdir(exist_ok=True)
    (BASE.parents[1] / "docs/matched.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--animate", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    matched_tables()
    paired_overview()
    cover()
    acceptance()
    for mobile in [False, True]:
        profiles(args.animate, mobile)
        profiles(args.animate, mobile, eight=True)
