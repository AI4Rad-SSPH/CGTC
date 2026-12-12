"""Generate a printable case atlas. Requires reportlab and the render.py dependencies."""

from collections import Counter
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image
from render import ERROR, FIELD, INDEX, INK, LINE, MUTED, OUT, TASKS, TEAL, field
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

width, height = 800, 632
case = 400
fontdir = Path(mpl.get_data_path()) / "fonts" / "ttf"
for face, suffix in [("normal", ""), ("bold", "-Bold")]:
    pdfmetrics.registerFont(
        TTFont(face, str(fontdir / ("DejaVuSans" + suffix + ".ttf")))
    )
pdf = Canvas(
    str(OUT / "atlas.pdf"), pagesize=(width, height), pageCompression=1, invariant=1
)
pdf.setTitle("CGTC | Controlled PDEs | All experimental settings")
pdf.setAuthor("CGTC")


def text(x, y, label, size=10, bold=False, col=INK, right=False, maxwidth=750):
    face = "bold" if bold else "normal"
    size = min(
        size, maxwidth * size / max(1, pdfmetrics.stringWidth(label, face, size))
    )
    assert size >= 7, (label, size)
    pdf.setFillColor(HexColor(col))
    pdf.setFont(face, size)
    (pdf.drawRightString if right else pdf.drawString)(x, height - y, label)


def rect(x, y, w, h, c):
    pdf.setFillColor(HexColor(c))
    pdf.rect(x, height - y - h, w, h, stroke=0, fill=1)


def image(arr, x, y, w, h, err=False):
    norm = arr / 0.85 if err else (arr + 0.1) / 1.2
    assert norm.min() >= 0 and norm.max() <= 1.00001
    rgb = (ERROR if err else FIELD)(norm[::-1], bytes=True)[:, :, :3]
    pdf.drawImage(ImageReader(Image.fromarray(rgb)), x, height - y - h, w, h)


def header(title, tag):
    n = pdf.getPageNumber()
    pdf.bookmarkPage(f"page{n}")
    pdf.addOutlineEntry(title + "  /  " + tag, f"page{n}")
    text(20, 29, title, 16, True, maxwidth=480)
    text(780, 28, tag, 9.4, True, TEAL, True, maxwidth=265)
    rect(20, 40, 760, 0.85, LINE)


def footer(description):
    rect(20, 597, 760, 0.8, LINE)
    text(20, 617, description, 9, False, MUTED, maxwidth=700)
    text(780, 617, f"{pdf.getPageNumber():02}", 10, True, TEAL, True)
    pdf.showPage()


def start():
    header("Controlled PDEs", "CGTC    /    DGCNN")
    text(22, 83, "Predictions and pointwise errors", 24, True)
    text(
        22,
        109,
        "Four equations, 16 main methods and every additional Burgers setting across three training seeds.",
        11,
        False,
        MUTED,
    )
    text(
        22,
        138,
        "ONE FIXED TEST CASE    /    400    ·    64 SPACE SAMPLES    ×    64 TIME SAMPLES",
        9,
        True,
        TEAL,
    )
    for j, (k, name) in enumerate(TASKS.items()):
        x = 22 + 192 * j
        image(field(INDEX["references"][k + "2025"], case), x, 156, 174, 128)
        text(x, 303, name, 10.7, True)
    text(22, 347, "Page guide", 14, True)
    for j, (pages, label) in enumerate(
        [
            ("02", "Supervised anchors and validation selection"),
            ("03 – 14", "Matched comparison, 16 methods per equation and seed"),
            (
                "15 – 17",
                "Cold starts, feedback access, joint settings and fourth-order time residual",
            ),
            ("18 – 20", "Component ablations"),
            ("21 – 23", "Controller sensitivity"),
            ("24 – 35", "Method-specific strength sweeps"),
            ("36 – 38", "Long-horizon snapshots at epochs 250 and 500"),
        ]
    ):
        y = 369 + j * 22
        text(22, y, pages, 9.8, True, TEAL)
        text(101, y, label, 10.4)
    text(
        22,
        539,
        "Each pair shows the prediction on the left and its absolute error on the right. The number is the case MAE.",
        10,
    )
    text(
        22,
        558,
        "All pages use common color limits. Every comparison uses its fixed budget unless the panel gives an epoch.",
        10,
    )
    text(
        22,
        577,
        "Open the offline viewer to switch cases and checkpoints or to compare test averages over all 100 cases.",
        10,
    )
    footer(
        "510 evaluated runs. Long-horizon runs appear twice. All scores were recorded before display quantization."
    )
    header("Supervised anchors", "VALIDATION ONLY")
    text(22, 75, "When does the shared anchor stop?", 15, True)
    text(
        22,
        98,
        "The stopping rule requires at least 50 epochs. An earlier checkpoint may still have the lowest validation MAE.",
        10,
    )
    for x, title in [
        (22, "Equation"),
        (236, "Seed"),
        (332, "Trained"),
        (444, "Selected"),
        (550, "Best MAE"),
        (668, "Last MAE"),
    ]:
        text(x, 140, title, 10, True, TEAL)
    for j, a in enumerate(INDEX["anchors"]):
        y = 169 + 31 * j
        if j % 2 == 0:
            rect(20, y - 17, 760, 26, "#F0F5F7")
        for x, label in zip(
            [22, 236, 332, 444, 550, 668],
            [
                TASKS[a["task"]],
                a["seed"],
                a["actual_epochs"],
                a["selected_epoch"],
                f"{float(a['best_validation_MAE']):.5f}",
                f"{float(a['last_validation_MAE']):.5f}",
            ],
        ):
            text(x, y, str(label), 10.7, x == 22)
    text(
        22,
        553,
        "All 12 anchors met the recorded early stopping rule. The Burgers run for seed 2027 needed 262 epochs.",
        10,
    )
    footer("No test predictions were recorded for the anchor-only runs.")


params = {
    "EMA_alpha": "EMA",
    "PID_gain_group_multiplier": "PID gain ×",
    "event_freeze_epochs": "Freeze epochs",
    "event_lambda_backoff": "Backoff",
    "guard_delta": "δ",
    "guard_rho_max": "Norm cap",
    "max_delta_log_lambda": "Max log step",
    "physical_target_multiplier": "Target ×",
    "fixed_lambda": "λ",
    "initial_physics_precision_multiplier": "Precision ×",
    "initial_physics_to_supervision_logit_ratio": "Ratio",
    "initial_physics_to_supervision_weight_ratio_sum2": "Ratio",
    "auxiliary_loss_scale": "Aux. ×",
    "cagrad_alpha": "α",
    "scalarization_lambda": "λ",
    "relative_training_primary_constraint_relaxation": "Slack",
    "physics_bound_multiplier": "Bound ×",
}


def label(r, f):
    b = r["block"]
    method = INDEX["names"][r["method"]]
    param = "  ".join(f"{params[key]} {v:.4g}" for key, v in r["params"].items())
    if b == "V1":
        return {
            "controller_A_feedback_transfer": "Adaptive / pool A",
            "controller_B_matched_queries": "CGTC / pool B",
            "train_q_matched_queries": "CGTC / training",
        }[r["variant"]]
    if b == "B1":
        return r["variant"].replace("_", " ").capitalize().replace("pid", "PID")
    if b == "F1":
        return f"Cold / {method} · {f['epoch']}"
    if b == "L1":
        return f"{method} · {f['epoch']}"
    if b == "X1":
        return "4th order / " + method
    if b in ["H1", "H2"]:
        return param
    if b == "P1":
        return (
            method.replace("GradAlign (SOAP)", "GradAlign").replace(
                "PID Lagrangian", "PID Lag."
            )
            + " · "
            + param
        )
    return method


rendered = []


def sheet(task, seed, title, rows, note):
    header(title, f"SEED {seed}     /     CASE {case}")
    ref = field(INDEX["references"][task + str(seed)], case)
    image(ref, 20, 49, 56, 56)
    text(89, 72, "Reference", 10, True)
    text(89, 91, "Time ↑    Space →", 9, False, MUTED)
    for j, (x, desc, lo, hi) in enumerate(
        [
            (249, "Left   /   Prediction", -0.1, 1.1),
            (535, "Right   /   Absolute error", 0, 0.85),
        ]
    ):
        text(x, 63, desc, 10, True)
        image(np.linspace(lo, hi, 256)[None, :], x, 72, 230, 9, bool(j))
        text(x, 98, str(lo), 9, False, MUTED)
        text(x + 230, 98, str(hi), 9, False, MUTED, True)
    rect(20, 112, 760, 0.75, LINE)
    assert len(rows) <= 16
    for i, (r, f) in enumerate(rows):
        rendered.append((r["task"], r["seed"], r["block"], r["method"], r["variant"]))
        slot = i
        if "Training protocols" in title and i >= 7:
            slot = i + 1
        if r["block"] == "L1":
            slot = (i % 6) * 2 + i // 6
        x = 21 + (slot % 4) * 193
        y = 130 + (slot // 4) * 119
        u = field(f, case)
        score = f["cases"][case - 400]
        assert abs(abs(u - ref).mean() - score) < 2e-5
        text(
            x,
            y,
            label(r, f),
            9.1,
            True,
            TEAL if r["method"] == "cgtc" else INK,
            maxwidth=137,
        )
        text(x + 178, y, f"{score:.4f}", 8.9, False, MUTED, True)
        image(u, x, y + 7, 87, 87)
        image(abs(u - ref), x + 91, y + 7, 87, 87, True)
    if "Training protocols" in title:
        text(600, 258, "Feedback access", 10, True, TEAL)
        text(600, 278, "Adaptive PINN uses pool A.", 9)
        text(600, 294, "CGTC uses pool B or training", 9)
        text(600, 308, "cases for residual feedback.", 9)
        text(411, 504, "Fourth-order time differences", 10, True, TEAL)
        text(411, 524, "The last row changes the time derivative in the residual.", 9)
        text(411, 541, "Read its residual scores within that protocol.", 9)
    if "Long horizon" in title:
        text(22, 510, "Reading each pair", 10, True, TEAL)
        text(
            22,
            531,
            "Compare how each prediction and its pointwise error change as optimization continues for 250 more epochs.",
            10,
        )
        text(
            22,
            549,
            "The horizontal coordinate is space. The vertical coordinate is the solution time within one trajectory.",
            10,
        )
    footer(note)


def rows(task, seed, blocks, cp="common_budget"):
    return [
        (r, next(f for f in r["fields"] if cp in f["modes"]))
        for block in blocks
        for r in INDEX["runs"]
        if r["task"] == task and r["seed"] == seed and r["block"] == block
    ]


start()
seeds = [2025, 2026, 2027]
for task in TASKS:
    for seed in seeds:
        sheet(
            task,
            seed,
            TASKS[task] + "   /   All methods",
            rows(task, seed, ["A1"]),
            "100 epochs after the shared anchor. Values show normalized case MAE.",
        )
for blocks, title, note in [
    (
        ["F1", "V1", "H2", "X1"],
        "Training protocols",
        "Cold panels include total epochs. Feedback, joint settings and fourth-order residual runs use 100 warm epochs.",
    ),
    (
        ["B1"],
        "Component ablations",
        "Each variant is compared with the complete CGTC run on the last panel. All panels use 100 warm epochs.",
    ),
    (
        ["H1"],
        "Controller sensitivity",
        "Each panel varies one controller setting. All panels use 100 warm epochs.",
    ),
    (
        ["P1"],
        "Strength sweep",
        "Each row varies one method-specific parameter. All panels use 100 warm epochs.",
    ),
    (
        ["L1"],
        "Long horizon",
        "Each pair of panels compares the same method at epochs 250 and 500. Values show normalized case MAE.",
    ),
]:
    for seed in seeds:
        data = rows(
            "burgers",
            seed,
            blocks,
            "stress_epoch250" if blocks == ["L1"] else "common_budget",
        )
        if blocks == ["L1"]:
            data += rows("burgers", seed, blocks, "stress_epoch500")
        if blocks == ["B1"]:
            data += [rows("burgers", seed, ["A1"])[-1]]
        for offset in range(0, len(data), 16):
            sheet(
                "burgers",
                seed,
                "Burgers   /   "
                + title
                + (f"   {offset // 16 + 1}/4" if blocks == ["P1"] else ""),
                data[offset : offset + 16],
                note,
            )
assert len(Counter(rendered)) == 510 and pdf.getPageNumber() == 39
pdf.save()
