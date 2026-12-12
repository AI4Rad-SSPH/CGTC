# Controlled PDE atlas

[38-page comparison](plots/atlas.pdf) · [Test scores](data/metrics.csv) · [All 100 case scores](data/case-mae.csv) · [Supervised anchors](data/anchors.csv)

Open **index.html** from the extracted folder in a current browser. Keep the data directory and both atlas files alongside the HTML. The viewer runs locally with no server or account. GitHub displays HTML source in its file browser. Use the PDF for a quick read.

Select an equation, an experiment, a checkpoint, a seed and a case. Each panel shows the prediction and its absolute error. Select a panel for a larger view with the reference. Play the synchronized spatial profiles to see the 64 solution times. The table under the plots always uses all 100 test cases for the selected seed.

## Coverage

| Group | Test runs | Available comparisons |
|:---|---:|:---|
| A1 | 192 | All 16 methods × four equations × three seeds |
| F1 | 12 | Four cold starts with both matched total duration and epoch 100 |
| B1 | 33 | Eleven controller ablations |
| V1 | 9 | Three feedback access controls |
| H1 | 48 | Sixteen individual parameter variations |
| H2 | 12 | Four joint settings of gradient budget and target |
| P1 | 180 | Four additional strength settings for each of 15 methods |
| L1 | 18 | Six methods continued to epochs 250 and 500 |
| X1 | 6 | Fixed PINN and CGTC using fourth-order time derivatives |

The eight additional groups apply to Burgers. The selector lists only the groups evaluated for each equation. Twelve separate supervised anchors were selected on validation data and have no test predictions.

The 510 test runs include 1,542 checkpoint labels. Several labels can refer to the same epoch of a run. The atlas stores 1,266 distinct checkpoints plus 12 reference sets. Only the matched budget should be used for a fixed-duration comparison. Validation-best and final checkpoints can have different training durations.

## Reading the comparisons

[Paired MAE and residual changes](../../docs/controlled-pdes.md#paired-results) · [PCGrad strength sweep](../../docs/controlled-pdes.md#one-wave-four-settings) · [Controller events](../../docs/controller.md#recorded-actions)

The CAGrad sweep shows the effective α of 0.9 for the upper endpoint on PDF pages 25, 29 and 33. The planned 1.0 was outside this implementation's range. The nominal comparison uses α = 0.5.

## Data conventions

The repository edition contains field maps for fixed test positions 400, 450 and 499, chosen by test order. The numerical results span all 100 test cases. Each heatmap uses the 64 × 64 grid. Coordinates run from −1 to just below 1 horizontally, with time increasing upwards from 0 to 1. All 16-method panels use field limits of −0.10 to 1.10 and absolute error limits of 0 to 0.85.

The reported MAE uses the normalized scalar field. Lₚ⁹⁵ uses the absolute residual in the equation scale. The archive stores original metrics separately from display fields. To keep the diagrams small, each set of fields is quantized to 16 bits using its own recorded range. The display decoder reverses differential coding along time and restores the recorded range before applying the shared colors. All case MAEs were verified against the original scores with an absolute tolerance of 0.00002.

## Recreate the graphics

Run these commands inside this directory with the project dependencies installed.

```bash
python render.py --animate
python render.py --seed 2026 --case 450 --checkpoint best
python -m pip install "reportlab>=4,<5"
python book.py
```

The first command generates the four main comparison figures as PNG and SVG, the animated GIFs and the case heatmap. The second illustrates a different selection. The PDF generator uses case 400 and the matched checkpoint for each comparison, plus the two stress checkpoints for long runs. All scores, animations and static figures use saved evaluations. No retraining is needed.
