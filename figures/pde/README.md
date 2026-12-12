# Controlled PDE atlas

[38-page comparison](plots/atlas.pdf) · [Test scores](data/metrics.csv) · [All 100 case scores](data/case-mae.csv) · [Supervised anchors](data/anchors.csv)

[![The field atlas compares the same Burgers wave at two physics scales with separate scores for the case and the test set.](preview.png)](preview.png)

## Compare two predictions

Download the repository ZIP from GitHub’s **Code** menu, extract it and open [index.html](index.html) in this folder. Keep the folder intact. The viewer runs locally without a server, account or network access. GitHub shows the HTML source. The [PDF](plots/atlas.pdf) and [animations](plots/burgers.gif) open directly on GitHub.

1. **Choose a question.** Start with Burgers at the matched budget. Choose **Supervision** to compare supervised continuation with CGTC. **Physics scale** compares PCGrad at ×1 and ×0.001. **Conflict events** compares CGTC with and without event backoff and attenuation. These last two presets include runs from the strength sweep and ablation study.
2. **Inspect the same time slice.** Select two methods in A and B, then play or scrub through 64 solution times. The dark solid line shows the reference. The dashed and dotted lines show the predictions. Shading marks each gap from the reference. The clock advances physical time.
3. **Check whether the example generalizes.** The case MAE covers all 4,096 points in one trajectory. Test MAE and the residual percentile use all 100 test cases for the selected seed. Try a different seed or change the case from 400 to 450 or 499.
4. **Inspect the full fields.** Below the profiles, open any method to see its prediction and absolute error alongside the reference. The maps and test table use the selected experiment group. Extra comparators are available only in the two-method selector.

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
