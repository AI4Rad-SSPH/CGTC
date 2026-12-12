# Redrawing the CGTC results

[Project](../../README.md) · [Controlled PDEs](../../docs/controlled-pdes.md) · [Supplementary flow experiments](../../docs/gallery.md)

From the repository root, install the [project requirements](../../requirements.txt) and run the following command.

```bash
python figures/gallery/source/plot.py --animate
```

The script uses Matplotlib with an off-screen backend, NumPy, pandas and Pillow. It writes 300 dpi PNG figures and SVG files with editable labels to [exports](exports). The field heatmaps within the SVG files retain raster cells. Omit `--animate` to skip the GIF. No training, network requests, original run directories or private patient tables are needed.

The [16-method atlas](../pde/README.md) has a separate renderer for all methods, additional experiments, seeds and checkpoints.

## Source tables

| File | Rows | Scope |
|:---|---:|:---|
| [matched.csv](data/matched.csv) | 264 | Held-out aggregate metrics by method, task, start and seed. There are 240 warm runs across five tasks and 24 cold runs on Aneumo and Burgers. |
| [trajectories.csv](data/trajectories.csv) | 16,384 | Normalized references and two predictions at 4,096 sampled locations per equation. Only generated scalar fields are included. |
| [relative.csv](data/relative.csv) | 11 | Reported relative changes, distributional status and available seed counts from supplementary Tables 2 and 4. |
| [supplement.csv](data/supplement.csv) | 168 | V-MAE, Lₚ⁹⁵, JSD and status from Tables 3, 5, 6, 7 and 11. The steady-flow point estimates have blank seed counts and standard deviations. |
| [cost.csv](data/cost.csv) | 24 | Full training hours and standard deviations over five seeds from Tables 8 and 9. Relative costs use supervision on the same backbone. |
| [sensitivity.csv](data/sensitivity.csv) | 25 | Validation means and rounded selected epochs for the five-by-five sweep in Table 10. The `kl` column is predicted-to-reference KL divergence. |

## Conventions

- **Matched scores.** The `epochs` column records the [comparison checkpoint](../../docs/experiments.md#what-the-reported-budget-counts). The `mae` column holds normalized velocity MAE on Aneumo and normalized scalar MAE on the controlled PDEs. Each `lp95` is computed on the absolute residual in the equation’s physical scale. Only Aneumo receives a distributional status. The paired chart uses 100 × (CGTC / Supervised − 1) within each task and seed, followed by an arithmetic mean across seeds.
- **Fields.** The case is the first entry in each fixed test order for seed 2025, evaluated after 100 warm-start epochs. Space is `x_index / 32 − 1` and time is `time_index / 63`. The code restores the two-dimensional grid before drawing. The animation uses the 64 stored time steps. Lines connect adjacent spatial samples.
- **Supplement.** Relative changes are the paper’s reported values. Recomputing ratios from rounded numbers may give different results. In the transfer chart, a positive residual reduction indicates improvement. The separate [original comparison figures](../../fig/supplement) come from supplementary Figures 1–4 and 6. The script redraws the numerical charts and controlled fields only.

[Plotting source](source/plot.py) · [All numerical inputs](data) · [All exports](exports)
