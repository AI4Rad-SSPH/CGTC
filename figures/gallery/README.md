# Redrawing the CGTC results

[Project](../../README.md) · [Controlled PDEs](../../docs/controlled-pdes.md) · [Supplementary flow experiments](../../docs/gallery.md)

Install the [project requirements](../../requirements.txt) and run these commands from the repository root.

## Cover and matched tables

```bash
python figures/gallery/source/front.py --animate
```

[Front-page source](source/front.py) · [Cover](exports/cover.png) · [Eight methods](exports/wave8.gif) · [Mobile animation](exports/wave8_mobile.gif) · [Paired changes](exports/overview.png)

The cover and its [mobile layout](exports/cover_mobile.png) use the [Donghua University emblem](https://www.dhu.edu.cn/5952/list.htm) and the Shanghai Sixth People’s Hospital emblem. The [local assets](assets) are required to redraw the covers.

The cover layers the Burgers reference profiles at time indices 0, 4, 9, 15, 23, 33, 46 and 63 for case 400 and seed 2025. The angle and spacing are illustrative. The quantitative animation uses all 64 frames on fixed axes. It uses the stored fields from the same case and the original MAEs at epoch 100. Bands span the gap between reference and prediction.

The homepage shows eight methods at their default settings. The [four-panel comparison](exports/wave.gif) in the controlled PDE analysis includes the separate PCGrad strength sweep. The same command renders both layouts, static alternatives for reduced motion and the [acceptance banner](exports/accepted.png).

The renderer also writes the five warm tables and two cold tables to `docs/matched.md` using [matched.csv](data/matched.csv). Each mean and sample standard deviation uses three seeds. The overview plots the change within each seed, then averages those changes. Its two axes have different scales.

## Supplement and fields

```bash
python figures/gallery/source/plot.py --animate
```

The plotting script uses Matplotlib with an off-screen backend, NumPy, pandas and Pillow. It writes 300 dpi PNG figures and SVG files with editable labels to [exports](exports). The field heatmaps within the SVG files retain raster cells. Omit `--animate` to skip the GIF. No training, network requests, original run directories or private patient tables are needed.

The [16-method atlas](../pde/README.md) has a separate renderer for all methods, additional experiments, seeds and checkpoints.

## Matched comparisons and controller traces

```bash
python figures/gallery/source/evidence.py --animate
```

This script redraws the following figures without training. It reads the saved comparison metrics and feedback records, then checks the recorded action sequence against the current and smoothed conflict scores. It writes a PNG preview and an editable SVG for each figure. The optional animation includes all 64 stored times. Every path is relative to this repository.

| View | Source | What to read |
|:---|:---|:---|
| [Burgers animation](exports/burgers_profiles.gif) · [First frame](exports/burgers_profiles.svg) | [Atlas fields](../pde/data) | Same sample, time, axes and budget for supervision, two PCGrad settings and CGTC. |
| [Paired results](exports/paired_pde.svg) | [Atlas metrics](../pde/data/metrics.csv) | Each marker compares a method with supervised continuation on the same task and seed. |
| [Controller actions](exports/feedback.svg) | [Epoch records](data/feedback.csv) | Event selection and eligible PID updates are counted separately. |

[Rendering code](source/evidence.py) · [Interpretation and method limits](../../docs/controller.md)

## Source tables

| File | Rows | Scope |
|:---|---:|:---|
| [matched.csv](data/matched.csv) | 264 | Held-out aggregate metrics by method, task, start and seed. There are 240 warm runs across five tasks and 24 cold runs on Aneumo and Burgers. |
| [paired_pde.csv](data/paired_pde.csv) | 180 | Derived from the main PDE metrics. Percentage changes and qualifying pairs at five descriptive MAE tolerances. |
| [feedback.csv](data/feedback.csv) | 1,500 | First 100 warm epochs on five tasks and three seeds. Includes raw conflict score, conflict EMA, event, PID eligibility, end-of-epoch base weight, unweighted feedback MSE and setpoint. |
| [adamw.csv](data/adamw.csv) | 90 | Same-batch one-step probes from Aneumo and Burgers. The epoch identifies the saved state before the probe. |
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
