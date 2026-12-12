# Reproducing the DGCNN comparisons

[Home](../README.md) · [Training methods](methods.md) · [Training code](../CGTC/run.py) · [Controller configuration](../CGTC/configs/cgtc.yaml)

Run all commands from the repository root in the environment described in the [quick start](../README.md#quick-start). The default device is CUDA if available, otherwise CPU. Use `--device cpu` for local checks or `--device cuda:0` to select a GPU.

## Controlled PDEs

```bash
python -m CGTC.pde.build_dataset --output data/pde
python -m CGTC.pde.validate_dataset data/pde
```

The builder creates a new directory, runs validation automatically and refuses to overwrite existing data. The second command repeats validation independently. A successful run reports **2,000 files** and **8,192,000 labeled points**. Check `data/pde/verification.json` for the numerical and split checks. Run Python with its normal assertion checks enabled.

| Task argument | Evolution equation | Solution used for labels |
|---|---|---|
| `advection` | ∂ₜu = −c ∂ₓu | Closed-form Fourier evolution |
| `reaction_diffusion` | ∂ₜu = ν ∂ₓₓu − ρu | Closed-form Fourier evolution |
| `burgers` | ∂ₜu = ν ∂ₓₓu − u ∂ₓu | Fourier pseudospectral ETDRK4 |
| `allen_cahn` | ∂ₜu = ε ∂ₓₓu − κ(u³ − u) | Fourier pseudospectral ETDRK4 |

Each case has a distinct initial condition and parameter draw. The [solver](../CGTC/pde/pde_solvers.py) uses a periodic spatial domain from −1 up to 1 and a time interval from 0 to 1. Nonlinear trajectories are checked against a coarser grid with relative L2 tolerance 0.001. The generator uses a fixed seed so training seeds change the development split and model initialization while preserving the cases.

Each file stores all 4,096 labels on a shuffled 64 × 64 grid. The model receives the coordinates, initial value at the query position and 11 conditioning values. Its scalar prediction uses the `u` channel. The [residual](../CGTC/experiments/operators.py) restores grid order, takes Fourier derivatives in space and applies second-order differences in time. PDE scaling uses the minimum and maximum over the **training fold only**.

| Partition per equation | Cases | Use |
|---|---:|---|
| Training | 320 | Supervised targets and physics gradients |
| Controller A | 20 | Anchor calibration and CGTC residual feedback |
| Controller B | 20 | Reserved for feedback diagnostics |
| Validation | 40 | Checkpoint selection and early stopping |
| Independent test | 100 | Final evaluation |

The first four rows partition the 400 development cases. The test cases stay fixed across all three seeds. These controlled equations were generated for this study.

## Aneumo

Supply authorized, de-identified local tables. No flow dataset, patient mapping or pretrained weights are distributed. Use numeric filenames and disjoint cases under these directories.

```text
data/dataset/aneumo/
├── train/
│   ├── 0000.txt
│   └── ...
└── test/
    ├── 0000.txt
    └── ...
```

Each row contains seven finite values in the order `x y z p u v w`. Whitespace and comma delimiters are supported. The corresponding header is optional. The matched protocol skips the first numeric row, including for headerless tables, so at least 4,097 numeric rows are required. Each pass samples 4,096 points without replacement.

The paper uses 864 development cases and 216 held-out cases. The seeded split assigns 80% of the development pool, rounded down, to training. Two quarters of the remainder, rounded down separately, are reserved for the two controller pools. The remaining cases form the validation set. Without the original ordering, the same seed alone cannot recover the original case assignments. A local `relation.csv` can supply the original ordering using `case_id,split,new_idx`. Source identifiers are used only to sort the cases. Keep the mapping and all run files private. The loader checks for identical point sets across splits. Verify patient-level independence separately before running.

**Interpretation.** Each sampled case uses its own coordinate and target ranges, including for held-out evaluation. This convention needs labeled target ranges and does not establish performance on unlabeled deployments. Training minimizes normalized mean squared error over pressure and three velocity components. Validation uses normalized velocity MAE. The training residual follows the submitted weighted, clipped continuity objective. Test Lₚ⁹⁵ pools absolute divergence in physical coordinates. These metrics have different units.

## Matched comparisons

Choose one of the four task arguments above or `aneumo`. The default input directories are `data/pde` and `data/dataset/aneumo`. Override them with `--data`. Keep the same `--output`, task and seed for a comparison.

```bash
python -m CGTC.run --task burgers --seed 2025 --stage anchor
python -m CGTC.run --task burgers --seed 2025 --stage warm --method sup
python -m CGTC.run --task burgers --seed 2025 --stage warm --method cgtc
python -m CGTC.run --task burgers --seed 2025 --stage cold --method cgtc
```

- **Anchor.** Train a single supervised model for at least 50 epochs. Patience is 30 epochs and the minimum significant improvement is 0.00001. The lowest validation MAE selects the weights. A run reaching 250 epochs without satisfying the patience rule leaves no eligible anchor. The anchor never receives a test score.
- **Warm.** Load the same selected weights, check the data fingerprint and checkpoint digest, and start a fresh optimizer, scheduler and method. Evaluate the checkpoint after exactly 100 additional epochs.
- **Cold.** Start from random weights and apply the specified method from the first epoch. Train for the actual anchor duration plus 100 epochs. Keep model weights across the boundary and reset the optimizer, scheduler and method. The anchor provides the duration and any required calibration statistics. Cold starts do not load its model weights.

The [DGCNN](../CGTC/models/dgcnn.py) uses 12 neighbors and EdgeConv widths of 64, 64 and 128. Full runs use float32, batches of eight cases and 4,096 physics queries per case. AdamW uses a learning rate of 0.0001 and weight decay of 0.0001. The cosine schedule has a 250-epoch period parameter and a minimum rate of 0.00001. GradAlign uses its own SOAP preconditioner. Methods share the training budget but differ in compute cost and feedback access.

### What the reported budget counts

The comparison uses the predetermined `common_budget` checkpoint. All 240 warm-start scores come from epoch 100 after loading the anchor. All 24 cold-start scores come from the epoch equal to that seed’s actual anchor training duration plus 100. The archived runs sometimes continued to collect additional checkpoints. This happened in 119 warm and 14 cold runs. No later checkpoint replaces the fixed-budget score in the results gallery. The released runner ends the comparison at the fixed checkpoint.

### Anchor duration

The 50-epoch minimum applies to the length of training. The best validation checkpoint can come from an earlier epoch. In the recorded experiments, four anchors needed an extension to reach the validation stopping rule.

| Benchmark | Seed | Epochs trained | Best epoch |
|---|---:|---:|---:|
| Aneumo | 2025 | 422 | 392 |
| Aneumo | 2026 | 386 | 356 |
| Aneumo | 2027 | 327 | 297 |
| Burgers | 2027 | 262 | 232 |

The original runs kept the optimizer and early stopping state and held the learning rate at 0.00001 after epoch 250. The current [runner](../CGTC/run.py) stops at that cap and rejects an unconverged anchor. Exact reproduction of these four runs and their dependent comparisons requires the continuation procedure. Increasing the cap alone would let the cosine schedule raise the learning rate again.

### Running the matrix

To run all 16 warm-start methods on a fresh output directory, use the following Bash loop. Run the generator once beforehand. For Aneumo, change the task and supply the local tables.

```bash
set -e
task=advection
for seed in 2025 2026 2027; do
  python -m CGTC.run --task "$task" --seed "$seed" --stage anchor --output runs/matrix
  for method in sup fixed adaptive uncertainty famo gradnorm pcgrad cagrad soap config dcgd nmt du dpm pid_lagrangian cgtc; do
    python -m CGTC.run --task "$task" --seed "$seed" --stage warm --method "$method" --output runs/matrix
  done
done
```

## Reading the outputs

Under `runs/burgers/seed2025/` the split record `split.json` binds the task, case paths, fold, scaling and content fingerprint. The folders `anchor/`, `warm/cgtc/` and `cold/cgtc/` hold independent runs. Existing run directories are protected against overwriting. If a run is interrupted, choose a fresh output directory for a new comparison.

| File | Contents |
|---|---|
| `configuration.json` | Resolved optimizer and controller settings |
| `history.jsonl` | Per-epoch losses, validation MAE and applicable control actions |
| `best.pt` | Validation-selected supervised weights in the anchor directory |
| `common.pt` and `selection.json` | Fixed-budget weights and the selection recorded before test scoring |
| `summary.json` | Anchor statistics or aggregate held-out scores |

Use `test.v_mae` for Aneumo, `test.u_mae` for normalized PDE error and `test.physics_p95` for the pooled absolute residual percentile. `test.source_unit_mae` reports error after reversing the corresponding normalization. For paper comparisons, average the per-seed metrics over 2025, 2026 and 2027. Do not pool predictions across seeds.

On Aneumo, JSD compares normalized speed histograms. M₀.₂ is the fraction of predicted normalized speeds below 0.2. A run is stable when JSD ≤ 0.05 and M₀.₂ ≤ 0.10. It is collapsed when JSD > 0.20 or M₀.₂ > 0.30. Other runs are degraded. These diagnostic thresholds do not apply to the scalar PDEs.

## Compatibility

Use `python -m CGTC.run` for the matched comparisons. The older `CGTC/train.py` and `CGTC/test.py` scripts are retained for the original point-cloud workflow. That workflow uses a different schedule and uses the `test` directory for validation during training. Keep independent evaluation data separate when using those scripts. Use only trusted local files for their cached dataset records.

Run `python -m pytest -q` to check the controller, updates, numerical derivatives, split boundaries and checkpoint handling. The tests use generated fixtures. They do not reproduce the reported training scores.
