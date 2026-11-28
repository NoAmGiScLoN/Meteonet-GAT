# E7 — Amortised source encoder: one forward pass per cell instead of a fit

**Status:** archived outputs of the code at commit `2ddfa15` (branch `feat/e7-source-encoder`, merged in PR #5).
Part of the [README](../../README.md) study. This run supports decisions D32–D35. Its outcome led to D30 (E8).

## Question

The E5 adaptive fits describe a cell well (median nrmse 0.09–0.17 by class) but take seconds to minutes per cell.
The census of 2016–2018 counts about 4.1 M cells of 50 px or more, about 16,000 Jetson-hours of fitting. So:

1. Can a convolutional network, trained without labels against the radar, output a cell's diff7 sources in one pass?
2. How close does it get to E5, alone and followed by a short refinement fit (warm-started from its sources)?
3. Does the result fit a budget of about 36 h on the Jetson for the full dataset?

## Setup

- **Code.**
  - **Data:** `src/data_split.py` (split by 3-day blocks, E5 benchmark days ±1 excluded),
    `src/cell_selection.py`, `src/cell_shards.py`, `src/cell_shard_dataset.py`, `scripts/extract_cells.py`.
  - **Model and training:** `src/source_encoder.py`, `src/encoder_loss.py`, `src/size_batching.py`,
    `src/encoder_step.py`, `src/encoder_train.py`, `src/encoder_ckpt.py`, `src/encoder_val.py`, `src/train_guard.py`,
    `src/prefetch.py`.
  - **Evaluation:** `src/encoder_eval.py`, `src/encoder_adoption.py`, `src/encoder_insertion.py`,
    `src/refine_batching.py`, `scripts/probe_insertion.py`, `scripts/refine_batch_sweep.py`.
  - **Jetson stages:** `scripts/run_jetson_e7.sh`.
- **Cells** (`results/cells/`): 200,000 training cells (80k / 60k / 40k / 20k for 50–200 / 200–1000 / 1000–5000 /
  ≥ 5000 px) and 12,500 validation cells, drawn from 2016–2018 in 3-day blocks. A test split exists in the split
  table but no test cells were extracted. Shards total 3.0 GB.
- **Encoder.** A fully convolutional U-Net (base 24 channels, depth 4, 1,122,225 parameters).
  - **Input:** 3 channels (√ rate, cell mask, valid mask), padded to a multiple of 32.
  - **Output:** heads at half resolution, decoded at every position into diff7 raw parameters
    `[x, y, A, a, b, θ, τ = 0, w]` and a gate.
  - **Inference:** keeps gates ≥ 0.5, removes duplicates by non-maximum suppression and keeps at most
    min(128, ⌊0.5 · area / 7⌋) sources (the cap and compression limit of D24–D25).
- **Training.** The loss compares the rendered sources with the observed radar (√ domain), plus a sparsity term, a
  binarisation term and, during warm-up epochs, a heatmap term on greedy peak maps.
  - **Batches:** up to 400,000 pixels.
  - **Precision:** bf16 for the network on CUDA, fp32 rendering.
  - **Optimiser:** AdamW with cosine decay and gradient clipping at 5.
  - **Guards:** a step with non-finite values is skipped and logged.
- **Benchmark.** The E5 cells of 2016 and 2017 (40 per class and year, 320 cells), compared with their E5 fits.
  - **Adoption rule:** per class, in both years, median nrmse ≤ E5 + 0.005 with refinement (+ 0.02 without), and
    parameters per pixel ≤ 1.1 × E5.
  - **Refinement:** Adam on the encoder's sources for 0–400 iterations. It moves sources and does not add any.
- **Hardware:** training and benchmark on the Jetson Orin Nano (2026-11-23 to 2026-11-26); probes on the Mac CPU.

## Reproduce

```bash
git checkout 2ddfa15
python scripts/extract_cells.py --start 2016-01-01 --end 2018-12-31 --out results/08_e7_cells      # Mac, then copy
STAGES="0 1 2 3 4" PY=~/gatenv/bin/python bash scripts/run_jetson_e7.sh                              # Jetson: run 1
TRAIN_DIR=results/10_e7/train_v2 INIT_FROM=results/10_e7/train/best.pt WARMUP_EPOCHS=0 \
  STAGES="2 3 4" PY=~/gatenv/bin/python bash scripts/run_jetson_e7.sh                                # run 2
PYTHONPATH=src python src/encoder_train.py --shards results/08_e7_cells --out results/10_e7/train_v3 \
  --device cuda --epochs 5 --warmup-epochs 0 --lr 3e-4 --warmup-steps 500 \
  --init-from results/10_e7/train_v2/best_step8500.pt --resume                                      # run 3
TRAIN_DIR=results/10_e7/train_v3 STAGES="3 4" PY=~/gatenv/bin/python bash scripts/run_jetson_e7.sh   # benchmark
```

The probe commands are in the headers of `scripts/probe_insertion.py` and `scripts/refine_batch_sweep.py`.

## Key results

### Run 1: gate collapse and NaN on large cells (`results/train_v1/`)

The first run used learning rate 10⁻³ over 20 planned epochs, with 2 warm-up epochs.

- **Gate collapse.** Validation improved to 0.505 at step 20,000 (all classes, 2,000 cells), then the small classes
  collapsed after the warm-up heatmap stopped (step 18,764: full validation, 12,500 cells; the other two columns:
  validation subset, 2,000 cells):

  | Validation nrmse | Step 18,764 | Step 20,000 | Step 22,500 |
  |---|---|---|---|
  | 50–200 | 0.60 | 0.65 | **1.00** |
  | 200–1000 | 0.56 | 0.57 | **0.95** |
  | 1000–5000 | 0.49 | 0.43 | 0.67 |
  | ≥ 5000 | 0.45 | 0.36 | 0.37 |

  A source rendered as amplitude × gate, so the network could lower a gate and raise the amplitude for the same
  field. The sparsity term charged the sum of the gates, which made that trade pay. On 50–200 px cells the mean
  number of active sources fell from 6.7 to 0.7–0.9 while the training loss stayed the same. Inference keeps only
  gates ≥ 0.5, so it kept nothing: an nrmse of 1.0 means an empty render.
- **NaN on large cells.** All 47 skipped steps (`skipped_batches.csv`) were in the ≥ 5000 px class. The soft clamp on
  the radius ends with an inverse softplus, `log(expm1(s))`, which overflows in float32 above s ≈ 88.7. The clamp
  limit grows with the crop, so only crops wider than about 356 px could reach it.

### Run 2: fixed losses, then drift (console figures; the CSVs stayed on the Jetson)

Restarted from the step-20,000 weights with a fresh optimiser and no warm-up, after three fixes (D33, D34):

- a **hard gate**: training renders exactly what inference keeps, with a straight-through gradient;
- **sparsity only above the compression limit**;
- a **stable inverse softplus**, `s + log(−expm1(−s))`, and a bound on the raw radius.

At step 3,000 all classes were already better than run 1's best (0.33 / 0.26 / 0.22 / 0.29, all 0.28). Gates were
binary, and no step was skipped. At step 8,500 the overall validation was 0.262. The Jetson then froze at step about
8,800 (no swap; 8 GB of swap were added). After the resume, validation drifted up at a learning rate still near
10⁻³: 0.287–0.290 overall and 0.33–0.35 on ≥ 5000 px at steps 23,000–24,500. Run 2 was stopped and its step-8,500
weights kept.

### Run 3: fine-tuning at a lower rate (`results/train_v3/`, `results/logs/train_v3.log`)

From run 2's step 8,500, learning rate 3 × 10⁻⁴ with cosine decay over 5 epochs (46,928 steps, 6.8 h, no skipped
step). The error fell steadily, with no drift. Full validation set (12,500 cells), one evaluation per epoch:

| Class | After epoch 1 (step 9,376) | End (step 46,928) | Median K |
|---|---|---|---|
| 50–200 | 0.306 | **0.293** | 5 |
| 200–1000 | 0.240 | **0.225** | 19 |
| 1000–5000 | 0.196 | **0.186** | 78 |
| ≥ 5000 | 0.255 | **0.249** | 128 |
| all | 0.249 | **0.238** | |

`results/train_v3/best.pt` (best sub-validation, 0.238, near step 37,000) is the encoder used to build the node
dataset (E8). Its SHA-256 `e23e3a14…` is recorded in the E8 run config.

### Benchmark against E5 (`results/bench/`, Jetson, run 3 weights, 2016 + 2017)

Median nrmse, 80 cells per class (`adoption_table.csv`):

| Class | E5 | Encoder alone | + 25 iter | + 100 iter | + 200 iter | Passes (both years) |
|---|---|---|---|---|---|---|
| 50–200 | 0.169 | 0.291 | 0.210 | 0.171 | **0.167** | at 200 iterations |
| 200–1000 | 0.093 | 0.221 | 0.149 | 0.119 | 0.114 | no |
| 1000–5000 | 0.091 | 0.192 | 0.128 | 0.102 | 0.097 | no |
| ≥ 5000 | 0.123 | 0.234 | 0.174 | 0.141 | 0.130 | no |

Without refinement the encoder is 0.10–0.13 above E5 in every class. Refinement closes most of the gap, but only
the smallest class meets the rule within 200 iterations.

### Source insertion and more iterations (`results/probes/`, Mac CPU, 40 cells per class and year)

Insertion adds sources at the peaks of the leftover error before refining ("×1.5": up to 1.5 × the encoder's count).
On run 3's weights, the cheapest setting that passes in both years:

| Class | Setting | 2016 nrmse (E5) | 2017 nrmse (E5) | Parameters / E5 |
|---|---|---|---|---|
| 50–200 | encoder, 100 iterations | 0.159 (0.164) | 0.179 (0.175) | 0.89 / 0.92 |
| 200–1000 | ×1.5, 200 iterations | 0.082 (0.089) | 0.102 (0.098) | 1.10 / 1.01 |
| 1000–5000 | **none passes** | | | |
| ≥ 5000 | encoder, 400 iterations | 0.111 (0.110) | 0.141 (0.137) | 1.00 / 1.00 |

For 1000–5000 px no fixed insertion factor passes both years. The encoder places about 0.31–0.34 sources per pixel
in both years, while E5, which stops at its 0.1 target, uses 0.25 in 2016 and 0.40 in 2017. In 2016 the encoder
already beats E5's error (0.081) with 1.24 × its sources; in 2017 it needs insertion (0.085), which costs 1.21 ×.
An adjust-to-target step (insert or remove sources per cell against the 0.1 target) was proposed and deferred.

### Throughput (`results/bench/throughput.csv`, `results/batch_sweep_console.txt`)

Projected for the 4.1 M cells on the Jetson:

| Pipeline | Hours |
|---|---|
| Encoder alone | **1.8** |
| + 25 iterations | 75 |
| + 200 iterations | 709 |
| Per-class mix that passes (100 / 200 / 300 / 400 iterations), current groups | 616 |
| Same, best group size per class | **300** |

Refining larger groups of cells helps the small classes (×10 for 50–200 px), which were limited by launch
overhead. The ≥ 5000 px class is compute-bound (×1.3; groups of 64 run out of memory). It takes 200 of the 300 h.
The measured encoding of the full dataset in E8 took 2.6 h, including reading and cropping.

## Decisions

- [D32](../../README.md#9-decision-log) **Amortised encoder:** a stride-2 U-Net (1.12 M parameters) trained
  against the radar through the diff7 renderer. Inference keeps gates ≥ 0.5 with duplicate removal and the D24–D25
  source limits.
- [D33](../../README.md#9-decision-log) **Hard gate and sparsity above the compression limit only.** Training renders
  what inference keeps, which removes the gate-for-amplitude trade behind the collapse.
- [D34](../../README.md#9-decision-log) **Numerically stable radius decoding:** stable inverse softplus and a soft
  bound on the raw radius. No step was skipped after the fix.
- [D35](../../README.md#9-decision-log) **Fine-tune at 3 × 10⁻⁴ over 5 epochs** from the best earlier weights. The
  rate near 10⁻³ drifted; the lower rate gave the final 0.238.
- **Outcome:** refinement to E5 quality does not fit the budget (300 h at best against 36 h), so the node dataset
  uses the encoder alone ([D30](../../README.md#9-decision-log), [E8 report](../E8_node_dataset/report.md)).

## Caveats

- **The encoder does not meet the adoption rule on its own.** It is 0.10–0.13 nrmse above E5. Whether that matters
  for forecasting is not measured; a comparison of encoder-only and refined inputs on a few days is planned.
- **No test-split evaluation.** All figures are validation or E5-benchmark cells.
- **Benchmark inputs differ slightly from training.** `encoder_eval.encode_cells` uses a mask of rate > 0 and an
  all-valid mask; training (and E8) use the cell's label and the real missing-data mask. Cells with missing data or
  rain-free holes may be scored differently.
- **Group size changes small-cell results slightly.** In the batch sweep one 50–200 px cell's error moved by 0.0014
  between group sizes (1 × 10⁻⁴ was expected). The median did not change. Not investigated.
- **Logging.** In hard-gate mode the training log's count of active sources overstates what inference keeps (an
  open review item).
- **Probe timings are Mac CPU times;** only the benchmark and the batch sweep are Jetson timings.
- **Run 2's CSVs and the batch sweep CSVs stayed on the Jetson;** their figures come from the console output.
- **The Jetson freeze** during run 2 is attributed to shared-memory pressure without swap. It was not proven; no
  freeze occurred after swap was added.
- **Not archived:** the cell shards (3.0 GB, `results/08_e7_cells/`, rebuilt by `extract_cells.py`), the
  intermediate checkpoints, `tegrastats.log` and the per-cell refinement outputs of the first probe.
