# E9a — Forecaster data: radar target store and reference scores on val

**Status:** archived outputs of the runs made with the code at commit `3c683eb` (branch `feat/gat-data`); the
tables in `results/` come from `baseline_stats.py`, added in the commit that adds this report. Part of the
[README](../../README.md) study and the first half of E9 (the GAT-LSTM forecaster). This run supports decisions
D36–D38.

## Question

The forecaster (README §1.2) predicts each tracked cell's diff7 sources 5 min ahead and is trained through the
renderer against the radar (D30). Before training it:

1. Can the radar targets be stored once, aligned with the E8 nodes, so that training never reads the 2.55 GB/day
   radar files?
2. How good are the references the model must beat (persistence, advection) and the floor it cannot beat (the
   E7 encoder's own reconstruction of the target cells), at 5, 15 and 30 min on the validation split?

## Setup

- **Code.**
  - `src/target_store.py`, `src/target_build.py`: the target store and its resumable builder.
  - `src/cell_join.py`, `src/build_common.py`: the tracker join and the month and file helpers, shared with E8.
  - `src/seq_windows.py`: training windows.
  - `src/window_data.py`: node frames, lineage hand-over and descent masks.
  - `src/target_frames.py`: dense target frames on the device.
  - `src/image_loss.py`: whole-frame rendering, loss and scores.
  - `src/gat_baselines.py`, `src/gat_eval.py`: the references and their evaluation.
  - `scripts/run_jetson_targets.sh`: the Jetson stages (inputs, smoke, full build, summary, references).
- **Target store** per month (`results/12_targets/<YYYY-MM>/`), row-aligned with `nodes.parquet`:
  - each node's cell mask, bit-packed over its window, and its raw in-cell values (int16);
  - per frame, the missing-data mask as a XOR against one reference mask per file, and the untracked rainy pixels
    as flat indices;
  - `month_summary.json`, then `DONE`.

  Rate in mm/h = raw × 12 / 100. Each month is validated before writing:
  - keys and windows equal to the nodes;
  - mask area equal to `area_px`;
  - every in-cell value above the 1 mm/h threshold;
  - every node timestamp present among the frames.
- **Loss domain (D38).** For an origin j and a horizon k:
  - all cells of j are predicted and rendered into the full 565 × 784 frame;
  - the target is the tracked cells at j + k that descend from a cell of j through the lineage, so merges and
    splits need no matching;
  - births, untracked rain and missing pixels are ignored;
  - every other pixel is zero rain, so a cell that dies must fade.
- **References.**
  - *Persistence*: the sources of j, unchanged.
  - *Advection*: every source moved by k × the tracker velocity of its cell. The velocity is estimated at j from
    past frames only.
  - *Encoder floor*: the E7 sources of the target cells themselves. It measures the representation's own error on
    the same target, not a forecast.
- **Evaluation.**
  - Windows of 23 frames, all inside one 3-day block of the val split (D37), stride 12, with no missing frame.
    Benchmark days are excluded.
  - Per window: 6 frames of burn-in, then 12 origins, each scored at k = 1, 3 and 6 steps (5, 15 and 30 min).
  - Scores per frame: NRMSE on √rate, the same definition as the fitter. It is undefined when the target holds no
    rain, so those frames are counted apart, with the false-alarm mass predicted on them.
  - CSI at 1 and 10 mm/h (the critical success index: hits divided by the union of predicted and observed rainy
    pixels).
  - NRMSE per target cell, in the cell's window, by E8 size class.
- **Hardware:** Jetson Orin Nano 8 GB (CUDA for rendering). Store build: 52 min. Reference evaluation: 2,476
  windows in 3,008 s.

## Reproduce

```bash
# on the Jetson, with DATA/, results/09_tracking_v2, results/11_nodes and the diffusion LUT (results/03_variable_sources):
STAGES="0 1" PY=~/gatenv/bin/python bash scripts/run_jetson_targets.sh     # inputs + 1-day smoke, workers 1 and 2
STAGES="2 3" PY=~/gatenv/bin/python bash scripts/run_jetson_targets.sh     # full store (--resume) + summary, ~52 min
STAGES="4" PY=~/gatenv/bin/python bash scripts/run_jetson_targets.sh       # references on val, ~50 min
# on the Mac, after copying results/13_gat/baselines_val back:
PYTHONPATH=src python archive/E9_gat_lstm/01_targets_baselines/baseline_stats.py results/13_gat/baselines_val \
    archive/E9_gat_lstm/01_targets_baselines/results
```

## Key results

### Target store

- 36 months, 315,597 frames, 4,528,499 cells, equal to the E8 nodes in every month.
- 9.72 GB in total. In-cell values take 5.0 GB, the missing-data XOR masks 2.4 GB, the cell masks 1.1 GB and the
  untracked pixels 0.59 GB.
- About 55,000 pixels per frame (12 %) are missing, and the mask barely changes from frame to frame. Storing it
  as a XOR against one reference per file is what keeps it at 2.4 GB.
- The 1-day smoke build gave identical outputs with 1 and 2 workers.

### References on val (`results/summary.csv`)

Median frame NRMSE, with the mean CSI at 1 mm/h after the dot:

| Method | 5 min | 15 min | 30 min |
|---|---|---|---|
| Persistence | 0.732 · 0.47 | 1.123 · 0.23 | 1.275 · 0.14 |
| Advection | **0.539** · 0.60 | **0.824** · 0.41 | **1.024** · 0.28 |
| Encoder floor | 0.270 · 0.75 | 0.267 · 0.76 | 0.263 · 0.76 |

- Scored frames: 17,937 / 17,569 / 16,990. Frames without observed rain in the scored domain: 11,775 / 12,143 /
  12,722 (about 40 %).
- On those dry frames, the mean false-alarm mass of advection is 0.9 / 6.0 / 20.0 mm/h × px, and persistence's
  is 1.1 / 7.9 / 26.7.
- A 50-window trial gave advection medians within 0.004 of these. The floor differed by up to 0.010 and
  persistence by up to 0.035.

### Paired differences (`results/paired.csv`)

The 95 % intervals resample whole 3-day blocks of the split (34–35 val blocks), because neighbouring windows
overlap and nearby days share weather. Resampling single windows gave intervals 4–5 times narrower.

| Comparison | 5 min | 15 min | 30 min |
|---|---|---|---|
| Advection − persistence, mean | −0.180 [−0.214, −0.146] | −0.265 [−0.303, −0.227] | −0.226 [−0.257, −0.198] |
| Advection better on | 87 % of frames | 91 % | 90 % |
| Floor − advection, mean | −0.280 [−0.291, −0.270] | −0.572 [−0.587, −0.560] | −0.801 [−0.822, −0.782] |

The gap between advection and the floor is the room left for the forecaster. It grows from 0.28 at 5 min to 0.80
at 30 min, while the floor stays flat. Almost all of advection's error therefore comes from what it does not
model (growth, decay, deformation, velocity error), not from the representation.

### By season (`results/by_season.csv`)

Advection's median varies by at most 0.04 across seasons at any horizon (5 min: 0.529 in DJF to 0.554 in SON).
Persistence is worst in DJF at 5 and 15 min. Winter has the most scored frames (5,119 at 5 min, against
4,123–4,436 for the other seasons).

### By cell size (`results/cells_by_class.csv`)

Median NRMSE per target cell, with the share of cells above 1 in brackets. A cell above 1 is worse than predicting
no rain in its window:

| Class (px) | Floor | Advection 5 min | Advection 15 min | Advection 30 min | Persistence 30 min |
|---|---|---|---|---|---|
| 35–49 | 0.37 | 0.75 (21 %) | 1.11 (67 %) | 1.23 (80 %) | 1.00 (48 %) |
| 50–199 | 0.31 | 0.61 (7 %) | 0.91 (38 %) | 1.05 (63 %) | 1.00 (59 %) |
| 200–999 | 0.25 | 0.51 (3 %) | 0.80 (20 %) | 0.97 (42 %) | 1.05 (75 %) |
| 1000–4999 | 0.21 | 0.46 (1 %) | 0.74 (12 %) | 0.92 (31 %) | 1.06 (71 %) |
| ≥ 5000 | 0.26 | 0.41 (0 %) | 0.63 (3 %) | 0.80 (13 %) | 0.94 (38 %) |

- **Small cells are lost quickly.** At 15 min, two thirds of the 35–49 px cells are worse under advection than
  with nothing. A small cell that is misplaced is counted twice: once for the rain it misses and once for the rain
  it puts where there is none. Persistence's median of 1.00 at 30 min means its rain has simply left the window.
  The keep gate of the model can learn to fade such cells.
- **Large cells keep their shape longest.** Advection's best class at every horizon is ≥ 5000 px.
- **The floor is lowest for 1000–4999 px (0.21) and highest for 35–49 px (0.37),** as in E7.

## Decisions

- [D36](../../README.md#9-decision-log) **5-min steps, rolled out.** The model learns t → t + 5 min and reaches
  15 and 30 min by feeding its predictions back in. It is scored at 5, 15 and 30 min.
- [D37](../../README.md#9-decision-log) **The E7 split is reused.** Training and evaluation windows stay inside one
  3-day season-stratified block of one split, never cross a time gap, and exclude the benchmark days.
- [D38](../../README.md#9-decision-log) **The loss is in image space only, additive per frame.**
  - Output: the model outputs a residual update of each source on top of advection, plus a keep gate, with K fixed.
    A zero output is exactly advection.
  - Target: all predicted cells of a frame are rendered and compared with the tracked cells that descend from that
    frame. Births, untracked rain and missing pixels are ignored.
  - Error: NRMSE² on √rate, as in the fitter.

## Caveats

- **The floor is not a forecast.** It uses the target cells' own sources. It bounds what the model can reach
  with the E7 representation, not what is achievable on the radar.
- **About 40 % of scored frames have no target rain.** On those frames the NRMSE is undefined and only the
  false-alarm mass is reported. A forecaster trained on the per-frame loss gets no signal from them; the loss on
  the other frames still penalises dead cells.
- **Ignored pixels favour all methods equally.** Births and untracked rain (all below 50 px) are not scored.
  Rain that appears from nothing is therefore outside this evaluation.
- **The tracker velocity** comes from past frames only. Errors in it, and incomplete lineage (README §4.1), are
  part of advection's score.
- **Only the val split is scored.** The test split stays untouched until the forecaster's final evaluation.
- **Not archived:** the target store (9.72 GB, `results/12_targets/`), `frames.csv` (25 MB) and `cells.csv`
  (172 MB). They are rebuilt with the commands above.
