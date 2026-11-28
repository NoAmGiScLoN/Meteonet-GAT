# E8 — Node dataset: encoder-only inputs for the forecasting model over 2016–2018

**Status:** archived outputs of the run made with the code at commit `e4ce7ee` (branch `feat/node-dataset`); the
tables in `results/` come from `node_stats.py`, added in the commit that adds this report. Part of the
[README](../../README.md) study. This run supports decisions D30–D31.

## Question

The forecasting model (README §1.2) needs, for every tracked cell of every map, a description of its rain field.
Refining each cell to E5 quality was projected at about 300 h on the Jetson at the best batch grouping, against a
budget of about 36 h. The amortised encoder of E7 describes a cell in one forward pass. So:

1. Can the frozen E7 encoder describe **every tracked cell** of 2016–2018 (4.53 M cells, 315,597 maps) on the Jetson,
   with each node matched exactly to its tracker detection?
2. What does the dataset look like: sources per cell by size, latent values, storage?

## Setup

- **Code.** `src/npz_stream.py` (maps streamed one at a time from the compressed monthly files),
  `src/node_crops.py` (crops of tracked cells, join with the tracker, batches of identical padded shape),
  `src/cell_latent.py` (encoding and pooled latent), `src/node_store.py` (monthly store, validation, reader),
  `src/node_build.py` (resumable driver), `src/atomic_io.py`, `scripts/run_jetson_nodes.sh` (Jetson stages).
- **Cells.** Every tracker v2 detection with `track_id > 0`, including the 35–49 px continuations (D27). The join
  key is `(timestamp, local_id)`: the segmentation is deterministic, and the area and centroid of every cell are
  checked against the tracker.
- **Encoder inputs** follow the E7 training convention: rate in mm/h, the cell's own label as mask, missing data
  marked invalid. Checkpoint `results/10_e7/train_v3/best.pt`, activation threshold 0.5, CUDA with bf16 autocast.
- **Node content** (`results/run_config.json`):
  - **sources:** K diff7 sources in the 8-column raw layout `[X, Y, A, a, b, θ, 0, w]`. X and Y are map pixels; the
    other columns are pre-activation values for the renderer; column 6 (τ) is unused in diff7 and always 0;
  - **latent:** 120 values, the mean over the cell's pixels (weighted by the fraction of each feature pixel inside
    the cell) of the encoder's last decoder layer (24 values, stride 2) and of its bottleneck after ReLU
    (96 values, stride 32), stored as float16;
  - **descriptors:** track id, area, crop box, K.

  Edges (lineage, neighbours) are not stored. They are built at load time from the tracker tables.
- **Store** per month (`results/11_nodes/<YYYY-MM>/`): `nodes.parquet` sorted by key, `latent.npy`, `sources.npy`
  with `src_offset` / `K` per node, `month_summary.json`, then `DONE`. Before writing, every month is validated:
  - one node per tracked detection, with the same track id and area;
  - finite values, sources inside their crop and the map;
  - K no larger than the cap and the compression limit.
- **Checks.** A smoke stage, one full day (2016-06-01, 288 maps) with 2, 3 and 4 reader workers, compared
  byte-for-byte. Then the full run, and an independent revalidation on the Mac (`node_stats.py`).
- **Hardware:** Jetson Orin Nano 8 GB, 2026-11-28 00:52–03:27, 3 reader workers.

## Reproduce

```bash
# from the commit that adds this report (same builder as e4ce7ee, plus the stage-0 import check and node_stats.py)
# on the Jetson, with DATA/, results/09_tracking_v2 and the E7 checkpoint copied:
STAGES="0 1" PY=~/gatenv/bin/python bash scripts/run_jetson_nodes.sh      # smoke, ~1 min
STAGES="2 3" WORKERS=3 PY=~/gatenv/bin/python bash scripts/run_jetson_nodes.sh   # full run, ~2.6 h
# on the Mac, after copying results/11_nodes back:
PYTHONPATH=src python archive/E8_node_dataset/node_stats.py results/11_nodes results/09_tracking_v2 \
    archive/E8_node_dataset/results
```

`--resume` skips months with a `DONE` file. An interrupted run restarts after the last finished month.

## Key results

### Volume and match with the tracker (`results/months.csv`)

36 months, 315,597 maps, **4,528,499 nodes**, equal to the tracker's tracked cells in all three counts (builder,
tracker detections, tracker summaries). 70,735,981 sources. **One cell has no source** (K = 0, 50–199 px). The
revalidation on the Mac passes for every month.

### Throughput (`results/throughput.json`; smoke figures from the console log)

| Run | Workers | Maps/s | Encoding (ms/cell) | GPU waiting | Minimum free memory | Time |
|---|---|---|---|---|---|---|
| Smoke, 1 day | 2 / 3 / 4 | 9.0 / 12.8 / 12.8 | 5.2 / 1.6 / 1.5 | 57 / 80 / 82 % | 4.4–4.5 GB | 22–32 s |
| **Full, 2016–2018** | 3 | **33.9** | **0.81** | 59 % | 1.6 GB | **2.58 h** |

- The smoke outputs were **byte-identical** for 2, 3 and 4 workers.
- In the smoke day only one worker had work (one day lies in one file, and workers take whole files). Its rate,
  12.8 maps/s, is one worker's rate; the 2-worker run was slower because it read the file from disk first. The
  full run spread 108 files over 3 workers and reached 2.6× that rate.
- The run is limited by reading and cropping on the CPU; the GPU waits 59 % of the time. Encoding took 3,655 s in
  total. Peak memory: main process 3.2 GB, workers 1.3 GB each, CUDA 105 MB.

### Sources per cell (`results/k_by_class.csv`)

| Class (px) | Cells | Median K | Mean K | Max K | At the cap (128) |
|---|---|---|---|---|---|
| 35–49 | 392,890 | 2 | 2.4 | 3 | 0 |
| 50–199 | 2,695,915 | 5 | 5.5 | 14 | 0 |
| 200–999 | 1,087,306 | 17 | 20.4 | 71 | 0 |
| 1000–4999 | 268,779 | 74 | 81.7 | 128 | 43,889 (16 %) |
| ≥ 5000 | 83,609 | 128 | 128.0 | 128 | 83,593 (99.98 %) |

Small cells are bounded by the compression limit (at most 3 sources below 50 px, 14 below 200 px). Almost every cell
of 5,000 px or more stops at the cap of 128 (D25).

### Latent values (`results/latent_dims.csv`)

- **53 of the 96 bottleneck values are exactly 0 for all 4.5 M cells** (their ReLU is never active). 58 of the
  120 values have a standard deviation below 10⁻³. About 62 values carry information.
- The 24 decoder values all vary (median standard deviation 0.24).
- Largest absolute value 11.5, far from the float16 range.

### Source values (`results/sources_quantiles.csv`, 7.2 M sampled sources)

Positions cover the whole map (X 0–783, Y 0–564). A, a, b and w are pre-activation values, so negative values are
expected (1st–99th percentile: A −2.0 to 14.3, w −0.9 to 7.4). θ spans (−π/2, π/2]. Column 6 is 0 everywhere.

### Storage

3.43 GB: sources 2.26 GB (70.7 M × 8 × float32, of which column 6 is 12.5 %), latent 1.09 GB, node tables 0.08 GB.

## Decisions

- [D30](../../README.md#9-decision-log) **The forecasting model's inputs come from the frozen E7 encoder alone,**
  without refinement fits: 2.6 h for all of 2016–2018 against ~300 h for refinement. The model is trained against
  the observed radar through the differentiable renderer, not against refined sources.
- [D31](../../README.md#9-decision-log) **One node per tracked cell** (35–49 px continuations included), keyed to
  the tracker by `(timestamp, local_id)`, with diff7 sources in map coordinates, a 120-value pooled latent in
  float16 and the cell descriptors. Edges are built from the tracker tables at load time.

## Caveats

- **Encoder quality, not fit quality.** The sources are the encoder's, which reconstruct cells less well than the E5
  fits. The size of that gap on the forecasting task is not measured; a comparison against refined sources on a
  few days is planned.
- **Constant latent values.** About half the latent is constant. The loader should drop the constant values. If the
  bottleneck turns out to matter, a later version can store it before the ReLU.
- **Large cells are capped.** 16 % of 1,000–4,999 px cells and nearly all cells ≥ 5,000 px have 128 sources.
- **The smoke stage cannot compare worker counts** with a single day (one active worker). The worker count was
  set from the file layout (3 files per month); the full run's rate confirms it.
- **Determinism** was checked across worker counts on one day, on the Jetson (CUDA, bf16). Agreement with another
  device (CPU, MPS) was not checked and is not expected to be bit-exact.
- **The full-run console log was not copied** from the Jetson; `throughput.json` and the month summaries hold its
  figures.
- **Not archived:** the dataset itself (3.4 GB, `results/11_nodes/`), rebuilt with the commands above.
