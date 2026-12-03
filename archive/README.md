# Archive

Index of the completed experiments. Each folder holds the archived outputs of one experiment in `results/` and a
`report.md` with the question, set-up, reproduction command, key results, decisions and caveats.

| Experiment | Question | Decisions | Report |
|---|---|---|---|
| E0 — segmentation and tracking | Which pixels form rain cells, and can the cells be tracked over time? | [D1–D4](../README.md#9-decision-log) | [E0 report](E0_segmentation_tracking/report.md) |
| E1 — fixed-length vectors | Which fixed-size encoding reconstructs a cell best at equal size? | [D5–D8, D12](../README.md#9-decision-log) | [E1 report](E1_fixed_vectors/report.md) |
| E2a — variable sources, CPU preliminary | Do per-source diffusion sources beat Gaussians on the two smallest size bins? | [D9, D13](../README.md#9-decision-log) | [E2a report](E2_variable_sources/01_cpu_prelim/report.md) |
| E2b — variable sources, Jetson baseline | Full programme: equal budget, stability, ablation, another season, restarts | [D10, D11, D16](../README.md#9-decision-log) | [E2b report](E2_variable_sources/02_jetson_baseline/report.md) |
| E3 — diff7 and iterations per wave | Can `τ` be dropped? Which `w` table? How many iterations per wave? | [D17–D19](../README.md#9-decision-log) | [E3 report](E3_diff7_convergence/report.md) |
| E4 — optimizer, diff7 stability, noise floor | Does a decaying learning rate help? How stable is diff7? What error does the data allow? | [D20–D22](../README.md#9-decision-log) | [E4 report](E4_optimizer_stability_floor/report.md) |
| E5 — adaptive K per cell | Does growing K per cell to a target error beat fixed K? Which compression limit and cap? | [D23–D25](../README.md#9-decision-log) | [E5 report](E5_adaptive_k/report.md) |
| E6 — tracker v2 | Can a tracker with merge/split lineage, hysteresis and a one-map gap tolerance run over 2016–2018, and how good are its tracks? | [D26–D29](../README.md#9-decision-log) | [E6 report](E6_tracker_v2/report.md) |
| E7 — amortised source encoder | Can a network output a cell's diff7 sources in one pass, how close is it to E5, and does refinement fit the budget? | [D32–D35](../README.md#9-decision-log) | [E7 report](E7_source_encoder/report.md) |
| E8 — node dataset | Can the frozen E7 encoder describe every tracked cell of 2016–2018, matched exactly to the tracker? | [D30–D31](../README.md#9-decision-log) | [E8 report](E8_node_dataset/report.md) |
| E9a — forecaster data and references | Can the radar targets be stored aligned with the nodes, and how do persistence, advection and the encoder floor score at 5, 15 and 30 min? | [D36–D38](../README.md#9-decision-log) | [E9a report](E9_gat_lstm/01_targets_baselines/report.md) |

Nothing in this folder has been deleted: the outputs were moved here from `results/` with `git mv`, so the rename
history is kept. The code that produced them was not moved. It is pinned by the git tag `v0-jetson-baseline`
(commit `5f76618`); the one later code change, the removal of the collapsed Gaussian arm (commit `b6ff2e5`, D12),
is noted in the E1 report. To re-run an experiment exactly as archived, check out the tag in a separate
worktree (`git worktree add ../gat-v0 v0-jetson-baseline`) and follow the Reproduce section of its report. The
git-ignored inputs (sample pickles, stability pairs, the diffusion profile table, `cells.npz`) are not archived.
They are rebuilt with `scripts/build_samples.py` and stay in [`results/`](../results/README.md).
