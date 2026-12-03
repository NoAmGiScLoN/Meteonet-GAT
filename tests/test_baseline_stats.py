"""Tables d'archive des références du prévisionniste (archive/E9_gat_lstm/01_targets_baselines/baseline_stats.py)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "baseline_stats", ROOT / "archive" / "E9_gat_lstm" / "01_targets_baselines" / "baseline_stats.py")
baseline_stats = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline_stats)


def _frames() -> pd.DataFrame:
    rows = []
    for w, origin in enumerate(["2016-01-10 06:30:00", "2016-07-02 12:00:00", "2017-04-15 18:00:00"]):
        for method, base in (("persistence", 1.0), ("advection", 0.6), ("encoder", 0.3)):
            rows.append({"origin": origin, "horizon": 1, "method": method, "nrmse": base + 0.1 * w,
                         "target_mass": 10.0, "pred_mass": 9.0, "window": w})
    # carte sèche : pas de NRMSE, écartée des comparaisons appariées
    rows.append({"origin": "2016-01-10 06:35:00", "horizon": 1, "method": "advection", "nrmse": np.nan,
                 "target_mass": 0.0, "pred_mass": 2.0, "window": 0})
    rows.append({"origin": "2016-01-10 06:35:00", "horizon": 1, "method": "persistence", "nrmse": np.nan,
                 "target_mass": 0.0, "pred_mass": 3.0, "window": 0})
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_paired_difference_counts_wins_and_brackets_the_mean():
    # Arrange
    frames = _frames()
    # Act
    table = baseline_stats.paired(frames, "advection", "persistence", n_boot=200).set_index("horizon")
    # Assert
    row = table.loc[1]
    assert row["n_frames"] == 3 and row["n_blocks"] == 3 and row["share_better"] == 1.0
    assert row["mean_diff"] == pytest.approx(-0.4)
    assert row["ci_low"] <= row["mean_diff"] <= row["ci_high"]


@pytest.mark.unit
def test_bootstrap_resamples_whole_blocks_and_widens_with_spread():
    # Arrange : deux blocs de 3 jours ; le second contient deux fenêtres, qui doivent tirer ensemble
    origins = ["2016-01-01 06:00:00", "2016-01-04 06:00:00", "2016-01-05 06:00:00"]
    diffs = [-0.9, 0.1, 0.1]
    rows = []
    for w, (origin, d) in enumerate(zip(origins, diffs)):
        rows.append({"origin": origin, "horizon": 1, "method": "advection", "nrmse": 1.0 + d, "window": w})
        rows.append({"origin": origin, "horizon": 1, "method": "persistence", "nrmse": 1.0, "window": w})
    # Act
    row = baseline_stats.paired(pd.DataFrame(rows), "advection", "persistence", n_boot=500).iloc[0]
    # Assert : moyenne des cartes ; tirages possibles -0.9 (bloc 1 seul), 0.1 (bloc 2 seul) ou le mélange
    assert row["n_blocks"] == 2 and row["mean_diff"] == pytest.approx(-0.7 / 3)
    assert row["ci_low"] == pytest.approx(-0.9) and row["ci_high"] == pytest.approx(0.1)


@pytest.mark.unit
def test_paired_refuses_duplicated_frames():
    # Arrange
    frames = _frames()
    frames = pd.concat([frames, frames[frames.method == "advection"].head(1)], ignore_index=True)
    # Act / Assert
    with pytest.raises(pd.errors.MergeError):
        baseline_stats.paired(frames, "advection", "persistence", n_boot=10)


@pytest.mark.unit
def test_by_season_groups_origins_by_meteorological_season():
    # Arrange
    frames = _frames()
    # Act
    table = baseline_stats.by_season(frames).set_index(["method", "horizon", "season"])
    # Assert
    assert table.loc[("advection", 1, "DJF"), "n_frames"] == 1
    assert table.loc[("advection", 1, "JJA"), "nrmse_median"] == pytest.approx(0.7)
    assert table.loc[("persistence", 1, "MAM"), "nrmse_median"] == pytest.approx(1.2)


@pytest.mark.unit
def test_cells_by_class_reports_quartiles_and_share_worse_than_nothing():
    # Arrange
    cells = pd.DataFrame({"method": ["advection"] * 4, "horizon": [6.0] * 4,
                          "size_class": ["35-49", "35-49", "35-49", ">=5000"],
                          "nrmse": [0.5, 1.2, 1.5, 0.8], "area": [40, 41, 42, 6000]})
    # Act
    table = baseline_stats.cells_by_class(cells).set_index(["method", "horizon", "size_class"])
    # Assert
    small = table.loc[("advection", 6, "35-49")]
    assert small["n_cells"] == 3 and small["nrmse_median"] == pytest.approx(1.2)
    assert small["share_above_1"] == pytest.approx(2 / 3)
    assert table.loc[("advection", 6, ">=5000"), "share_above_1"] == 0.0


@pytest.mark.unit
def test_main_writes_every_table_and_copies_summary_and_config(tmp_path):
    # Arrange
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    _frames().to_csv(src / "frames.csv", index=False)
    pd.DataFrame({"method": ["advection"], "horizon": [1.0], "size_class": ["50-199"], "nrmse": [0.4],
                  "area": [80.0]}).to_csv(src / "cells.csv", index=False)
    (src / "summary.csv").write_text("method,horizon\nadvection,1\n")
    (src / "run_config.json").write_text(json.dumps({"eval": {"split": "val"}}))
    # Act
    assert baseline_stats.main([str(src), str(out)]) == 0
    # Assert
    for name in ("summary.csv", "run_config.json", "paired.csv", "by_season.csv", "cells_by_class.csv"):
        assert (out / name).is_file(), name
    assert set(pd.read_csv(out / "paired.csv").comparison) == {"advection-persistence", "encoder-advection"}


@pytest.mark.unit
def test_main_reports_missing_inputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        baseline_stats.main([str(tmp_path / "absent"), str(tmp_path / "out")])
