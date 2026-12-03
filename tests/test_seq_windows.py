"""Fenêtres d'entraînement du prévisionniste : contenues dans un bloc de 3 jours d'un seul split, sans carte manquante."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from data_split import SplitConfig, block_of, split_of
from seq_windows import WindowConfig, frame_segments, load_frame_times, make_windows

CFG = SplitConfig()
STEP = timedelta(minutes=5)


def _times(start: datetime, n: int, skip=()) -> np.ndarray:
    stamps = [start + i * STEP for i in range(n) if i not in skip]
    return pd.to_datetime(stamps).to_numpy()


@pytest.mark.unit
def test_block_of_matches_split_assignment():
    d = date(2016, 3, 2)
    same = [x for x in (d + timedelta(days=k) for k in range(-3, 4)) if block_of(x, CFG) == block_of(d, CFG)]
    assert len(same) == CFG.block_days
    assert len({split_of(x, CFG, frozenset()) for x in same}) == 1


@pytest.mark.unit
def test_segments_are_cut_at_block_edges_and_missing_frames():
    day0 = date(2016, 1, 1) + timedelta(days=3 * 40)  # début d'un bloc
    start = datetime.combine(day0, datetime.min.time()) + timedelta(days=2, hours=22)  # 2 h avant la fin du bloc
    stamps = _times(start, 48, skip={30})  # traverse la fin du bloc (après 24 cartes), une carte manque à 30
    seg = frame_segments(stamps, CFG, frozenset())
    assert seg.n_frames.tolist() == [24, 6, 17]
    assert seg.block.iloc[0] != seg.block.iloc[1] == seg.block.iloc[2]


@pytest.mark.unit
def test_excluded_days_form_their_own_segments():
    start = datetime(2016, 5, 10, 23, 0)
    stamps = _times(start, 24)
    excluded = frozenset({date(2016, 5, 11)})
    seg = frame_segments(stamps, CFG, excluded)
    assert "excluded" in set(seg.split)
    assert seg[seg.split == "excluded"].n_frames.sum() == 12  # 00:00 à 00:55


@pytest.mark.unit
def test_windows_stay_inside_segments_and_each_target_appears_once():
    start = datetime(2016, 7, 1, 0, 0)
    seg = frame_segments(_times(start, 200), CFG, frozenset())
    wcfg = WindowConfig(length=18, burn_in=6)
    win = make_windows(seg, wcfg)
    targets = []
    for _, s in seg.iterrows():
        mine = win[(win.start >= s.start) & (win.start <= s.end)]
        for _, w in mine.iterrows():
            assert w.start + (wcfg.length - 1) * STEP <= s.end
            targets += [w.start + k * STEP for k in range(wcfg.burn_in, wcfg.length)]
    assert len(targets) == len(set(targets))
    assert (win.split == seg.split.iloc[0]).all() or len(seg) > 1


@pytest.mark.unit
def test_short_segments_give_no_window_and_output_is_deterministic():
    seg = frame_segments(_times(datetime(2016, 8, 1), 10), CFG, frozenset())
    assert make_windows(seg, WindowConfig(length=18, burn_in=6)).empty
    a = make_windows(frame_segments(_times(datetime(2017, 2, 1), 300), CFG, frozenset()), WindowConfig())
    b = make_windows(frame_segments(_times(datetime(2017, 2, 1), 300), CFG, frozenset()), WindowConfig())
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.unit
def test_load_frame_times_reads_done_months_only(tmp_path):
    for month, start, done in (("2016-01", datetime(2016, 1, 31, 23), True), ("2016-02", datetime(2016, 2, 1), True),
                               ("2016-03", datetime(2016, 3, 1), False)):
        (tmp_path / month).mkdir()
        pd.DataFrame({"timestamp": _times(start, 4)}).to_parquet(tmp_path / month / "frames.parquet")
        if done:
            (tmp_path / month / "DONE").write_text("")
    stamps = load_frame_times(tmp_path)
    assert len(stamps) == 8 and (np.diff(stamps.astype(np.int64)) > 0).all()
    with pytest.raises(FileNotFoundError):
        load_frame_times(tmp_path, ["2016-03"])


@pytest.mark.unit
def test_window_config_rejects_burn_in_not_below_length():
    with pytest.raises(ValueError):
        WindowConfig(length=6, burn_in=6)
