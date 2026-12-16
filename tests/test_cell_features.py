"""Tests des descripteurs classiques des états de cellule et des pistes (cell_features)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

import cell_features as cf

T0 = pd.Timestamp("2016-06-10 12:00")
STEP = pd.Timedelta(minutes=5)


def det(rows):
    """Détections minimales : rows = (pas, local_id, track_id, intensity_sum, area[, v_y, v_x])."""
    out = []
    for r in rows:
        step, lid, tid, mass_raw, area = r[:5]
        v_y, v_x = r[5:7] if len(r) > 5 else (0.0, 1.0)
        out.append({"timestamp": T0 + step * STEP, "local_id": lid, "track_id": tid, "area_px": area,
                    "cy": 100.0, "cx": 200.0 + step, "intensity_sum": float(mass_raw),
                    "intensity_mean": mass_raw / area, "intensity_max": np.int16(mass_raw // area + 5),
                    "v_y": v_y, "v_x": v_x, "v_src": "track", "border_flag": False,
                    "missing_neighbor_flag": False, "truncated": False})
    return pd.DataFrame(out)


def lin(rows):
    """Lignée : rows = (pas, parent, enfant, type, share_of_parent)."""
    return pd.DataFrame([{"t": T0 + s * STEP, "parent_track": p, "child_track": c, "link_type": k,
                          "share_of_parent": sh} for s, p, c, k, sh in rows])


def ev(rows):
    return pd.DataFrame([{"t": T0 + s * STEP, "track_id": tid, "event": e} for s, tid, e in rows])


def by_state(states, step, track):
    row = states[(states.timestamp == T0 + step * STEP) & (states.track_id == track)]
    assert len(row) == 1
    return row.iloc[0]


def test_mass_and_rates_are_in_mm_per_hour():
    s = cf.state_features(det([(0, 1, 7, 100, 4)]), lin([]), ev([(0, 7, "birth"), (0, 7, "death")]))
    row = s.iloc[0]
    assert row.mass == pytest.approx(12.0)
    assert row.mean_rate == pytest.approx(3.0)
    assert math.isnan(row.dlog_mass)


def test_untracked_detections_are_dropped():
    s = cf.state_features(det([(0, 1, 0, 100, 4), (0, 2, 7, 100, 4)]), lin([]),
                          ev([(0, 7, "birth"), (0, 7, "death")]))
    assert list(s.track_id) == [7]


def test_continuation_growth_age_and_time_to_death():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 200, 8), (2, 1, 7, 200, 8)])
    links = lin([(1, 7, 7, "continuation", 1.0), (2, 7, 7, "continuation", 1.0)])
    s = cf.state_features(d, links, ev([(0, 7, "birth"), (2, 7, "death")]))
    assert by_state(s, 1, 7).dlog_mass == pytest.approx(math.log(2))
    assert by_state(s, 1, 7).dlog_area == pytest.approx(math.log(2))
    assert by_state(s, 2, 7).dlog_mass == pytest.approx(0.0)
    assert list(s.age_steps) == [0, 1, 2]
    assert list(s.steps_to_death) == [2, 1, 0]
    assert set(s.track_end_event) == {"death"}


def test_merge_compares_with_the_sum_of_parent_masses():
    d = det([(0, 1, 1, 100, 4), (0, 2, 2, 50, 2), (1, 1, 1, 300, 6)])
    links = lin([(1, 1, 1, "merge", 1.0), (1, 2, 1, "merge", 1.0)])
    events = ev([(0, 1, "birth"), (0, 2, "birth"), (1, 2, "merge_end"), (1, 1, "death")])
    s = cf.state_features(d, links, events)
    assert by_state(s, 1, 1).dlog_mass == pytest.approx(math.log(300 / 150))


def test_split_shares_the_parent_mass_between_children():
    d = det([(0, 1, 1, 100, 10), (1, 1, 1, 60, 6), (1, 2, 3, 40, 4)])
    links = lin([(1, 1, 1, "split", 0.6), (1, 1, 3, "split", 0.4), (1, 1, 0, "split", 0.0)])
    events = ev([(0, 1, "birth"), (1, 3, "split_start"), (1, 1, "death"), (1, 3, "death")])
    s = cf.state_features(d, links, events)
    assert by_state(s, 1, 1).dlog_mass == pytest.approx(0.0)
    assert by_state(s, 1, 3).dlog_mass == pytest.approx(0.0)
    assert by_state(s, 1, 3).age_steps == 0


def test_coasted_link_divides_by_the_elapsed_steps():
    d = det([(0, 1, 7, 100, 4), (2, 1, 7, 400, 4)])
    s = cf.state_features(d, lin([(2, 7, 7, "continuation", 1.0)]), ev([(0, 7, "birth"), (2, 7, "death")]))
    assert by_state(s, 2, 7).dlog_mass == pytest.approx(math.log(4) / 2)


def test_missing_parent_state_gives_nan_not_a_partial_sum():
    d = det([(1, 1, 1, 300, 6), (0, 1, 1, 100, 4)])
    links = lin([(1, 1, 1, "merge", 1.0), (1, 9, 1, "merge", 1.0)])  # piste 9 hors fenêtre
    s = cf.state_features(d, links, ev([(0, 1, "birth"), (1, 1, "death")]))
    assert math.isnan(by_state(s, 1, 1).dlog_mass)


def test_track_without_end_event_is_censored():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 100, 4)])
    s = cf.state_features(d, lin([(1, 7, 7, "continuation", 1.0)]), ev([(0, 7, "birth")]))
    assert set(s.track_end_event) == {cf.CENSORED}
    assert s.steps_to_death.isna().all()


def test_track_without_start_event_has_unknown_age():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 100, 4)])
    s = cf.state_features(d, lin([(1, 7, 7, "continuation", 1.0)]), ev([(1, 7, "death")]))
    assert s.age_steps.isna().all()


def test_speed_and_direction_follow_the_map_axes():
    d = det([(0, 1, 7, 100, 4, -3.0, 4.0)])  # 3 px vers le nord, 4 vers l'est par pas
    row = cf.state_features(d, lin([]), ev([(0, 7, "birth"), (0, 7, "death")])).iloc[0]
    assert row.speed == pytest.approx(5.0)
    assert row.direction_deg == pytest.approx(math.degrees(math.atan2(3, 4)))


def test_speed_is_nan_without_a_velocity_source():
    d = det([(0, 1, 7, 100, 4)]).assign(v_src="none")
    row = cf.state_features(d, lin([]), ev([(0, 7, "birth"), (0, 7, "death")])).iloc[0]
    assert math.isnan(row.speed) and math.isnan(row.direction_deg)


def growing_track():
    """Piste 7 : masse ×2 par pas jusqu'au pic (pas 4 et 5), puis ÷2 ; une fusion entrante, deux scissions."""
    masses = [100, 200, 400, 800, 1600, 1600, 800, 400, 200]
    rows = [(i, 1, 7, m, 10 + i) for i, m in enumerate(masses)]
    rows += [(2, 2, 8, 50, 5), (5, 3, 9, 30, 3)]
    links = [(i, 7, 7, "continuation", 1.0) for i in range(1, len(masses))]
    links += [(3, 8, 7, "merge", 1.0), (5, 7, 9, "split", 0.1), (6, 7, 0, "split", 0.05)]
    events = [(0, 7, "birth"), (len(masses) - 1, 7, "death"), (2, 8, "birth"), (3, 8, "merge_end"),
              (5, 9, "split_start"), (5, 9, "death")]
    return det(rows), lin(links), ev(events), masses


def test_track_features_on_a_known_life_cycle():
    d, links, events, masses = growing_track()
    t = cf.track_features(cf.state_features(d, links, events), links).set_index("track_id").loc[7]
    assert t.n_states == len(masses)
    assert t.lifetime_steps == len(masses)
    assert t.peak_mass == pytest.approx(1600 * cf.RAW_TO_MM_H)
    assert t.t_peak_frac == pytest.approx(4 / 8)  # premier pic
    assert t.growth_slope == pytest.approx(math.log(2))
    assert t.decay_slope == pytest.approx(-math.log(2))
    assert (t.n_merges_in, t.n_splits_out) == (1, 2)
    assert (t.start_event, t.end_event) == ("birth", "death")
    assert t.peak_area == 10 + 8


def test_slopes_need_two_states_in_the_window():
    d = det([(0, 1, 7, 100, 4)])
    t = cf.track_features(cf.state_features(d, lin([]), ev([(0, 7, "birth"), (0, 7, "death")])), lin([])).iloc[0]
    assert t.lifetime_steps == 1
    assert math.isnan(t.growth_slope) and math.isnan(t.decay_slope) and math.isnan(t.t_peak_frac)


def test_decay_slope_is_exact_on_an_exponential_decay():
    masses = [800, 400, 200, 100, 50]
    d = det([(i, 1, 7, m, 4) for i, m in enumerate(masses)])
    links = lin([(i, 7, 7, "continuation", 1.0) for i in range(1, 5)])
    t = cf.track_features(cf.state_features(d, links, ev([(0, 7, "birth"), (4, 7, "death")])), links).iloc[0]
    assert t.decay_slope == pytest.approx(-math.log(2))
    assert t.growth_slope == pytest.approx(-math.log(2))


# --- Mois aligné sur le jeu de nœuds (CLI) ---------------------------------------------------------------------

MONTH = "2016-06"


def write_tracker(root, month, d, links, events):
    out = root / month
    out.mkdir(parents=True)
    d.to_parquet(out / "detections.parquet")
    links.assign(overlap_frac_parent=0.5, overlap_frac_child=0.5, share_of_child=1.0, is_main=True).to_parquet(
        out / "lineage.parquet")
    events.assign(truncated=False, area=1, notes="").to_parquet(out / "events.parquet")
    (out / "DONE").write_text("")


def write_nodes(root, month, d):
    out = root / month
    out.mkdir(parents=True)
    tracked = d[d.track_id != 0].sort_values(["timestamp", "local_id"])
    tracked[["timestamp", "local_id", "track_id", "area_px"]].to_parquet(out / "nodes.parquet")
    (out / "DONE").write_text("")


@pytest.fixture
def stores(tmp_path):
    d, links, events, _ = growing_track()
    d = pd.concat([d, det([(0, 5, 0, 30, 3)])], ignore_index=True)  # détection non suivie
    tracker, nodes = tmp_path / "tracker", tmp_path / "nodes"
    write_tracker(tracker, MONTH, d, links, events)
    write_nodes(nodes, MONTH, d)
    return tracker, nodes, tmp_path / "out"


def run(tracker, nodes, out, *extra):
    return cf.main(["--tracker", str(tracker), "--nodes", str(nodes), "--out", str(out), "--start", MONTH,
                    "--end", MONTH, *extra])


def test_cli_writes_states_aligned_with_nodes(stores):
    tracker, nodes, out = stores
    assert run(tracker, nodes, out) == 0
    states = pd.read_parquet(out / MONTH / "states.parquet")
    expected = pd.read_parquet(nodes / MONTH / "nodes.parquet").astype({"timestamp": "datetime64[ns]"})
    pd.testing.assert_frame_equal(states[["timestamp", "local_id", "track_id"]].reset_index(drop=True),
                                  expected[["timestamp", "local_id", "track_id"]].reset_index(drop=True))
    tracks = pd.read_parquet(out / MONTH / "tracks.parquet")
    assert sorted(tracks.track_id) == [7, 8, 9]
    assert (out / MONTH / "DONE").exists()
    assert json.loads((out / MONTH / "month_summary.json").read_text())["n_states"] == len(expected)


def test_cli_refuses_states_missing_from_the_tracker(stores, tmp_path):
    tracker, nodes, out = stores
    extra = pd.read_parquet(nodes / MONTH / "nodes.parquet")
    extra = pd.concat([extra, extra.tail(1).assign(local_id=99)], ignore_index=True)
    extra.to_parquet(nodes / MONTH / "nodes.parquet")
    with pytest.raises(ValueError, match="absent"):
        run(tracker, nodes, out)
    assert not (out / MONTH / "DONE").exists()


def test_cli_resume_skips_done_months(stores):
    tracker, nodes, out = stores
    run(tracker, nodes, out)
    stamp = (out / MONTH / "states.parquet").stat().st_mtime_ns
    assert run(tracker, nodes, out, "--resume") == 0
    assert (out / MONTH / "states.parquet").stat().st_mtime_ns == stamp


def test_tracks_are_assigned_to_their_birth_month(tmp_path):
    june = pd.concat([det([(0, 1, 0, 100, 4)]).assign(timestamp=pd.Timestamp("2016-06-30 23:50")),
                      det([(0, 2, 7, 100, 4)]).assign(timestamp=pd.Timestamp("2016-06-30 23:55"))])
    july = det([(0, 1, 7, 100, 4)]).assign(timestamp=pd.Timestamp("2016-07-01 00:00"))
    tracker, nodes, out = tmp_path / "tracker", tmp_path / "nodes", tmp_path / "out"
    write_tracker(tracker, "2016-06", june, lin([]).reindex(columns=["t", "parent_track", "child_track",
                                                                     "link_type", "share_of_parent"]),
                  pd.DataFrame({"t": [pd.Timestamp("2016-06-30 23:55")], "track_id": [7], "event": ["birth"]}))
    write_tracker(tracker, "2016-07", july, pd.DataFrame({"t": [pd.Timestamp("2016-07-01")], "parent_track": [7],
                                                          "child_track": [7], "link_type": ["continuation"],
                                                          "share_of_parent": [1.0]}),
                  pd.DataFrame({"t": [pd.Timestamp("2016-07-01")], "track_id": [7], "event": ["death"]}))
    write_nodes(nodes, "2016-06", june)
    write_nodes(nodes, "2016-07", july)
    assert cf.main(["--tracker", str(tracker), "--nodes", str(nodes), "--out", str(out), "--start", "2016-06",
                    "--end", "2016-07"]) == 0
    june_tracks = pd.read_parquet(out / "2016-06" / "tracks.parquet")
    july_tracks = pd.read_parquet(out / "2016-07" / "tracks.parquet")
    assert list(june_tracks.track_id) == [7] and july_tracks.empty
    assert june_tracks.iloc[0].lifetime_steps == 2 and june_tracks.iloc[0].end_event == "death"
    july_states = pd.read_parquet(out / "2016-07" / "states.parquet")
    assert july_states.iloc[0].age_steps == 1 and july_states.iloc[0].dlog_mass == pytest.approx(0.0)


# --- Censure, lignée manquante, comptages (revue) ---------------------------------------------------------------

def test_gap_break_end_is_censored_and_the_next_birth_too():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 100, 4), (5, 1, 8, 100, 4), (6, 1, 8, 100, 4)])
    links = lin([(1, 7, 7, "continuation", 1.0), (6, 8, 8, "continuation", 1.0)])
    events = ev([(0, 7, "birth"), (5, 7, "gap_break"), (5, 8, "birth"), (6, 8, "death")])
    s = cf.state_features(d, links, events)
    assert s[s.track_id == 7].steps_to_death.isna().all()
    assert s[s.track_id == 8].age_steps.isna().all()
    assert (s[s.track_id == 8].steps_to_death == [1, 0]).all()
    t = cf.track_features(s, links).set_index("track_id")
    assert t.loc[7].end_censored and t.loc[8].start_censored
    assert not t.loc[7].start_censored and not t.loc[8].end_censored


def test_edge_entries_and_exits_are_censored():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 200, 4), (2, 1, 7, 400, 4)])
    links = lin([(1, 7, 7, "continuation", 1.0), (2, 7, 7, "continuation", 1.0)])
    s = cf.state_features(d, links, ev([(0, 7, "entry_edge"), (2, 7, "exit_edge")]))
    assert s.age_steps.isna().all() and s.steps_to_death.isna().all()
    t = cf.track_features(s, links).iloc[0]
    assert t.start_censored and t.end_censored
    for name in ("lifetime_steps", "t_peak_frac", "growth_slope", "decay_slope"):
        assert math.isnan(t[name]), name
    assert t.peak_mass == pytest.approx(400 * cf.RAW_TO_MM_H)


def test_cut_times_censor_tracks_starting_there():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 100, 4)])
    links = lin([(1, 7, 7, "continuation", 1.0)])
    s = cf.state_features(d, links, ev([(0, 7, "birth"), (1, 7, "death")]), cut_times=[T0])
    assert s.age_steps.isna().all()


def test_continuation_without_lineage_row_uses_the_previous_state():
    d = det([(0, 1, 7, 100, 4), (1, 1, 7, 200, 8)])  # appariement à distance seule : pas de lien
    s = cf.state_features(d, lin([]), ev([(0, 7, "birth"), (1, 7, "death")]))
    assert by_state(s, 1, 7).dlog_mass == pytest.approx(math.log(2))


def test_previous_state_fallback_respects_the_horizon():
    d = det([(0, 1, 7, 100, 4), (5, 1, 7, 200, 8)])
    s = cf.state_features(d, lin([]), ev([(0, 7, "birth"), (5, 7, "death")]))
    assert math.isnan(by_state(s, 5, 7).dlog_mass)


def test_parents_seen_at_different_times_give_nan():
    d = det([(0, 1, 2, 50, 2), (1, 1, 1, 100, 4), (2, 1, 1, 300, 6)])
    links = lin([(1, 1, 1, "continuation", 1.0), (2, 1, 1, "merge", 1.0), (2, 2, 1, "merge", 1.0)])
    events = ev([(1, 1, "birth"), (0, 2, "birth"), (2, 2, "merge_end"), (2, 1, "death")])
    s = cf.state_features(d, links, events)
    assert math.isnan(by_state(s, 2, 1).dlog_mass)


def test_split_hidden_behind_a_merge_label_is_counted():
    # P=1 se scinde en C1 (piste 1, aussi nourrie par Q=2 : lien « merge ») et C2 (piste 3)
    d = det([(0, 1, 1, 100, 4), (0, 2, 2, 50, 2), (1, 1, 1, 120, 4), (1, 2, 3, 30, 2)])
    links = lin([(1, 1, 1, "merge", 0.8), (1, 2, 1, "merge", 1.0), (1, 1, 3, "split", 0.2)])
    events = ev([(0, 1, "birth"), (0, 2, "birth"), (1, 2, "merge_end"), (1, 3, "split_start"),
                 (1, 1, "death"), (1, 3, "death")])
    t = cf.track_features(cf.state_features(d, links, events), links).set_index("track_id")
    assert (t.loc[1].n_splits_out, t.loc[1].n_merges_in) == (1, 1)


def test_direction_is_nan_at_zero_speed_and_has_circular_components():
    d = det([(0, 1, 7, 100, 4, 0.0, 0.0), (0, 2, 8, 100, 4, 0.0, -1.0)])
    s = cf.state_features(d, lin([]), ev([(0, 7, "birth"), (0, 7, "death"), (0, 8, "birth"), (0, 8, "death")]))
    still, west = by_state(s, 0, 7), by_state(s, 0, 8)
    assert math.isnan(still.direction_deg) and math.isnan(still.direction_cos)
    assert (west.direction_cos, west.direction_sin) == pytest.approx((-1.0, 0.0), abs=1e-12)
    assert (west.hour_cos, west.hour_sin) == pytest.approx((math.cos(math.pi), math.sin(math.pi)))


def test_first_archive_month_censors_tracks_present_at_its_first_frame(stores):
    tracker, nodes, out = stores  # pas de mois précédent : la 1re carte ouvre l'archive
    run(tracker, nodes, out)
    tracks = pd.read_parquet(out / MONTH / "tracks.parquet").set_index("track_id")
    assert tracks.loc[7].start_censored and not tracks.loc[9].start_censored


def test_resume_rebuilds_a_month_whose_neighbours_changed(stores):
    tracker, nodes, out = stores
    run(tracker, nodes, out)
    summary = json.loads((out / MONTH / "month_summary.json").read_text())
    assert summary["tracker_months"] == [MONTH]
    later = det([(0, 1, 7, 100, 4)]).assign(timestamp=pd.Timestamp("2016-07-01 00:00"), track_id=99)
    write_tracker(tracker, "2016-07", later, lin([]).reindex(columns=["t", "parent_track", "child_track",
                                                                       "link_type", "share_of_parent"]),
                  pd.DataFrame({"t": [pd.Timestamp("2016-07-01")], "track_id": [99], "event": ["birth"]}))
    run(tracker, nodes, out, "--resume")
    summary = json.loads((out / MONTH / "month_summary.json").read_text())
    assert summary["tracker_months"] == [MONTH, "2016-07"]
