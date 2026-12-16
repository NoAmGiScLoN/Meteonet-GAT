"""Descripteurs classiques des cellules suivies (E10) : un état par nœud, une ligne par piste.

Ils servent de référence aux plongements du GAT : décrire les régimes (profils), et mesurer ce que le graphe
apporte (régimes et sondes sur ces seuls descripteurs).

Unités : masse = Σ taux (mm/h · px), taux en mm/h, vitesse en px par pas de 5 min, direction en degrés
(0 = est, 90 = nord), heures en UTC. Les taux de variation (dlog_mass, dlog_area) sont par pas de 5 min.

Taux de croissance par la lignée : l'état est comparé à ce qu'il hérite de ses parents, Σ share_of_parent ×
(masse ou aire du parent à sa dernière détection). Une fusion additionne donc les parents et une scission partage
le parent au prorata des masses des enfants : ni l'une ni l'autre n'est comptée comme croissance. Sans parent
(naissance, entrée) ou avec un parent hors de la fenêtre lue, le taux est NaN, jamais une somme partielle.
L'aire héritée suit la même part de masse (approximation).

Continuation sans ligne de lignée (appariement à la seule distance, sans recouvrement) : l'état est comparé au
précédent de la même piste s'il date d'au plus PARENT_HORIZON. Parents vus à des instants différents (un parent
en coast et un parent frais) : taux NaN, le pas écoulé n'étant pas commun.

Censure. Le début d'une piste n'est observé que pour une naissance ou une scission (birth, split_start) hors d'une
coupure : première carte de l'archive ou carte qui suit un trou (gap_break). Sa fin n'est observée que pour une mort
ou une fusion (death, merge_end). Entrée et sortie par le bord ou par une zone manquante, gap_break, et absence
d'événement dans la fenêtre lue (mois voisin absent : event CENSORED) sont censurés. Âge et temps restant valent
alors NaN, et les descripteurs de piste qui dépendent du bord censuré aussi (durée de vie, position du pic, pente
de croissance ou de déclin) ; start_censored et end_censored le disent. Les événements de début (birth, split_start,
entry_*) donnent des âges de sens différent : stratifier par track_start_event.

Direction (et sa moyenne par piste) : NaN à vitesse nulle ; heure et direction ont aussi leurs composantes
cos et sin (grandeurs circulaires).

Sortie : <out>/<aaaa-mm>/
  states.parquet      une ligne par nœud, dans l'ordre de nodes.parquet (timestamp, local_id)
  tracks.parquet      une ligne par piste née dans le mois (calculée sur le mois et le suivant)
  month_summary.json  dont tracker_months (mois lus) ; puis DONE en dernier
Pour joindre les états aux pistes, construire aussi le mois précédent (pistes nées avant le mois). À la reprise, un
mois dont les mois voisins disponibles ont changé est recalculé (censure périmée sinon).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from atomic_io import atomic_parquet, atomic_write_bytes, fsync_dir
from cell_shards import RAW_TO_MM_H
from node_store import DONE as NODES_DONE
from node_store import NODES
from track_run import DONE_FILE, check_run_config, git_sha, months_between, prepare_output
from tracker_state import TrackerConfig

logger = logging.getLogger(__name__)

STEP = pd.Timedelta(minutes=5)
_CFG = TrackerConfig()
PARENT_HORIZON = (_CFG.max_coast + 1) * STEP  # un parent a été vu au plus max_coast + 1 pas plus tôt
EDGE_WINDOW = pd.Timedelta(minutes=15)  # pentes de croissance (début) et de déclin (fin)
OBSERVED_STARTS, CUT_STARTS = ("birth", "split_start"), ("entry_edge", "entry_missing")
OBSERVED_ENDS, CUT_ENDS = ("death", "merge_end"), ("exit_edge", "exit_missing", "gap_break")
START_EVENTS, END_EVENTS = OBSERVED_STARTS + CUT_STARTS, OBSERVED_ENDS + CUT_ENDS
CENSORED = "censored"
DET_COLUMNS = ["timestamp", "local_id", "track_id", "area_px", "cy", "cx", "intensity_sum", "intensity_mean",
               "intensity_max", "v_y", "v_x", "v_src", "border_flag", "missing_neighbor_flag", "truncated"]
LINK_COLUMNS = ["t", "parent_track", "child_track", "link_type", "share_of_parent"]
EVENT_COLUMNS = ["t", "track_id", "event"]
KEY = ["timestamp", "local_id"]


class Window(NamedTuple):
    """Tables du tracker lues autour d'un mois (détections suivies seulement), mois lus et coupures connues."""
    detections: pd.DataFrame
    lineage: pd.DataFrame
    events: pd.DataFrame
    months: list[str]
    cut_times: list[pd.Timestamp]


def _ns(values: pd.Series) -> pd.Series:
    return values.astype("datetime64[ns]")


def _steps(delta: pd.Series) -> pd.Series:
    return delta / STEP


def _circular(values: pd.Series | np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    angle = 2 * np.pi * np.asarray(values, float) / period
    return np.cos(angle), np.sin(angle)


def _tracked(det: pd.DataFrame) -> pd.DataFrame:
    """Détections suivies, triées par piste puis instant, avec masse, taux, vitesse et direction."""
    d = det[det.track_id != 0]
    moving = (d.v_src != "none").to_numpy()
    v_y, v_x = d.v_y.to_numpy(float), d.v_x.to_numpy(float)
    speed = np.where(moving, np.hypot(v_y, v_x), np.nan)
    direction = np.where(speed > 0, np.degrees(np.arctan2(-v_y, v_x)), np.nan)
    dir_cos, dir_sin = _circular(direction, 360.0)
    return (d.assign(timestamp=_ns(d.timestamp),
                     mass=d.intensity_sum.astype(float) * RAW_TO_MM_H,
                     mean_rate=d.intensity_mean.astype(float) * RAW_TO_MM_H,
                     max_rate=d.intensity_max.astype(float) * RAW_TO_MM_H,
                     speed=speed, direction_deg=direction, direction_cos=dir_cos, direction_sin=dir_sin)
            .sort_values(["track_id", "timestamp"]).reset_index(drop=True))


def _inherited(states: pd.DataFrame, lineage: pd.DataFrame) -> pd.DataFrame:
    """Masse et aire héritées des parents et pas écoulés, par (timestamp, track_id) des enfants liés ; NaN si un
    parent manque ou si les parents n'ont pas été vus au même instant."""
    links = lineage.reindex(columns=LINK_COLUMNS)
    links = links[links.child_track != 0].assign(t=lambda x: _ns(x.t)).sort_values("t")
    if links.empty:
        return pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "track_id": pd.Series(dtype="int64"),
                             "mass_prev": pd.Series(dtype=float), "area_prev": pd.Series(dtype=float),
                             "dt_steps": pd.Series(dtype=float), "linked": pd.Series(dtype=bool)})
    parents = (states[["timestamp", "track_id", "mass", "area_px"]]
               .rename(columns={"timestamp": "t_parent", "track_id": "parent_track"}).sort_values("t_parent"))
    m = pd.merge_asof(links.astype({"parent_track": "int64", "child_track": "int64"}), parents, left_on="t",
                      right_on="t_parent", by="parent_track", allow_exact_matches=False, direction="backward",
                      tolerance=PARENT_HORIZON)
    m = m.assign(part_mass=m.share_of_parent * m.mass, part_area=m.share_of_parent * m.area_px,
                 orphan=m.t_parent.isna())
    g = m.groupby(["t", "child_track"]).agg(mass_prev=("part_mass", "sum"), area_prev=("part_area", "sum"),
                                            t_min=("t_parent", "min"), t_max=("t_parent", "max"),
                                            orphan=("orphan", "max"))
    g.loc[g.orphan | (g.t_min != g.t_max), ["mass_prev", "area_prev"]] = np.nan
    g = g.reset_index().rename(columns={"t": "timestamp", "child_track": "track_id"})
    return g.assign(dt_steps=_steps(g.timestamp - g.t_max), linked=True)[
        ["timestamp", "track_id", "mass_prev", "area_prev", "dt_steps", "linked"]]


def _with_previous(s: pd.DataFrame) -> pd.DataFrame:
    """Repli sur l'état précédent de la piste pour une continuation sans lien de lignée (s trié par piste, instant)."""
    same = s.track_id.eq(s.track_id.shift())
    prev_t = s.timestamp.shift().where(same)
    use = ~s.linked.fillna(False).astype(bool) & prev_t.notna() & (s.timestamp - prev_t <= PARENT_HORIZON)
    return s.assign(mass_prev=s.mass_prev.where(~use, s.mass.shift()),
                    area_prev=s.area_prev.where(~use, s.area_px.shift().astype(float)),
                    dt_steps=s.dt_steps.where(~use, _steps(s.timestamp - prev_t)))


def _track_event(events: pd.DataFrame, kinds: Sequence[str], last: bool) -> pd.Series:
    """Premier (ou dernier) événement de la liste par piste."""
    e = events.reindex(columns=EVENT_COLUMNS)
    e = e[e.event.isin(kinds)].assign(t=lambda x: _ns(x.t)).sort_values("t", kind="stable")
    return e.drop_duplicates("track_id", keep="last" if last else "first").set_index("track_id").event


def _log_rate(now: pd.Series, before: pd.Series, steps: pd.Series) -> np.ndarray:
    ok = ((before > 0) & (now > 0) & (steps > 0)).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = (np.log(now.to_numpy(float)) - np.log(before.to_numpy(float))) / steps.to_numpy(float)
    return np.where(ok, rate, np.nan)


def state_features(det: pd.DataFrame, lineage: pd.DataFrame, events: pd.DataFrame,
                   cut_times: Sequence[pd.Timestamp] = ()) -> pd.DataFrame:
    """Descripteurs de chaque détection suivie, triés par (track_id, timestamp).

    cut_times : instants où l'observation reprend (première carte de l'archive) ; les instants des gap_break s'y
    ajoutent. Une piste qui y commence a un début censuré."""
    s = _tracked(det)
    s = _with_previous(s.merge(_inherited(s, lineage), on=["timestamp", "track_id"], how="left",
                               validate="one_to_one"))
    by_track = s.groupby("track_id").timestamp
    t_first, t_last = by_track.transform("min"), by_track.transform("max")
    ev_t = events.reindex(columns=EVENT_COLUMNS)
    cuts = set(_ns(pd.Series(list(cut_times), dtype="datetime64[ns]"))) | set(
        _ns(ev_t.t[ev_t.event == "gap_break"]))
    start = s.track_id.map(_track_event(events, START_EVENTS, last=False)).astype(object)
    end = s.track_id.map(_track_event(events, END_EVENTS, last=True)).astype(object)
    start_seen = start.isin(OBSERVED_STARTS) & ~t_first.isin(cuts)
    end_seen = end.isin(OBSERVED_ENDS)
    hour = s.timestamp.dt.hour + s.timestamp.dt.minute / 60
    hour_cos, hour_sin = _circular(hour, 24.0)
    return s.assign(
        dlog_mass=_log_rate(s.mass, s.mass_prev, s.dt_steps),
        dlog_area=_log_rate(s.area_px.astype(float), s.area_prev, s.dt_steps),
        age_steps=_steps(s.timestamp - t_first).where(start_seen),
        steps_to_death=_steps(t_last - s.timestamp).where(end_seen),
        track_start_event=start.fillna(CENSORED).astype(str), track_end_event=end.fillna(CENSORED).astype(str),
        start_censored=~start_seen, end_censored=~end_seen,
        hour_utc=hour, hour_cos=hour_cos, hour_sin=hour_sin, month_of_year=s.timestamp.dt.month,
    ).drop(columns=["mass_prev", "area_prev", "dt_steps", "linked", "intensity_sum", "intensity_mean",
                    "intensity_max"])


def _edge_slope(states: pd.DataFrame, anchor: pd.Series, from_start: bool) -> pd.Series:
    """Pente MCO de log(masse) en fonction du pas, sur les EDGE_WINDOW premières ou dernières minutes de chaque
    piste ; NaN si moins de deux états."""
    gap = states.timestamp - anchor if from_start else anchor - states.timestamp
    w = states[(gap <= EDGE_WINDOW) & (states.mass > 0)]
    x = _steps(w.timestamp - w.timestamp.min())  # origine commune : la pente n'en dépend pas
    y = np.log(w.mass)
    sums = pd.DataFrame({"track_id": w.track_id, "x": x, "y": y, "xy": x * y, "xx": x * x}).groupby("track_id")
    n, t = sums.size(), sums.sum()
    den = n * t.xx - t.x ** 2
    return ((n * t.xy - t.x * t.y) / den).where((n >= 2) & (den > 0))


def _link_counts(lineage: pd.DataFrame) -> pd.DataFrame:
    """Fusions reçues (parents en plus du principal) et scissions émises (enfants en plus du principal, fragments
    non suivis compris), comptées sur le nombre de liens et non sur link_type (« merge » l'emporte sur « split »)."""
    links = lineage.reindex(columns=LINK_COLUMNS)
    extra_parents = links[links.child_track != 0].groupby(["t", "child_track"]).size() - 1
    extra_children = links.groupby(["t", "parent_track"]).size() - 1
    return pd.DataFrame({"n_merges_in": extra_parents.groupby(level="child_track").sum(),
                         "n_splits_out": extra_children.groupby(level="parent_track").sum()})


def track_features(states: pd.DataFrame, lineage: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par piste, d'après les états de state_features (toute la vie de la piste doit y être)."""
    states = states.reset_index(drop=True)
    g = states.groupby("track_id")
    t = g.agg(t_start=("timestamp", "min"), t_end=("timestamp", "max"), n_states=("timestamp", "size"),
              peak_mass=("mass", "max"), peak_area=("area_px", "max"), peak_max_rate=("max_rate", "max"),
              mean_speed=("speed", "mean"), any_border=("border_flag", "max"), any_truncated=("truncated", "max"),
              start_event=("track_start_event", "first"), end_event=("track_end_event", "first"),
              start_censored=("start_censored", "first"), end_censored=("end_censored", "first"))
    life = _steps(t.t_end - t.t_start)
    whole = ~(t.start_censored | t.end_censored)
    first = states.loc[g.timestamp.idxmin()].set_index("track_id")
    last = states.loc[g.timestamp.idxmax()].set_index("track_id")
    peak = states.loc[g.mass.idxmax()].set_index("track_id")  # premier maximum
    moving = states[states.speed > 0].groupby("track_id")[["v_y", "v_x"]].mean()
    direction = np.degrees(np.arctan2(-moving.v_y, moving.v_x)).where(np.hypot(moving.v_y, moving.v_x) > 0)
    dir_cos, dir_sin = _circular(direction.reindex(t.index), 360.0)
    start_hour = t.t_start.dt.hour + t.t_start.dt.minute / 60
    hour_cos, hour_sin = _circular(start_hour, 24.0)
    t = t.assign(
        lifetime_steps=(life + 1).where(whole),
        t_peak_frac=(_steps(peak.timestamp - t.t_start) / life).where((life > 0) & whole),
        mean_direction_deg=direction.reindex(t.index), mean_direction_cos=dir_cos, mean_direction_sin=dir_sin,
        growth_slope=_edge_slope(states, states.track_id.map(t.t_start), from_start=True).reindex(t.index)
        .where(~t.start_censored),
        decay_slope=_edge_slope(states, states.track_id.map(t.t_end), from_start=False).reindex(t.index)
        .where(~t.end_censored),
        start_hour_utc=start_hour, start_hour_cos=hour_cos, start_hour_sin=hour_sin,
        start_month=t.t_start.dt.month,
        start_cy=first.cy, start_cx=first.cx, end_cy=last.cy, end_cx=last.cx)
    counts = _link_counts(lineage).reindex(t.index).fillna(0).astype("int64")
    return t.join(counts).reset_index()


# --- Mois aligné sur le jeu de nœuds ----------------------------------------------------------------------------

def _neighbours(month: str) -> list[str]:
    p = pd.Period(month, "M")
    return [str(p - 1), month, str(p + 1)]


def available_months(tracker: Path, month: str) -> list[str]:
    """Mois voisins terminés (DONE) qui seront lus pour `month`."""
    return [m for m in _neighbours(month) if (tracker / m / DONE_FILE).exists()]


def read_window(tracker: Path, month: str) -> Window:
    """Mois précédent, courant et suivant (ceux qui sont terminés) : toute piste vivante dans le mois y est
    entière (durée de vie bien inférieure à un mois). Sans mois précédent, la première carte du mois ouvre
    l'observation (coupure)."""
    months = available_months(tracker, month)
    if month not in months:
        raise FileNotFoundError(f"{tracker / month} : mois du tracker absent ou inachevé")
    dirs = [tracker / m for m in months]

    def read(kind: str, columns: list[str], **kw) -> pd.DataFrame:
        return pd.concat([pd.read_parquet(d / f"{kind}.parquet", columns=columns, **kw) for d in dirs],
                         ignore_index=True)

    cut_times = []
    if months[0] == month:
        first = pd.read_parquet(tracker / month / "detections.parquet", columns=["timestamp"]).timestamp
        cut_times = [pd.Timestamp(first.min())] if len(first) else []
    return Window(read("detections", DET_COLUMNS, filters=[("track_id", "!=", 0)]), read("lineage", LINK_COLUMNS),
                  read("events", EVENT_COLUMNS), months, cut_times)


def align(nodes: pd.DataFrame, states: pd.DataFrame, month: str) -> pd.DataFrame:
    """États dans l'ordre des nœuds ; refuse un nœud absent du tracker ou une piste différente."""
    merged = nodes[KEY + ["track_id"]].astype({"timestamp": "datetime64[ns]"}).merge(
        states, on=KEY, how="left", suffixes=("_node", ""), validate="one_to_one", indicator=True)
    absent = int((merged._merge != "both").sum())
    if absent:
        raise ValueError(f"{month} : {absent} nœuds absents des détections suivies du tracker")
    if not (merged.track_id_node == merged.track_id).all():
        raise ValueError(f"{month} : track_id des nœuds différent de celui du tracker")
    in_month = int((states.timestamp.dt.to_period("M") == pd.Period(month, "M")).sum())
    if in_month != len(nodes):
        logger.warning("%s : %d détections suivies absentes du jeu de nœuds", month, in_month - len(nodes))
    return merged.drop(columns=["_merge", "track_id_node"])


def month_features(tracker: Path, nodes_dir: Path, month: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(états alignés sur nodes.parquet, pistes nées dans le mois, mois du tracker lus)."""
    w = read_window(tracker, month)
    states = state_features(w.detections, w.lineage, w.events, w.cut_times)
    tracks = track_features(states, w.lineage)
    born = tracks[tracks.t_start.dt.to_period("M") == pd.Period(month, "M")].reset_index(drop=True)
    nodes = pd.read_parquet(nodes_dir / month / NODES, columns=KEY + ["track_id"])
    return align(nodes, states, month), born, w.months


def is_current(out: Path, tracker: Path, month: str) -> bool:
    """Mois terminé et calculé avec les mêmes mois voisins que ceux disponibles aujourd'hui."""
    if not (out / DONE_FILE).exists():
        return False
    summary = json.loads((out / "month_summary.json").read_text())
    return summary.get("tracker_months") == available_months(tracker, month)


def write_month(out: Path, states: pd.DataFrame, tracks: pd.DataFrame, months: list[str], seconds: float) -> None:
    """Fichiers du mois, DONE en dernier (un DONE précédent est retiré d'abord)."""
    out.mkdir(parents=True, exist_ok=True)
    (out / DONE_FILE).unlink(missing_ok=True)
    atomic_parquet(states, out / "states.parquet")
    atomic_parquet(tracks, out / "tracks.parquet")
    summary = {"n_states": len(states), "n_tracks": len(tracks), "tracker_months": months,
               "seconds": round(seconds, 1), "start_censored": int(tracks.start_censored.sum()),
               "end_censored": int(tracks.end_censored.sum())}
    atomic_write_bytes(out / "month_summary.json", json.dumps(summary, indent=2).encode())
    atomic_write_bytes(out / DONE_FILE, b"")
    fsync_dir(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tracker", type=Path, required=True, help="sortie de track_run")
    p.add_argument("--nodes", type=Path, required=True, help="jeu de nœuds (node_build)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", required=True, help="premier mois AAAA-MM")
    p.add_argument("--end", required=True, help="dernier mois AAAA-MM")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="saute les mois terminés (DONE)")
    mode.add_argument("--overwrite", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée CLI ; retourne 0 en cas de succès."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = build_parser()
    a = parser.parse_args(argv)
    try:
        months = [f"{y}-{m:02d}" for y, m in months_between(datetime.strptime(a.start, "%Y-%m"),
                                                             datetime.strptime(a.end, "%Y-%m"))]
    except ValueError as exc:
        parser.error(str(exc))
    prepare_output(a.out, a.resume, a.overwrite)
    check_run_config(a.out, {"tracker": str(a.tracker.resolve()), "nodes": str(a.nodes.resolve()),
                             "provenance": {"git_sha": git_sha()}}, a.resume)
    for month in months:
        if is_current(a.out / month, a.tracker, month):
            logger.info("%s déjà terminé", month)
            continue
        if (a.out / month / DONE_FILE).exists():
            logger.info("%s : mois voisins du tracker changés, recalcul", month)
        if not (a.nodes / month / NODES_DONE).exists():
            logger.warning("%s : jeu de nœuds absent ou inachevé, mois ignoré", month)
            continue
        t0 = time.perf_counter()
        states, tracks, used = month_features(a.tracker, a.nodes, month)
        seconds = time.perf_counter() - t0
        write_month(a.out / month, states, tracks, used, seconds)
        logger.info("%s : %d états, %d pistes en %.0f s", month, len(states), len(tracks), seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
