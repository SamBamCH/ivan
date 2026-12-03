# src/ivan/sports/nba/backtest/rerun.py
"""
The as-of rerun: what the current code says about a past slate, from its tip record, next to what happened.

A past slate's backtest screen has three columns per layer: what we published at the time (the tip record's
projection), what the code on this checkout says as of that tip, and the actuals. This module makes the middle one:

record_by_game(dg)                  the slate's tip records laid together, every game from its own (what rerun(by_game=True) reads)
inputs_from_tip(session, dg, tip)   the World's inputs from the tip record (tips.read_tip): the pool with its minutes, grid
                                    rows and scratch probabilities as the desk had them; the per-minute rates rebuilt the way the
                                    live projection built them (history before the day, shrunk, the books' means over the
                                    projected minutes where priced: the record's odds.parquet); the lines from the record's
                                    game_lines rows; each team's trailing pace from the events store before the day
rerun(session, dg, n, seed, tip)    World.draw with the history cut at the day (shooting profiles, foul rates), the actuals
                                    (nba_stats, the day's events), the layered scorecard, and the record written under
                                    data/nba/slates/<dg>/rerun/<stamp>-<commit>/ (meta.json, players.json, arrays.npz)
scorecard(...)                      one row per layer with the truth plugged in above it: possessions (vs the real count), points
                                    and margin (vs the real finals), minutes, attempts, makes and outcomes, fantasy points (per
                                    player: MAE, bias, the share of actuals inside the drawn 10-90 band, the mean PIT), with the
                                    published projection's error beside it where it has one
load_latest(dg) / load(dg, name)    the records on file for the screen; player_view(rec, stat) the per-player rows with each
                                    player's drawn histogram of a stat and his actual inside it

Nothing here reads anything dated after the tip except the actuals, which are the answer.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import tips as T
from ivan.sports.nba.gamesim import possessions as X
from ivan.sports.nba.gamesim import script as SC
from ivan.sports.nba.gamesim import world as W
from ivan.sports.nba.names import normalize_name

STATS_OUT = ("pts", "fg3m", "reb", "ast", "stl", "blk", "tov", "fga", "fta", "minutes", "fpts")
BOX_COLS = {"pts": "points", "fg3m": "fg3m", "reb": "rebounds", "ast": "assists", "stl": "steals", "blk": "blocks", "tov": "turnovers", "fga": "fga", "fta": "fta",
            "minutes": "minutes", "fpts": "dk_fpts"}
LAYERS = [("possessions", "game", ["poss"]), ("points and margin", "game", ["total", "margin"]), ("minutes", "player", ["minutes"]),
          ("attempts", "player", ["fga", "fta"]), ("makes and outcomes", "player", ["pts", "fg3m", "reb", "ast", "stl", "blk", "tov"]), ("fantasy points", "player", ["fpts"])]
HIST_BINS = 24


def rerun_dir(dg: int, root: Optional[Path] = None) -> Path:
    return S.paths(int(dg), root).root / "rerun"


# ----------------------------------------------------------------------------- inputs
def lines_from_record(rows: list, players: list) -> Dict[str, dict]:
    """team -> {spread, total, home, opponent} from the record's game_lines rows (per-book rows or a consensus frame)."""
    from ivan.sports.nba.projection.lines import GameLines, consensus
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    cons = consensus(df) if "bookmaker" in df.columns else df
    tips: Dict[str, datetime] = {}
    for p in players:
        gt = p.get("gametime")
        if p.get("team") and gt:
            t = pd.Timestamp(gt).to_pydatetime()
            if p["team"] not in tips or t < tips[p["team"]]:
                tips[p["team"]] = t
    return GameLines(cons, tips=tips).by_team


def history_as_of(session: Session, day: date):
    """(HistoryState, its state before the day) from the box scores strictly before the day."""
    from ivan.sports.nba.projection.history import build_history, load_box_scores
    from ivan.sports.nba.projection import cuts as CUTS
    box = load_box_scores(session)
    hist = build_history(box[box.game_date < day])
    return hist, CUTS.join_sit(hist.before(day), box, session, before=day)


def rates_as_of(session: Session, day: date, players: list, odds: pd.DataFrame, history=None) -> Dict[str, Dict[str, float]]:
    """Per player the per-minute rates the live projection would have used at the tip: history before the day (shrunk) with
    the books' means over the projected minutes where priced. `history`: (HistoryState, state) already built."""
    from ivan.sports.nba.projection.market import blend_rates, market_means, market_rates
    from ivan.sports.nba.projection.rates import shrunk_rates
    hist, state = history if history is not None else history_as_of(session, day)
    basis = {str(p["name"]): float(p.get("minutes_proj") or 0.0) for p in players}
    market = {}
    if odds is not None and len(odds):
        o = odds.copy(); o["player"] = o.player.map(normalize_name)
        try:
            market = market_rates(market_means(o), basis).rates
        except Exception:   # noqa: BLE001 - odd odds rows: history alone
            market = {}
    out = {}
    for p in players:
        nm = str(p["name"])
        hr = shrunk_rates(state.loc[nm] if nm in state.index else None, hist.league_rates)
        out[nm] = blend_rates(hr, market.get(nm))
    return out


MIN_TARGET_MINUTES = 8.0     # a prop is a target only for a man the plan has on the floor this long (market.market_rates' own floor)


def targets_from_record(players: list, odds: Optional[pd.DataFrame], basis: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """Normalized name -> {stat: what the books' prop says he will do} from the record's props (market.market_means through
    market.target_mean), for the players the plan has at MIN_TARGET_MINUTES or more: what gamesim.prop_targets solves each priced
    player's drawn means to."""
    from ivan.sports.nba.projection.market import level_basis, load_calibration, market_means, target_mean
    cal = load_calibration(); basis = basis or level_basis()
    if odds is None or not len(odds):
        return {}
    o = odds.copy(); o["player"] = o.player.map(normalize_name)
    try:
        mm = market_means(o)
    except Exception:   # noqa: BLE001 - odd odds rows: no targets
        return {}
    on = {normalize_name(str(p["name"])): str(p.get("starter") or "") in ("confirmed", "expected") for p in players
          if float(p.get("minutes_proj") or 0.0) >= MIN_TARGET_MINUTES}
    out: Dict[str, Dict[str, float]] = {}
    for nm, st, mean in zip(mm.player, mm.stat, mm["mean"]):
        if nm in on and st in W.PROP_STATS and mean and mean > 0:
            out.setdefault(nm, {})[st] = target_mean(st, float(mean), cal, starter=on[nm], basis=basis)
    return out


def soft_pool(players: list, state: pd.DataFrame) -> int:
    """
    A tip record without the soft pool (no p_cut / fringe_p / minutes_sd on any player: every record written before 2026-11-19,
    the archive not having passed them) gets them from the history state as of the day the way the mapping does now
    (projection.cuts: every row rated except named starters, since the record does not say which rows carried a minutes pin; a
    zero-minute available player is fringe). Records that carry the fields are left alone. Returns how many players were filled.
    """
    from ivan.sports.nba.projection import cuts as CUTS
    from ivan.sports.nba.projection.live import OUT_STATUSES
    if any(p.get("p_cut") is not None for p in players):        # the key alone is not the value: tips.write_tip writes every field, None when the archive gave none
        return 0
    table = CUTS.load_table(); n = 0
    for p in players:
        nm = normalize_name(str(p.get("name") or "")); row = state.loc[nm] if nm in state.index else None
        own = None if row is None or "cut10" not in row.index or pd.isna(row["cut10"]) else float(row["cut10"])
        sd = None if row is None or "min_sd20" not in row.index or pd.isna(row["min_sd20"]) else float(row["min_sd20"])
        mins = float(p.get("minutes_proj") or 0.0); status = str(p.get("status") or "").upper()
        if mins > 0:
            p["p_cut"] = CUTS.cut_probability(table, mins, own, starter=str(p.get("starter") or "") in ("confirmed", "expected"), held=False, mode="all")
            p["fringe_p"] = 0.0; p["fringe_minutes"] = 0.0; p["minutes_sd"] = sd
        elif status not in OUT_STATUSES and p.get("fpts_mean") is None:
            fp, fm, _ = CUTS.fringe_profile(table, own)
            p["p_cut"] = 0.0; p["fringe_p"] = fp; p["fringe_minutes"] = fm; p["minutes_sd"] = None
        else:
            p["p_cut"] = 0.0; p["fringe_p"] = 0.0; p["fringe_minutes"] = 0.0; p["minutes_sd"] = None
        n += 1
    return n


def own_sit(players: list, state: pd.DataFrame, mode: str) -> int:
    """The record's p_sit set for a comparison: mode "own" rates every row with minutes from the history as of the day the way the
    mapping does (projection.cuts.sit_probability), "table" blanks it (the draw then uses the table's rate). Returns how many were rated."""
    from ivan.sports.nba.projection import cuts as CUTS
    table = CUTS.load_table(); n = 0
    for p in players:
        p["p_sit"] = None
        mins = float(p.get("minutes_proj") or 0.0)
        if mode != "own" or mins <= 0:
            continue
        nm = normalize_name(str(p.get("name") or "")); row = state.loc[nm] if nm in state.index else None
        num = lambda k: None if row is None or k not in row.index or pd.isna(row[k]) else float(row[k])   # noqa: E731
        p["p_sit"] = CUTS.sit_probability(table, mins, num("cut10"), num("sit_ewm"), num("sit_w"), starter=str(p.get("starter") or "") in ("confirmed", "expected"), mode="own")
        n += 1
    return n


def record_by_game(dg: int, root: Optional[Path] = None) -> Optional[Dict]:
    """
    The slate's tip records laid together so that every game is read from its own: a game that tips at 19:30 from the record
    written at 19:30 (tips.tip_for: the newest record at or before the game's tip), not from the first tip's, which is an
    hour and a half of news older. The same shape as tips.read_tip: `players` each team's rows from its game's record,
    `odds` those players' prop rows from the same record, `by_team` the game lines per team (lines_from_record of each
    record), `meta` the first record's with `by_game` {team: the record's tip} added. None for a slate without a record.
    """
    tips = T.tips_of(dg, root)
    if not tips:
        return None
    first = T.read_tip(dg, tips[0], root)
    team_tip: Dict[str, datetime] = {}
    for p in first["players"]:
        gt = p.get("gametime")
        if p.get("team") and gt:
            t = pd.Timestamp(gt).to_pydatetime()
            if p["team"] not in team_tip or t < team_tip[p["team"]]:
                team_tip[p["team"]] = t
    rec_of = {team: (T.tip_for(dg, t, root) or tips[0]) for team, t in team_tip.items()}
    recs = {tips[0]: first}
    players, odds, by_team = [], [], {}
    for t in sorted(set(rec_of.values()) | {tips[0]}):
        r = recs.get(t) or T.read_tip(dg, t, root)
        mine = [p for p in r["players"] if rec_of.get(p.get("team"), tips[0]) == t]
        if not mine:
            continue
        players += mine
        names = {normalize_name(str(p["name"])) for p in mine}
        o = r["odds"]
        if o is not None and len(o):
            odds.append(o[o.player.map(normalize_name).isin(names)])
        teams = {p["team"] for p in mine if p.get("team")}
        by_team.update({tm: v for tm, v in lines_from_record(r["game_lines"], r["players"]).items() if tm in teams})
    return dict(meta=dict(first["meta"], by_game={tm: t.isoformat(timespec="minutes") for tm, t in sorted(rec_of.items())}), players=players,
                odds=pd.concat(odds, ignore_index=True) if odds else pd.DataFrame(), by_team=by_team, game_lines=first["game_lines"])


def inputs_from_tip(session: Session, dg: int, tip: datetime, root: Optional[Path] = None, sit: Optional[str] = None,
                    basis: Optional[str] = None, priced_play="config", status_scratch="config", rec: Optional[Dict] = None) -> Tuple[List[W.GameIn], date, dict]:
    """sit: "own" | "table" sets every player's p_sit for a comparison (own_sit); None reads the record's. basis: "all" | "played"
    for the prop targets (config gamesim.level_basis when None). priced_play: the play chance of a priced man without a status
    (W.priced_play; "config" reads gamesim.priced_play, None is off); status_scratch: the scratch chance by status and role
    (W.status_scratch; "config" reads gamesim.status_scratch, None is off). `rec`: the record to read in place of `tip`'s
    (record_by_game: every game from its own tip record; `tip` is then only the day)."""
    rec = rec if rec is not None else T.read_tip(dg, tip, root)
    if rec is None:
        raise FileNotFoundError(f"slate {dg} has no tip record at {tip:%Y-%m-%d %H:%M}")
    day = tip.date()
    hist, state = history_as_of(session, day)
    soft_pool(rec["players"], state)                            # a record from before the soft pool: its cut and fringe fields from the history as of the day
    if sit:
        own_sit(rec["players"], state, sit)
    players = [p for p in rec["players"] if p.get("team") and p.get("opponent") and (p.get("fpts_mean") is not None or (p.get("fringe_p") or 0) > 0)]
    by_team = rec["by_team"] if rec.get("by_team") is not None else lines_from_record(rec["game_lines"], players)
    rates = rates_as_of(session, day, players, rec["odds"], history=(hist, state))
    prop_targets = targets_from_record(players, rec["odds"], basis)
    pp = W.priced_play_setting() if priced_play == "config" else priced_play
    ss = W.status_scratch_setting() if status_scratch == "config" else status_scratch
    is_five = lambda p: str(p.get("starter") or "") in ("confirmed", "expected")      # noqa: E731
    ev = X.load_events(); ev["game_date"] = pd.to_datetime(ev.game_date).dt.date
    seg = X.team_segments(ev[ev.game_date < day])
    paces = SC.team_paces(seg) if len(seg) else {}
    teams = W.load_teams(); league_pace = float(SC.game_pace(seg).poss.mean()) if len(seg) else teams["league_pace"]
    from ivan.sports.nba.projection.rotation import default_spread
    games: Dict[tuple, W.GameIn] = {}
    for p in players:
        key = tuple(sorted([p["team"], p["opponent"]]))
        if key not in games:
            g = by_team.get(p["team"]) or {}
            home = p["team"] if g.get("home") else (p["opponent"] if g else key[0]); away = key[1] if home == key[0] else key[0]
            gl = by_team.get(home) or {}
            games[key] = W.GameIn(home=home, away=away, spread_home=gl.get("spread"), total=gl.get("total"),
                                  pace_home=float(paces.get(home, league_pace)), pace_away=float(paces.get(away, league_pace)))
        cells = p.get("rotation_cells")
        games[key].players.setdefault(p["team"], []).append(W.PlayerIn(
            pid=int(p["id"]), name=normalize_name(str(p["name"])), team=p["team"], minutes=float(p.get("minutes_proj") or 0.0), rates=rates[str(p["name"])],
            cells=[int(x) for x in cells] if isinstance(cells, list) and len(cells) == W.MINUTES else None,
            boundary_sd=float(p["boundary_sd"]) if p.get("boundary_sd") else default_spread(float(p.get("minutes_proj") or 0.0)),
            p_out=W.status_scratch(float(p.get("p_out") or 0.0), p.get("status"), is_five(p), ss),
            fpts_mean=float(p.get("fpts_mean") or 0.0), fpts_std=float(p.get("fpts_std") or 0.0),
            p_cut=float(p.get("p_cut") or 0.0), fringe_p=float(p.get("fringe_p") or 0.0), fringe_minutes=float(p.get("fringe_minutes") or 0.0),
            minutes_sd=float(p["minutes_sd"]) if p.get("minutes_sd") else None,
            p_play=W.priced_play(p.get("p_play"), p.get("status"), prop_targets.get(normalize_name(str(p["name"]))), pp,
                               starter=str(p.get("starter") or "") in ("confirmed", "expected")),
            p_sit=None if p.get("p_sit") is None else float(p["p_sit"]),
            min_cap=None if p.get("min_cap") is None else float(p["min_cap"]),
            targets=prop_targets.get(normalize_name(str(p["name"])))))
    meta = dict(tip=tip.isoformat(timespec="minutes"), players=len(players), lined=sum(1 for g in games.values() if g.total is not None), games=len(games),
                record=rec["meta"])
    return list(games.values()), day, meta


# ----------------------------------------------------------------------------- actuals
def actuals(session: Session, day: date) -> pd.DataFrame:
    cols = ", ".join(sorted(set(BOX_COLS.values())))
    df = pd.read_sql(text(f"select game_id, player_name, team_abbreviation team, {cols} from nba_stats where game_date = :d").bindparams(d=day.isoformat()), session.get_bind())
    df["player"] = df.player_name.map(normalize_name)
    return df


def game_actuals(day: date, home: str, away: str) -> Optional[dict]:
    """The real possessions (both teams' mean) and points of one game from the events store; None without a stored feed."""
    ev = X.load_events()
    ev = ev[(pd.to_datetime(ev.game_date).dt.date == day) & ev.team.isin([home, away]) & ev.opp.isin([home, away])]
    if ev.empty:
        return None
    seg = X.team_segments(ev)
    gp = SC.game_pace(seg)
    h = gp[gp.team == home]; a = gp[gp.team == away]
    if h.empty or a.empty:
        return None
    return dict(poss=float((h.poss.iloc[0] + a.poss.iloc[0]) / 2), pts_home=float(h.pts.iloc[0]), pts_away=float(a.pts.iloc[0]), overtime=int(h.overtime.iloc[0]))


# ----------------------------------------------------------------------------- the scorecard
def _pit(sample: np.ndarray, x: float) -> float:
    s = np.sort(sample)
    return float((np.searchsorted(s, x, side="left") + np.searchsorted(s, x, side="right")) / (2.0 * len(s)))


def _band(sample: np.ndarray, x: float) -> bool:
    lo, hi = np.percentile(sample, [10, 90])
    return bool(lo <= x <= hi)


def scorecard(world: W.World, act: pd.DataFrame, games_act: Dict[tuple, Optional[dict]], published: Dict[int, dict]) -> List[dict]:
    """One row per layer and metric. Player rows use the players who played (minutes > 0); game rows the games with a stored feed."""
    rows = []
    # games
    for layer, _, metrics in LAYERS[:2]:
        for m in metrics:
            vals, pits, inb, pub = [], [], [], []
            for g in world.games:
                ga = games_act.get((g["home"], g["away"]))
                if not ga:
                    continue
                if m == "poss":
                    draw, truth = g["poss"], ga["poss"]
                elif m == "total":
                    draw, truth = g["total_pts"], ga["pts_home"] + ga["pts_away"]
                else:
                    draw, truth = g["margin"], ga["pts_home"] - ga["pts_away"]
                vals.append(abs(float(draw.mean()) - truth)); pits.append(_pit(draw, truth)); inb.append(_band(draw, truth))
                if m == "total" and g["total"] is not None:
                    pub.append(abs(g["total"] - truth))
                if m == "margin" and g["spread_home"] is not None:
                    pub.append(abs(-g["spread_home"] - truth))
            if vals:
                rows.append(dict(layer=layer, metric=m, n=len(vals), mae=float(np.mean(vals)), bias=None, in_band=float(np.mean(inb)), pit=float(np.mean(pits)),
                                 mae_published=float(np.mean(pub)) if pub else None, note="the line" if pub else None))
    # players
    a = act[act.minutes > 0].set_index("player")
    idx = {nm: j for j, nm in enumerate(world.names)}
    for layer, _, metrics in LAYERS[2:]:
        for m in metrics:
            col = BOX_COLS[m]
            errs, pits, inb, pubs = [], [], [], []
            for nm, j in idx.items():
                if nm not in a.index:
                    continue
                truth = float(a.loc[nm, col]) if not isinstance(a.loc[nm], pd.DataFrame) else float(a.loc[nm, col].iloc[0])
                draw = world.fpts[:, j] if m == "fpts" else world.stats[m][:, j]
                errs.append(float(draw.mean()) - truth); pits.append(_pit(draw, truth)); inb.append(_band(draw, truth))
                pb = published.get(world.pids[j])
                if pb and m in ("minutes", "fpts") and pb.get(m) is not None:
                    pubs.append(abs(float(pb[m]) - truth))
            if errs:
                e = np.asarray(errs)
                rows.append(dict(layer=layer, metric=m, n=len(errs), mae=float(np.abs(e).mean()), bias=float(e.mean()), in_band=float(np.mean(inb)), pit=float(np.mean(pits)),
                                 mae_published=float(np.mean(pubs)) if pubs else None, note="the projection at the tip" if pubs else None))
    # the minutes layer by planned role (DNPs counted: a cut to zero is the point) and the pool's leakage
    a_all = act.set_index("player"); a_all = a_all[~a_all.index.duplicated()]
    plan = {world.pids[j]: (published.get(world.pids[j]) or {}).get("minutes") for j in range(len(world.names))}
    for label, lo, hi in (("deep (<=12)", 0.0, 12.0), ("bench (12-22)", 12.0, 22.0), ("starter (22-30)", 22.0, 30.0), ("star (30+)", 30.0, 99.0)):
        errs, inb, below, above, under8, pubs, sds, zero_p, zero_y = [], [], [], [], [], [], [], [], []
        for nm, j in idx.items():
            pl = plan.get(world.pids[j])
            if pl is None or pl <= 0 or not (lo <= pl < hi) or nm not in a_all.index:
                continue
            truth = float(a_all.loc[nm, "minutes"] or 0.0); draw = world.stats["minutes"][:, j]
            errs.append(float(draw.mean()) - truth); inb.append(_band(draw, truth)); sds.append(float(draw.std()))
            below.append(truth < np.percentile(draw, 10)); above.append(truth > np.percentile(draw, 90)); under8.append(truth < 8.0)
            pubs.append(abs(float(pl) - truth)); zero_p.append(float((draw <= 0).mean())); zero_y.append(truth <= 0)
        if errs:
            e = np.asarray(errs)
            rows.append(dict(layer="minutes by role", metric=label, n=len(errs), mae=float(np.abs(e).mean()), bias=float(e.mean()), in_band=float(np.mean(inb)), pit=None,
                             mae_published=float(np.mean(pubs)),
                             note=f"below p10 {np.mean(below):.0%} · above p90 {np.mean(above):.0%} · under 8 min {np.mean(under8):.0%} · drawn sd {np.mean(sds):.1f} vs error sd {e.std():.1f}"))
            # who sits: the share of the worlds he never gets on the floor against whether he did (a man out hurt that night is in neither: no box row)
            z = np.asarray(zero_p); y = np.asarray(zero_y, dtype=float)
            rows.append(dict(layer="who sits", metric=label, n=len(z), mae=float(((z - y) ** 2).mean()), bias=float(z.mean() - y.mean()), in_band=None, pit=None, mae_published=None,
                             note=f"Brier of 'no minutes tonight' in mae; drawn {z.mean():.1%} of the worlds vs {y.mean():.1%} of the nights"))
    teams = sorted(set(world.team_of)); pool = set(world.names)
    if teams:
        drawn_pool = float(world.stats["minutes"].mean(axis=0).sum()) / len(teams)
        mine = act[act.team.isin(teams)]
        actual_pool = float(mine[mine.player.isin(pool)].minutes.fillna(0).sum()) / len(teams)
        outside = mine[~mine.player.isin(pool) & (mine.minutes.fillna(0) > 0)]
        rows.append(dict(layer="minutes by role", metric="pool minutes a team", n=len(teams), mae=drawn_pool, bias=drawn_pool - actual_pool, in_band=None, pit=None, mae_published=None,
                         note=f"drawn {drawn_pool:.0f} vs the pool's actual {actual_pool:.0f}; {outside.minutes.sum() / len(teams):.0f} a team went to {len(outside)} players outside the World"))
    rows.append(dict(layer="ownership and the field", metric="ownership", n=0, mae=None, bias=None, in_band=None, pit=None, mae_published=None, note="not rerun: the field model is a separate component"))
    return rows


# ----------------------------------------------------------------------------- run and store
def rerun(session: Session, dg: int, n: int = 1000, seed: Optional[int] = 0, tip: Optional[datetime] = None, root: Optional[Path] = None, log=print,
          params: Optional[dict] = None, write: bool = True, by_game: bool = False) -> dict:
    """params: overrides on the World's parameters (e.g. {"rotation": "stints"}); write False scores without leaving a rerun on file.
    by_game: every game from its own tip record (record_by_game: what we knew just before that game tipped), which is what the
    backtest page and scripts/nba/rerun_slate.py run; else one record for the whole slate, `tip`'s or the first (the gates that
    pool slates read the first, the state at lock)."""
    tips = T.tips_of(dg, root)
    if not tips:
        raise FileNotFoundError(f"slate {dg} has no tip records (data/nba/slates/{dg}/tips/)")
    merged = record_by_game(dg, root) if by_game and tip is None else None
    tip = tip or tips[0]
    sit = (params or {}).get("sit")
    games, day, meta = inputs_from_tip(session, dg, tip, root, sit=sit, basis=(params or {}).get("level_basis"),
                                       priced_play=(params or {}).get("priced_play", "config"),
                                       status_scratch=(params or {}).get("status_scratch", "config"), rec=merged)
    used = sorted(set((merged or {}).get("meta", {}).get("by_game", {}).values()))
    log(f"slate {dg}: " + (f"each game from its own tip record ({', '.join(u[-5:] for u in used)})" if merged else f"tip {tip:%m-%d %H:%M}")
        + f", {meta['players']} players, {meta['games']} games ({meta['lined']} lined); drawing {n} worlds as of {day}")
    if params:
        from ivan.sports.nba.gamesim import script as SC
        params = {**SC.load_params(), **params}
    world = W.World.draw(session, n=n, seed=seed, as_of=day, games=games, log=log, params=params)
    act = actuals(session, day)
    games_act = {(g["home"], g["away"]): game_actuals(day, g["home"], g["away"]) for g in world.games}
    rec = merged or T.read_tip(dg, tip, root)
    published = {int(p["id"]): dict(minutes=p.get("minutes_proj"), fpts=p.get("fpts_mean"), fpts_std=p.get("fpts_std"), own=p.get("ownership")) for p in rec["players"]}
    card = scorecard(world, act, games_act, published)
    if not write:
        return dict(meta=dict(draft_group=int(dg), tip=tip.isoformat(timespec="minutes"), by_game=bool(merged), tips=used or [tip.isoformat(timespec="minutes")], day=day.isoformat(), n=int(n), seed=seed, inputs=meta, scorecard=card,
                              games=[dict(home=g["home"], away=g["away"]) for g in world.games]), world=world, dir=None)
    from ivan.core.gitinfo import git_state
    gs = git_state()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{gs.get('commit') or 'nocommit'}"
    d = rerun_dir(dg, root) / name
    d.mkdir(parents=True, exist_ok=True)
    a = act.set_index("player")
    players = []
    for j, nm in enumerate(world.names):
        row = dict(name=nm, pid=world.pids[j], team=world.team_of[j], published=published.get(world.pids[j]), actual=None)
        if nm in a.index:
            r = a.loc[nm] if not isinstance(a.loc[nm], pd.DataFrame) else a.loc[nm].iloc[0]
            row["actual"] = {m: float(r[c]) for m, c in BOX_COLS.items()}
        players.append(row)
    arrays = {m: (world.fpts if m == "fpts" else world.stats[m]).astype(np.float32) for m in STATS_OUT}
    np.savez_compressed(d / "arrays.npz", **arrays)
    (d / "players.json").write_text(json.dumps(players, default=str))
    gm = [dict(home=g["home"], away=g["away"], P=g["P"], spread_home=g["spread_home"], total=g["total"], factor=g["factor"], target_points=g["target_points"],
               exp_points=g["exp_points"], drawn_total=float(g["total_pts"].mean()), drawn_margin=float(g["margin"].mean()), drawn_poss=float(g["poss"].mean()),
               p_ot=float((g["overtime"] > 0).mean()), garbage=float((g["garbage_at"] >= 0).mean()), actual=games_act.get((g["home"], g["away"])),
               hist_total=np.histogram(g["total_pts"], bins=HIST_BINS)[0].tolist(), hist_margin=np.histogram(g["margin"], bins=HIST_BINS)[0].tolist(),
               edges_total=np.histogram(g["total_pts"], bins=HIST_BINS)[1].tolist(), edges_margin=np.histogram(g["margin"], bins=HIST_BINS)[1].tolist()) for g in world.games]
    meta_out = dict(draft_group=int(dg), tip=tip.isoformat(timespec="minutes"), by_game=bool(merged), tips=used or [tip.isoformat(timespec="minutes")], day=day.isoformat(), n=int(n), seed=seed, commit=gs.get("commit"), dirty=gs.get("dirty"),
                    subject=gs.get("subject"), written_at=datetime.now().isoformat(timespec="seconds"), inputs=meta, moments=W.moments(world), scorecard=card, games=gm)
    (d / "meta.json").write_text(json.dumps(meta_out, indent=1, default=str))
    log(f"written {d}")
    return dict(meta=meta_out, players=players, arrays=arrays, dir=d)


def list_reruns(dg: int, root: Optional[Path] = None) -> List[str]:
    d = rerun_dir(dg, root)
    return sorted(p.name for p in d.iterdir() if p.is_dir() and (p / "meta.json").exists()) if d.is_dir() else []


def load(dg: int, name: str, root: Optional[Path] = None) -> Optional[dict]:
    d = rerun_dir(dg, root) / name
    if not (d / "meta.json").exists():
        return None
    arrays = dict(np.load(d / "arrays.npz")) if (d / "arrays.npz").exists() else {}
    return dict(meta=json.loads((d / "meta.json").read_text()), players=json.loads((d / "players.json").read_text()), arrays=arrays, dir=d)


def load_latest(dg: int, root: Optional[Path] = None) -> Optional[dict]:
    names = list_reruns(dg, root)
    return load(dg, names[-1], root) if names else None


def histogram(sample: np.ndarray, actual: Optional[float], bins: int = HIST_BINS) -> dict:
    """Bar heights 0..1, the bin edges, which bin holds the actual (or None), the 10-90 band bins: what the sparkline draws."""
    sample = np.asarray(sample, dtype=float)
    lo, hi = float(sample.min()), float(sample.max())
    if actual is not None:
        lo, hi = min(lo, actual), max(hi, actual)
    if hi <= lo:
        hi = lo + 1.0
    counts, edges = np.histogram(sample, bins=bins, range=(lo, hi))
    top = counts.max() if counts.max() > 0 else 1
    q10, q90 = np.percentile(sample, [10, 90])
    at = None if actual is None else int(min(bins - 1, max(0, np.searchsorted(edges, actual, side="right") - 1)))
    return dict(bars=[float(c) / float(top) for c in counts], lo=lo, hi=hi, at=at, pit=None if actual is None else _pit(sample, actual),
                band=[int(min(bins - 1, max(0, np.searchsorted(edges, q, side="right") - 1))) for q in (q10, q90)], mean=float(sample.mean()))


def player_view(rec: dict, stat: str = "fpts") -> Dict[str, List[dict]]:
    """team -> rows (sorted by the published fantasy mean): published / drawn mean / actual for minutes and fpts, the stat's histogram with the actual."""
    arr = rec["arrays"].get(stat if stat in rec["arrays"] else "fpts")
    fp = rec["arrays"].get("fpts"); mn = rec["arrays"].get("minutes")
    out: Dict[str, List[dict]] = {}
    for j, p in enumerate(rec["players"]):
        a = p.get("actual") or {}
        pub = p.get("published") or {}
        row = dict(name=p["name"], pid=p["pid"], played=bool(a) and float(a.get("minutes") or 0) > 0,
                   min_pub=pub.get("minutes"), min_sim=float(mn[:, j].mean()) if mn is not None else None, min_act=a.get("minutes"),
                   fpts_pub=pub.get("fpts"), fpts_sim=float(fp[:, j].mean()) if fp is not None else None, fpts_sd_sim=float(fp[:, j].std()) if fp is not None else None,
                   fpts_act=a.get("fpts"), stat_sim=float(arr[:, j].mean()) if arr is not None else None, stat_act=a.get(stat),
                   hist=histogram(arr[:, j], a.get(stat) if a else None) if arr is not None else None)
        out.setdefault(p["team"], []).append(row)
    for t in out:
        out[t].sort(key=lambda r: -(r["fpts_pub"] or 0))
    return out
