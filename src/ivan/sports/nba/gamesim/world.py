# src/ivan/sports/nba/gamesim/world.py
"""
The World: every game of the slate simulated minute by minute, n worlds at once.

Inputs per game: the pool rows of both teams (ivan.sports.nba.models.NBAPlayer: minutes_proj, the per-minute rates the
projection stored for points, rebounds, assists, steals, blocks, turnovers and threes, the rotation grid row, the
substitution spread, the scratch probability), the books' spread and total (projection.lines.GameLines), each team's
trailing pace and the league constants (data/nba/models/gamesim/teams.json, written by `gamesim.py fit-script`), each
player's shooting profile (gamesim.profiles) and foul rate (gamesim.rotation.FoulRates), the position groups.

For each game:

  A  the script (gamesim.script.draw): the pace of the night and the possessions of every six-minute segment;
  B  the rotation (gamesim.rotation.draw): each team's on-floor coverage per player per minute, with scratches, fouls and
     the heirs; garbage time (off by default, config gamesim.garbage: garbage_setting) is applied here, minute by minute,
     off the emergent score;
  C  the usage: each minute the team's possessions (the segment's, spread over its six minutes) become two-point attempts,
     three-point attempts, free throws and turnovers at the team's pie (Poisson), split among the five on the floor by
     their per-minute rates times their coverage (multinomial); the pie is the roster's own expected totals per
     possession, with the attempts scaled by one team factor so the expected points are what the lines say the team
     scores (World.reconcile reports the factor);
  D  the outcomes: makes by each player's percentages; the misses become offensive rebounds at the team's share and,
     of the rest, defensive rebounds for the other five at the defence's share (p_dreb: a miss nobody is credited with, a
     team or dead-ball rebound, is about one in six of them); the turnovers become the other team's steals; the missed field goals the
     other team's blocks; the makes carry assists at the team's assisted share. The score accumulates, the lead decides
     garbage time (the closers out while it holds, back if it does not), a tie at the buzzer plays overtime with the five
     on the floor.

The result is every player's stat line in every world (World.stats: pts, fg3m, reb, ast, stl, blk, tov, minutes, fouls),
his DraftKings points (with the double-double and triple-double bonuses out of the joint draw), and every game's score,
possessions and overtime. to_player_samples() is the {player id: fpts[n]} the field, the contest sim and the chooser
already consume. The dependence between players is the game: the same possessions, the same five, the same misses and
turnovers on both sides, the same blowout.

`state` (the late swap): a dict per game with the clock and each player's line so far is accepted by draw_game and the
remaining minutes are simulated from it (phase 2 of the plan; the parameter is in place, the live box-score reader is not).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from ivan.sports.nba.gamesim import profiles as PR
from ivan.sports.nba.gamesim import rotation as RO
from ivan.sports.nba.gamesim import script as SC
from ivan.sports.nba import scoring
from ivan.sports.nba.paths import MODELS_DIR

TEAMS_JSON = MODELS_DIR / "gamesim" / "teams.json"
MINUTES = 48
SEG_MIN = 6
OT_MIN = 5
STATS = ("pts", "fg3m", "reb", "ast", "stl", "blk", "tov")
SCORING_KEYS = {"pts": "points", "fg3m": "fg3m", "reb": "rebounds", "ast": "assists", "stl": "steals", "blk": "blocks", "tov": "turnovers"}
LEAGUE_DEFAULTS = dict(league_pace=98.5, oreb_share=0.26, ast_share=0.60, p_stl=0.55, p_blk=0.11, ft_miss_live=0.5, p_dreb=0.84, paces={})
P_DREB_LO, P_DREB_HI = 0.6, 0.97    # the defence's share of the misses the offence did not rebound that a player is credited with (league 0.83-0.84 in
                                    # the box scores: the rest are team and dead-ball rebounds). Until 2026-11-13 every one of them went to a player
                                    # and the drawn rebounds ran about 5 a team-game over the plan
FACTOR_LO, FACTOR_HI = 0.7, 1.4         # the team reconciliation factor on attempts


# ----------------------------------------------------------------------------- inputs
@dataclass
class PlayerIn:
    pid: int
    name: str
    team: str
    minutes: float
    rates: Dict[str, float]            # per minute: points, rebounds, assists, steals, blocks, turnovers, fg3m
    cells: Optional[List[int]]
    boundary_sd: Optional[float]
    p_out: float
    fpts_mean: float
    fpts_std: float
    p_cut: float = 0.0                  # the soft pool (projection.cuts): P(the rotation does not hold for him tonight)
    p_sit: Optional[float] = None       # his own chance of sitting the whole night while available (the pool's p_sit); None = rotation_pool_scale x p_cut x the DNP share
    p_play: Optional[float] = None      # a hand play chance (the pool's p_play): he gets on the floor in this share of the worlds; None = the draw's own
    min_cap: Optional[float] = None     # a hand ceiling of regulation minutes (the pool's min_cap); None = the draw's own (gamesim.stints.minute_caps)
    fringe_p: float = 0.0               # a player the plan left at zero: P(he plays anyway) ...
    fringe_minutes: float = 0.0         # ... and the minutes he takes when he does
    minutes_sd: Optional[float] = None  # his own spread: the sd of his minutes over his recent games (history.min_sd20)
    targets: Optional[Dict[str, float]] = None   # stat (PROP_STATS) -> the books' mean of it tonight: what his drawn mean is solved to (gamesim.prop_targets)


@dataclass
class GameIn:
    home: str
    away: str
    spread_home: Optional[float]
    total: Optional[float]
    pace_home: float
    pace_away: float
    players: Dict[str, List[PlayerIn]] = field(default_factory=dict)      # team -> players


def load_teams(path: Path = TEAMS_JSON) -> dict:
    t = dict(LEAGUE_DEFAULTS)
    if Path(path).exists():
        try:
            t.update(json.loads(Path(path).read_text()))
        except Exception:   # noqa: BLE001
            pass
    return t


def garbage_setting() -> bool:
    """config/nba.json gamesim.garbage: whether the World pulls the closers in a blowout. Off by default: the grid's minutes are
    the books' implied minutes, which already carry the blowout discount, so a pull on top of them double counts it (2026-11-09:
    57% of worlds on a slate of 10 to 21 point spreads, every star 4 minutes short, the end of every bench 5 long;
    docs/nba/notes/garbage_time_2026-11-09.md)."""
    try:
        from ivan.core.config import cfg, load_config
        return bool(cfg(load_config("nba"), "gamesim.garbage", False))
    except Exception:   # noqa: BLE001 - no config file: the default
        return False


def rotation_setting() -> str:
    """config/nba.json gamesim.rotation: 'plan' (the mapped grid with jittered substitutions, gamesim.rotation.draw) or 'stints'
    (the rotation drawn stint by stint from each man's minutes, gamesim.stints)."""
    try:
        from ivan.core.config import cfg, load_config
        return str(cfg(load_config("nba"), "gamesim.rotation", "plan"))
    except Exception:   # noqa: BLE001 - no config file: the default
        return "plan"


def pool_setting() -> tuple:
    """config/nba.json gamesim.rotation_pool (whether the stint rotation draws each team's rotation per world: who the coach uses
    tonight, gamesim.stints.sit_draw) and gamesim.rotation_pool_scale (the factor on each man's sit chance). Off and 1.0 without a config."""
    try:
        from ivan.core.config import cfg, load_config
        c = load_config("nba")
        return bool(cfg(c, "gamesim.rotation_pool", False)), float(cfg(c, "gamesim.rotation_pool_scale", 1.0))
    except Exception:   # noqa: BLE001 - no config file: the default
        return False, 1.0


def targets_setting() -> bool:
    """config/nba.json gamesim.prop_targets: whether a priced player's drawn mean of each priced stat is solved to the books' mean
    and the team's points to the line (`solve_targets`). Off without a config."""
    try:
        from ivan.core.config import cfg, load_config
        return bool(cfg(load_config("nba"), "gamesim.prop_targets", False))
    except Exception:   # noqa: BLE001 - no config file: the default
        return False


def priced_play_setting() -> Optional[float]:
    """config/nba.json gamesim.priced_play: the share of the worlds a man with a points prop and no injury status gets on the floor
    (`priced_play`), in place of his cut history's sits and the bench scratch chance by salary. None (off) without a config."""
    try:
        from ivan.core.config import cfg, load_config
        v = cfg(load_config("nba"), "gamesim.priced_play", None)
        return None if v is None else float(min(1.0, max(0.0, float(v))))
    except Exception:   # noqa: BLE001 - no config file: off
        return None


NO_STATUS = ("", "NONE", "NAN", "NULL")


def status_scratch_setting() -> Optional[dict]:
    """config/nba.json gamesim.status_scratch: {status: {"start": p, "bench": p}}, the chance a man carrying that injury status at
    the tip does not play (`status_scratch`). None (off) without a config."""
    try:
        from ivan.core.config import cfg, load_config
        v = cfg(load_config("nba"), "gamesim.status_scratch", None)
        return dict(v) if isinstance(v, dict) and v else None
    except Exception:   # noqa: BLE001 - no config file: off
        return None


def status_scratch(p_out: float, status, starter: bool, table: Optional[dict]) -> float:
    """
    The scratch chance the draw gives a man: the mapping's (p_out), raised to the table's for his status and role when he carries
    one. The mapping gives a pinned row or a named starter no scratch chance, and every rotation row is pinned, so a questionable
    man was drawn as certain to play: of 124 questionable players at the first tip on 47 slates (2026-10-23 to 12-02) the 59 off
    the bench sat 46% of the time and the 65 in the five 15%, against 4% and 0% drawn. A hand play chance still replaces it
    (the stint draw ignores p_out for a man with one).
    """
    row = (table or {}).get(str(status or "").strip().upper())
    if not isinstance(row, dict):
        return float(p_out or 0.0)
    return float(max(float(p_out or 0.0), float(row.get("start" if starter else "bench", 0.0))))


def priced_play(p_play: Optional[float], status, targets: Optional[dict], share: Optional[float], starter: bool = False) -> Optional[float]:
    """
    The play chance the draw gives a man: the hand one when typed (the desk's play% box, always first); else `share` (config
    gamesim.priced_play) when the books have a points prop on him, he carries no injury status and he is not one of the named five
    (a starter is certain already); else None (the draw's own: his cut history's sits, his status's or his salary's scratch chance). The books do not post a line on a man who may not be used:
    of 1,261 no-status bench players with a points prop on 47 slates (2026-10-23 to 12-02) 16 did not play (1.3%), against 19% of
    1,037 without one; the 17 the mapping had given the 35% bench scratch chance all played.
    """
    if p_play is not None:
        return float(p_play)
    if share is None or starter or not targets or not (targets.get("points") or 0) > 0 or str(status or "").strip().upper() not in NO_STATUS:
        return None
    return float(share)


def minute_cap_setting():
    """config/nba.json gamesim.minute_cap: with rotation = stints, each man's ceiling of regulation minutes from the minutes he is
    steered to (gamesim.stints.minute_caps): null / false = none (the default), true = the measured table, or a dict
    {"abs": 44, "headroom": [[upto, over], ...]}."""
    try:
        from ivan.core.config import cfg, load_config
        return cfg(load_config("nba"), "gamesim.minute_cap", None)
    except Exception:   # noqa: BLE001
        return None


def states_setting() -> bool:
    """config/nba.json gamesim.minutes_states: with rotation = stints, whether a man's minutes are steered by the state of his night
    (starts / off the bench / does not play: projection.minutes_states) instead of to the pin. Off without a config."""
    try:
        from ivan.core.config import cfg, load_config
        return bool(cfg(load_config("nba"), "gamesim.minutes_states", False))
    except Exception:   # noqa: BLE001 - no config file: the default
        return False


@dataclass
class WorldContext:
    """
    What every draw of a slate shares: the script's parameters, the league constants, the position groups, the shooting
    profiles and the foul rates (cut at `as_of` for a rerun). Built once (about 2.5 s, the groups most of it) and handed to
    World.draw and draw_game for every game, so the desk's per-game draw costs the draw alone (projection.worlds.context
    keeps one per process).
    """
    params: dict
    teams: dict
    groups: Dict[str, str]
    profiles: PR.ShootingProfiles
    prof_state: pd.DataFrame
    foul_rates: RO.FoulRates
    foul_state: pd.DataFrame
    as_of: Optional[date] = None
    stints: Optional[object] = None      # gamesim.stints.Context when params["rotation"] == "stints"

    @classmethod
    def build(cls, session: Session, as_of: Optional[date] = None, params: Optional[dict] = None, teams: Optional[dict] = None) -> "WorldContext":
        from ivan.sports.nba.projection.groups import group_of, position_map
        params = dict(params or SC.load_params()); teams = teams or load_teams()
        if "garbage" not in params:
            params["garbage"] = garbage_setting()
        groups = {nm: group_of(p) for nm, p in position_map(session).items()}
        box = PR.load_box(session, before=as_of)
        profiles = PR.ShootingProfiles.build(box)
        prof_state = profiles.before(as_of) if as_of else profiles.latest()
        fr = RO.FoulRates.load(session)
        foul_state = fr.before(as_of) if as_of else fr.rows.groupby("player").tail(1).set_index("player")
        if "rotation" not in params:
            params["rotation"] = rotation_setting()
        if "rotation_pool" not in params:
            params["rotation_pool"], scale = pool_setting()
            params.setdefault("rotation_pool_scale", scale)
        if "minutes_states" not in params:
            params["minutes_states"] = states_setting()
        if "minute_cap" not in params:
            params["minute_cap"] = minute_cap_setting()
        if "prop_targets" not in params:
            params["prop_targets"] = targets_setting()
        if "level_basis" not in params:
            from ivan.sports.nba.projection.market import level_basis
            params["level_basis"] = level_basis()
        st = None
        if params["rotation"] == "stints":
            from ivan.sports.nba.gamesim import stints as ST
            st = ST.Context.build(session, groups, as_of=as_of, p=ST.load(Path(params["stints_path"])) if params.get("stints_path") else None,
                                  states=bool(params["minutes_states"]), states_path=params.get("minutes_states_path"))
        return cls(params=params, teams=teams, groups=groups, profiles=profiles, prof_state=prof_state, foul_rates=fr, foul_state=foul_state, as_of=as_of, stints=st)

    def with_params(self, params: dict) -> "WorldContext":
        from dataclasses import replace
        return replace(self, params=dict(params))

    def draw_game(self, game: "GameIn", n: int, rng: np.random.Generator, state: Optional[dict] = None) -> dict:
        return draw_game(game, n, rng, self.params, self.teams, self.prof_state, self.profiles, self.foul_state, self.foul_rates, self.groups, state, self.stints)


def _rates_of(p, league_rates: Dict[str, float]) -> Dict[str, float]:
    """The pool's per-minute rates; a player without them gets the league's shape scaled to his fantasy mean."""
    if isinstance(p.rates, dict) and p.rates:
        return {k: float(v) for k, v in p.rates.items()}
    mins = float(p.minutes_proj or 0.0)
    if mins <= 0 or not p.fpts_mean:
        return dict(league_rates)
    fpm_league = scoring.DK_WEIGHTS["points"] * float(league_rates.get("points", 0.0)) or 1.0     # the points rate alone sets the scale
    scale = float(p.fpts_mean) / mins / max(fpm_league, 1e-6)
    return {k: v * scale for k, v in league_rates.items()}


LEAGUE_RATES = {"points": 0.47, "rebounds": 0.185, "assists": 0.105, "steals": 0.031, "blocks": 0.021, "turnovers": 0.055, "fg3m": 0.055}


TARGET_MIN_MINUTES = 8.0          # a prop is a target only for a man the plan has on the floor this long
NEWS_BASIS_MINUTES = 15.0         # a priced teammate the rates were fetched with at this many minutes, now at zero: news after the props
NEWS_LO, NEWS_HI = 0.6, 1.6       # how far a stale prop moves with the man's minutes until the books repost


def live_targets(session: Session, players, basis: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """
    Normalized name -> {stat: what the books' prop says he will do tonight}, from the slate's market rates (nba_market_rate: the
    books' mean and the minutes he projected to when the props were fetched) through projection.market.target_mean (the line per
    stat and role that takes the market mean to the real mean). The prop holds whatever the minutes pin says, with one exception:
    when a priced teammate the rates were fetched with at NEWS_BASIS_MINUTES or more is now at zero (ruled out after the props
    were posted), the team's props are stale until the books repost, and each target moves with the man's own minutes against
    those at the fetch (held to NEWS_LO .. NEWS_HI). Empty without the table. basis: "all" | "played" (config gamesim.level_basis
    when None): whether the target is his mean over every night or over the nights he plays (market.target_mean).
    """
    from ivan.sports.nba.names import normalize_name
    from ivan.sports.nba.projection.market import level_basis, load_calibration, target_mean
    basis = basis or level_basis()
    try:
        from ivan.sports.nba.models import NBAMarketRate
        rows = session.query(NBAMarketRate).all()
    except Exception:   # noqa: BLE001 - a slate file without the table
        return {}
    means: Dict[str, Dict[str, float]] = {}; basis: Dict[str, float] = {}
    for r in rows:
        if r.stat in PROP_STATS and r.market_mean and float(r.market_mean) > 0:
            means.setdefault(r.player_name, {})[r.stat] = float(r.market_mean); basis[r.player_name] = float(r.basis_minutes or 0.0)
    now = {normalize_name(p.name): (float(p.minutes_proj or 0.0), p.team, bool(p.rotation_cells[0]) if isinstance(p.rotation_cells, list) and p.rotation_cells else None) for p in players}
    news = {now[nm][1] for nm, b in basis.items() if nm in now and b >= NEWS_BASIS_MINUTES and now[nm][0] <= 0}
    cal = load_calibration(); out: Dict[str, Dict[str, float]] = {}
    for nm, by in means.items():
        if nm not in now or now[nm][0] < TARGET_MIN_MINUTES:
            continue
        mins, team, starter = now[nm]
        f = float(np.clip(mins / basis[nm], NEWS_LO, NEWS_HI)) if team in news and basis.get(nm, 0.0) > 0 else 1.0
        out[nm] = {st: target_mean(st, m, cal, starter, basis) * f for st, m in by.items()}
    return out


def slate_inputs(session: Session, teams: Optional[dict] = None) -> List[GameIn]:
    """Every game of the slate with its players, lines and paces, from the pool."""
    from ivan.sports.nba.projection.lines import GameLines
    teams = teams or load_teams()
    everyone = session.execute(select(__import__("ivan.sports.nba.models", fromlist=["NBAPlayer"]).NBAPlayer)).scalars().all()
    players = [p for p in everyone if p.team and p.opponent and (p.fpts_mean is not None or (p.fringe_p or 0) > 0)]
    tips: dict = {}
    for p in players:
        if p.gametime and (p.team not in tips or p.gametime < tips[p.team]):
            tips[p.team] = p.gametime
    try:
        lines = GameLines.load(session, tips=tips)
    except Exception:   # noqa: BLE001
        lines = GameLines(pd.DataFrame())
    games: Dict[tuple, GameIn] = {}
    from ivan.sports.nba.names import normalize_name
    prop_targets = live_targets(session, everyone)          # everyone: a man ruled out is how a team's props are known to be stale
    pp = priced_play_setting(); ss = status_scratch_setting()
    five = lambda p: bool(isinstance(p.rotation_cells, list) and p.rotation_cells and p.rotation_cells[0])      # noqa: E731 - on the floor at the tip
    for p in players:
        key = tuple(sorted([p.team, p.opponent]))
        if key not in games:
            g = lines.by_team.get(p.team) or {}
            home = p.team if g.get("home") else (p.opponent if g else key[0])
            away = key[1] if home == key[0] else key[0]
            gl = lines.by_team.get(home) or {}
            sp = gl.get("spread"); tot = gl.get("total")
            paces = teams.get("paces") or {}
            games[key] = GameIn(home=home, away=away, spread_home=None if sp is None else float(sp), total=None if tot is None else float(tot),
                                pace_home=float(paces.get(home, teams["league_pace"])), pace_away=float(paces.get(away, teams["league_pace"])))
        games[key].players.setdefault(p.team, []).append(PlayerIn(
            pid=int(p.id), name=normalize_name(p.name), team=p.team, minutes=float(p.minutes_proj or 0.0), rates=_rates_of(p, LEAGUE_RATES),
            cells=[int(x) for x in p.rotation_cells] if isinstance(p.rotation_cells, list) and len(p.rotation_cells) == MINUTES else None,
            boundary_sd=float(p.boundary_sd) if p.boundary_sd else None, p_out=status_scratch(p.p_out, p.status, five(p), ss),
            fpts_mean=float(p.fpts_mean or 0.0), fpts_std=float(p.fpts_std or 0.0),
            p_cut=float(p.p_cut or 0.0), fringe_p=float(p.fringe_p or 0.0), fringe_minutes=float(p.fringe_minutes or 0.0),
            minutes_sd=float(p.minutes_sd) if p.minutes_sd else None, p_play=priced_play(getattr(p, "p_play", None), p.status, prop_targets.get(normalize_name(p.name)), pp, starter=five(p)),
            p_sit=None if getattr(p, "p_sit", None) is None else float(p.p_sit),
            min_cap=None if getattr(p, "min_cap", None) is None else float(p.min_cap),
            targets=prop_targets.get(normalize_name(p.name))))
    return list(games.values())


# ----------------------------------------------------------------------------- one team's setup
@dataclass
class TeamSetup:
    names: List[str]
    pids: List[int]
    F: np.ndarray                 # (n, k, 48) coverage from the rotation draw (before garbage time)
    fouls: np.ndarray             # (n, k)
    base: np.ndarray              # (k,) planned minutes
    avail: np.ndarray             # (n, k) not scratched / fouled out at the end
    w_fg2: np.ndarray; w_fg3: np.ndarray; w_ft: np.ndarray; w_tov: np.ndarray; w_oreb: np.ndarray; w_dreb: np.ndarray
    w_ast: np.ndarray; w_stl: np.ndarray; w_blk: np.ndarray                                    # (k,) per-minute rates: the multinomial weights
    pct2: np.ndarray; pct3: np.ndarray; pctft: np.ndarray                                         # (k,)
    pie: Dict[str, float]         # per possession: fg2a, fg3a, fta, tov; shares: oreb_share, ast_share, p_stl, p_blk, p_dreb
    factor: float                 # the reconciliation factor on attempts
    exp_points: float             # the roster's expected points before reconciliation
    target_points: Optional[float]
    side: Optional[object] = None  # gamesim.stints.Side when the rotation is drawn stint by stint: F is filled as the game is played


def _grid_from(players: Sequence[PlayerIn]) -> pd.DataFrame:
    """The team's grid: the stored rows; a player without a row gets a flat row of his minutes share (the fill normalises)."""
    rows = {}
    for p in players:
        if p.cells is not None:
            rows[p.name] = [bool(x) for x in p.cells]
        else:
            share = min(1.0, p.minutes / MINUTES)
            rows[p.name] = [share > 0.5] * MINUTES if share > 0.5 else [False] * MINUTES
    return pd.DataFrame(rows, index=list(range(MINUTES))).T


def setup_team(players: Sequence[PlayerIn], opp_players: Sequence[PlayerIn], n: int, rng: np.random.Generator, P: float, target_points: Optional[float],
               prof_state: pd.DataFrame, profiles: PR.ShootingProfiles, foul_state: pd.DataFrame, foul_rates: RO.FoulRates, groups: Dict[str, str], teams: dict,
               stints=None, expected_margin: float = 0.0, params: Optional[dict] = None, opp_target: Optional[float] = None) -> TeamSetup:
    players = [p for p in players if p.minutes > 0 or p.cells or p.fringe_p > 0]
    names = [p.name for p in players]; k = len(names)
    if stints is not None:
        return _setup_stints(players, opp_players, n, rng, P, target_points, prof_state, profiles, foul_state, foul_rates, teams, stints, expected_margin, params or {}, opp_target)
    return _finish_setup(players, opp_players, P, target_points, prof_state, profiles, teams, *_plan_coverage(players, n, rng, foul_state, foul_rates, groups), opp_target=opp_target)


def _plan_coverage(players, n, rng, foul_state, foul_rates, groups):
    """The mapped grid's draw: coverage (n, k, 48), fouls, who is available at the end."""
    names = [p.name for p in players]
    grid = _grid_from(players)
    spreads = {p.name: RO.spread_for(p.boundary_sd, p.minutes, p.minutes_sd, grid.loc[p.name].values if p.name in grid.index else None) for p in players}
    rates = {p.name: foul_rates.rate(foul_state, p.name, p.minutes) for p in players}
    from ivan.sports.nba.projection import cuts as CUTS
    ct = CUTS.load_table()
    d = RO.draw(grid, spreads, n, rng, np.zeros((n, MINUTES)), np.zeros(n, dtype=int), p_out={p.name: p.p_out for p in players if p.p_out},
                foul_rate=rates, groups=groups, garbage=False,
                p_cut={p.name: p.p_cut for p in players if p.p_cut > 0},
                dnp_share={p.name: CUTS.dnp_share(ct, p.minutes, None) for p in players if p.p_cut > 0}, token_minutes=CUTS.token_minutes(ct),
                fringe={p.name: (p.fringe_p, p.fringe_minutes, max(2.0, 0.6 * p.fringe_minutes)) for p in players if p.fringe_p > 0 and p.minutes <= 0})
    order = [d["names"].index(nm) for nm in names]
    F = d["onfloor"][:, order, :]; fouls = d["fouls"][:, order]
    avail = ~d["fouled_out"][:, order] & (F.sum(axis=2) > 0)
    return F, fouls, avail, None


def _setup_stints(players, opp_players, n, rng, P, target_points, prof_state, profiles, foul_state, foul_rates, teams, stints, expected_margin, params, opp_target=None) -> TeamSetup:
    """The stint draw: the coverage is filled minute by minute inside draw_game (the substitutions read the score); the setup carries the side that draws it."""
    from ivan.sports.nba.projection import cuts as CUTS
    ct = CUTS.load_table()
    side = stints.side(players[0].team if players else "", players, n, rng, expected_margin, float(params.get("real_sd_margin", 13.0)),
                       {p.name: foul_rates.rate(foul_state, p.name, p.minutes) for p in players},
                       dnp_share={p.name: CUTS.dnp_share(ct, p.minutes, None) for p in players if p.p_cut > 0}, cuts=bool(params.get("stint_cuts", False)), pool=bool(params.get("rotation_pool", False)), pool_scale=float(params.get("rotation_pool_scale", 1.0)),
                       states=bool(params.get("minutes_states", False)), minute_cap=params.get("minute_cap"))
    k = len(players)
    return _finish_setup(players, opp_players, P, target_points, prof_state, profiles, teams, np.zeros((n, k, MINUTES)), np.zeros((n, k), dtype=int), side.avail.copy(), side, opp_target=opp_target)


def _finish_setup(players, opp_players, P, target_points, prof_state, profiles, teams, F, fouls, avail, side, opp_target=None) -> TeamSetup:
    names = [p.name for p in players]
    base = np.array([p.minutes for p in players], dtype=float)
    # each player's attempts and percentages, scaled to the pool's points and threes
    prof = [PR.fit_to_rates(profiles.profile(prof_state, p.name), p.rates.get("points"), p.rates.get("fg3m")) for p in players]
    w_fg3 = np.array([q["fg3a_pm"] for q in prof]); w_fg2 = np.array([q["fga_pm"] - q["fg3a_pm"] for q in prof]); w_ft = np.array([q["fta_pm"] for q in prof])
    pct2 = np.array([q["fg2_pct"] for q in prof]); pct3 = np.array([q["fg3_pct"] for q in prof]); pctft = np.array([q["ft_pct"] for q in prof])
    ofrac = np.array([q["oreb_frac"] for q in prof])
    r = lambda key: np.array([p.rates.get(key, 0.0) for p in players], dtype=float)            # noqa: E731
    w_tov, w_reb, w_ast, w_stl, w_blk = r("turnovers"), r("rebounds"), r("assists"), r("steals"), r("blocks")
    w_oreb = w_reb * ofrac; w_dreb = w_reb * (1.0 - ofrac)
    mins = base
    exp = lambda w: float((w * mins).sum())                                                      # noqa: E731
    exp_points = float(((w_fg2 * pct2 * 2.0 + w_fg3 * pct3 * 3.0 + w_ft * pctft) * mins).sum())
    factor = float(np.clip(target_points / exp_points, FACTOR_LO, FACTOR_HI)) if target_points and exp_points > 0 else 1.0
    # the opponent's expected events, for the coupling shares
    oprof = [PR.fit_to_rates(profiles.profile(prof_state, p.name), p.rates.get("points"), p.rates.get("fg3m")) for p in opp_players if p.minutes > 0]
    omins = np.array([p.minutes for p in opp_players if p.minutes > 0], dtype=float)
    o_fga = float(sum(q["fga_pm"] * m for q, m in zip(oprof, omins))); o_fgm = float(sum(((q["fga_pm"] - q["fg3a_pm"]) * q["fg2_pct"] + q["fg3a_pm"] * q["fg3_pct"]) * m for q, m in zip(oprof, omins)))
    o_tov = float(sum(p.rates.get("turnovers", 0.0) * p.minutes for p in opp_players if p.minutes > 0))
    # the misses the opponent leaves for this defence, as its own offence will draw them (its attempts scaled to its points, less its
    # own offensive rebounds): what this team's defensive rebounds are a share of
    live = teams.get("ft_miss_live", 0.5)
    o_points = float(sum(((q["fga_pm"] - q["fg3a_pm"]) * q["fg2_pct"] * 2.0 + q["fg3a_pm"] * q["fg3_pct"] * 3.0 + q["fta_pm"] * q["ft_pct"]) * m for q, m in zip(oprof, omins)))
    o_factor = float(np.clip(opp_target / o_points, FACTOR_LO, FACTOR_HI)) if opp_target and o_points > 0 else 1.0
    o_miss = ((o_fga - o_fgm) + live * float(sum(q["fta_pm"] * (1 - q["ft_pct"]) * m for q, m in zip(oprof, omins)))) * o_factor
    o_oreb = float(sum(p.rates.get("rebounds", 0.0) * q["oreb_frac"] * m for p, q, m in zip([p for p in opp_players if p.minutes > 0], oprof, omins)))
    handed = o_miss - min(o_oreb, 0.6 * o_miss)
    own_miss = exp(w_fg2 * (1 - pct2) + w_fg3 * (1 - pct3)) * factor + exp(w_ft * (1 - pctft)) * factor * teams.get("ft_miss_live", 0.5)
    own_fgm = exp(w_fg2 * pct2 + w_fg3 * pct3) * factor
    pie = dict(fg2a=exp(w_fg2) * factor / P, fg3a=exp(w_fg3) * factor / P, fta=exp(w_ft) * factor / P, tov=exp(w_tov) / P,
               oreb_share=float(np.clip(exp(w_oreb) / own_miss, 0.05, 0.6)) if own_miss > 0 else teams["oreb_share"],
               ast_share=float(np.clip(exp(w_ast) / own_fgm, 0.3, 0.85)) if own_fgm > 0 else teams["ast_share"],
               p_stl=float(np.clip(exp(w_stl) / o_tov, 0.2, 0.9)) if o_tov > 0 else teams["p_stl"],
               p_blk=float(np.clip(exp(w_blk) / max(o_fga - o_fgm, 1e-6), 0.02, 0.3)) if o_fga > 0 else teams["p_blk"],
               p_dreb=float(np.clip(exp(w_dreb) / handed, P_DREB_LO, P_DREB_HI)) if handed > 0 else teams.get("p_dreb", LEAGUE_DEFAULTS["p_dreb"]))
    return TeamSetup(names=names, pids=[p.pid for p in players], F=F, fouls=fouls, base=base, avail=avail, w_fg2=w_fg2, w_fg3=w_fg3, w_ft=w_ft, w_tov=w_tov,
                     w_oreb=w_oreb, w_dreb=w_dreb, w_ast=w_ast, w_stl=w_stl, w_blk=w_blk, pct2=pct2, pct3=pct3, pctft=pctft, pie=pie, factor=factor,
                     exp_points=exp_points, target_points=target_points, side=side)


# ----------------------------------------------------------------------------- the minute loop
def _split(rng: np.random.Generator, count: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(n,) counts over (n, k) weights -> (n, k) multinomial draws; a world with no weight spreads evenly."""
    n, k = weights.shape
    w = np.clip(weights, 0.0, None)
    tot = w.sum(axis=1, keepdims=True)
    p = np.where(tot > 0, w / np.maximum(tot, 1e-12), 1.0 / k)
    p = p / p.sum(axis=1, keepdims=True)
    out = np.zeros((n, k), dtype=np.int64)
    has = count > 0
    if has.any():
        out[has] = rng.multinomial(count[has].astype(np.int64), p[has])
    return out


class _Acc:
    def __init__(self, n: int, k: int):
        self.fg2a = np.zeros((n, k), np.int64); self.fg3a = np.zeros((n, k), np.int64); self.fta = np.zeros((n, k), np.int64)
        self.fg2m = np.zeros((n, k), np.int64); self.fg3m = np.zeros((n, k), np.int64); self.ftm = np.zeros((n, k), np.int64)
        self.oreb = np.zeros((n, k), np.int64); self.dreb = np.zeros((n, k), np.int64); self.ast = np.zeros((n, k), np.int64)
        self.stl = np.zeros((n, k), np.int64); self.blk = np.zeros((n, k), np.int64); self.tov = np.zeros((n, k), np.int64)
        self.minutes = np.zeros((n, k))
        self.carry = np.random.default_rng(n).random(n)          # the endings' running fraction, started at random so the minutes do not all round the same way

    def pts(self) -> np.ndarray:
        return 2 * self.fg2m + 3 * self.fg3m + self.ftm


def _minute(rng, N: np.ndarray, cov: np.ndarray, T: TeamSetup, acc: _Acc, teams: dict, make_factor: Optional[np.ndarray] = None) -> dict:
    """
    One team's offence for one minute: N (n,) expected possessions, cov (n, k) coverage, make_factor (n,) the night's and the
    lead's pull on the make percentages. Every possession ends once: the minute's endings are the possessions times the
    team's endings per possession, carried as a running fraction so the count has no noise beyond the clock's (error
    diffusion: the minute gets the whole endings the cumulative expectation has crossed), split into two-point attempts,
    three-point attempts, free-throw trips and turnovers by the pie (multinomial), then among the five on the floor by their
    rates times coverage; makes are binomial at each player's percentage. Returns what the defence needs.
    """
    kinds = np.array([T.pie["fg2a"], T.pie["fg3a"], T.pie["fta"] / 2.0, T.pie["tov"]])
    acc.carry += N * kinds.sum()
    endings = np.floor(acc.carry).astype(np.int64)
    acc.carry -= endings
    by_kind = rng.multinomial(endings, kinds / kinds.sum())                       # (n, 4)
    fg2a = _split(rng, by_kind[:, 0], T.w_fg2[None, :] * cov)
    fg3a = _split(rng, by_kind[:, 1], T.w_fg3[None, :] * cov)
    fta = 2 * _split(rng, by_kind[:, 2], T.w_ft[None, :] * cov)
    tov = _split(rng, by_kind[:, 3], T.w_tov[None, :] * cov)
    f = np.ones(len(N)) if make_factor is None else make_factor
    p2 = np.clip(T.pct2[None, :] * f[:, None], 0.0, 1.0); p3 = np.clip(T.pct3[None, :] * f[:, None], 0.0, 1.0)
    fg2m = rng.binomial(fg2a, p2); fg3m = rng.binomial(fg3a, p3); ftm = rng.binomial(fta, T.pctft[None, :])
    acc.fg2a += fg2a; acc.fg3a += fg3a; acc.fta += fta; acc.tov += tov; acc.fg2m += fg2m; acc.fg3m += fg3m; acc.ftm += ftm
    acc.minutes += cov
    fgm = (fg2m + fg3m).sum(axis=1); fg_miss = (fg2a + fg3a).sum(axis=1) - fgm
    ft_miss_live = rng.binomial((fta - ftm).sum(axis=1), teams.get("ft_miss_live", 0.5))
    ast = _split(rng, rng.binomial(fgm, T.pie["ast_share"]), T.w_ast[None, :] * cov)
    acc.ast += ast
    return dict(fg_miss=fg_miss, miss=fg_miss + ft_miss_live, tov=tov.sum(axis=1), pts=(2 * fg2m + 3 * fg3m + ftm).sum(axis=1))


def _defence(rng, off: dict, T_off: TeamSetup, cov_off: np.ndarray, acc_off: _Acc, T_def: TeamSetup, cov_def: np.ndarray, acc_def: _Acc) -> None:
    """The offence's misses and turnovers land on both sides: offensive rebounds and the defence's rebounds, steals and blocks. A
    miss the offence does not rebound is a defender's at the defence's share (pie p_dreb); the rest are nobody's (team rebounds)."""
    oreb = rng.binomial(off["miss"], T_off.pie["oreb_share"])
    acc_off.oreb += _split(rng, oreb, T_off.w_oreb[None, :] * cov_off)
    acc_def.dreb += _split(rng, rng.binomial(off["miss"] - oreb, T_def.pie["p_dreb"]), T_def.w_dreb[None, :] * cov_def)
    acc_def.stl += _split(rng, rng.binomial(off["tov"], T_def.pie["p_stl"]), T_def.w_stl[None, :] * cov_def)
    acc_def.blk += _split(rng, rng.binomial(off["fg_miss"], T_def.pie["p_blk"]), T_def.w_blk[None, :] * cov_def)


PROP_STATS = ("points", "fg3m", "rebounds", "assists", "steals", "blocks")     # the stats a prop can hold (PlayerIn.targets keys)
PROP_ROUNDS, PROP_WORLDS, PROP_STEP = 5, 300, 0.9                              # the solve: pilot games, their worlds, the damping of each step
PROP_MULT_LO, PROP_MULT_HI = 0.2, 5.0
# what players without a prop of a stat really produce against what their own rates and minutes draw (34 slates, 2026-11-24:
# a man without a points prop does not play 19% of nights and plays 12.6 minutes against a pin of 15.7)
PROP_REST_LEVEL = {"points": 0.76, "rebounds": 0.83, "assists": 0.78, "fg3m": 0.81, "steals": 0.86, "blocks": 0.91}
PROP_COVER_LO, PROP_COVER_HI = 0.5, 0.8                                        # the share of a team's planned minutes with a points prop: under LO the rest keep their own rates, from HI they are at PROP_REST_LEVEL
PROP_REST_FLOOR = 0.5                                                          # how far under their own the rest give way when the props add up to more than the line
PROP_TEAM_PIE = {"rebounds": ("oreb_share", "p_dreb"), "assists": ("ast_share",), "steals": ("p_stl",), "blocks": ("p_blk",)}   # the team's own total of a stat


def _drawn_means(setup: "TeamSetup", acc: "_Acc") -> Dict[str, np.ndarray]:
    return dict(points=acc.pts().mean(axis=0), fg3m=acc.fg3m.mean(axis=0), rebounds=(acc.oreb + acc.dreb).mean(axis=0), assists=acc.ast.mean(axis=0),
                steals=acc.stl.mean(axis=0), blocks=acc.blk.mean(axis=0))


def _played_share(acc: "_Acc") -> np.ndarray:
    """(k,) the share of the worlds each player got on the floor in."""
    return (np.asarray(acc.minutes) > 0).mean(axis=0)


def _apply_mult(s: "TeamSetup", m: dict) -> None:
    """The solve's multipliers on a fresh setup: each player's share of his team's shots, rebounds, assists, steals and blocks, and the team's own totals."""
    rest = m.get("rest") or {}; team = m.get("team") or {}
    a = lambda key: np.array([m[key].get(nm, rest.get(key, 1.0)) for nm in s.names], dtype=float)      # noqa: E731 - a man without a prop of the stat: the rest's factor
    pts = a("points")
    s.w_fg2 = s.w_fg2 * pts; s.w_ft = s.w_ft * pts; s.w_fg3 = s.w_fg3 * pts * a("fg3m")
    reb = a("rebounds"); s.w_oreb = s.w_oreb * reb; s.w_dreb = s.w_dreb * reb
    s.w_ast = s.w_ast * a("assists"); s.w_stl = s.w_stl * a("steals"); s.w_blk = s.w_blk * a("blocks")
    for k in ("fg2a", "fg3a", "fta"):
        s.pie[k] = s.pie[k] * float(team.get("points", 1.0))
    for stat, keys in PROP_TEAM_PIE.items():
        for k in keys:
            s.pie[k] = float(np.clip(s.pie[k] * float(team.get(stat, 1.0)), 0.0, 0.97))


def solve_targets(game: GameIn, params: dict, teams: dict, prof_state, profiles, foul_state, foul_rates, groups, stints=None) -> Optional[dict]:
    """
    The props as what the game must produce (config gamesim.prop_targets). The game is played PROP_ROUNDS times on
    PROP_WORLDS pilot worlds (one seed) and after each, per team and stat:

      a priced player's weight in the split of his team's shots (rebounds, assists, steals, blocks) moves by target /
      drawn, so his drawn mean is his target (PlayerIn.targets: what his prop says he will do) whatever his minutes;
      the players without a prop of the stat are held, as a group, at PROP_REST_LEVEL of what their own rates and
      minutes drew before the solve (what unpriced players really produce against their rates: they sit out one night
      in five), keeping their rates among themselves; on a team the books have priced less than PROP_COVER_HI of (by
      planned minutes) the discount fades, to none at PROP_COVER_LO: its props are not all posted yet;
      the team's own total of the stat (its attempts for points; its rebound, assist, steal and block shares) moves so
      it is the sum of the two.

    Points are never over the line: the targets are what priced players really do, short nights included, so with the
    rest they add up to less than the line (the points a short night loses go to men outside the pool), and the team is
    not pushed up to it. When they add up to more, the team is the line, the rest give way down to PROP_REST_FLOOR of
    their own, and past that the priced land under their targets in proportion. A team with no priced player is left
    as without the solve. Threes have no team total of their own (they are a share of the attempts). The split is among
    the five on the floor with the minute's volume fixed, so a set of targets that asks five men who are always on
    together for more than their minutes hold cannot be met: they land as near as the multipliers' bounds allow.
    Returns team -> {stat: {name: multiplier}, "rest": {stat: factor}, "team": {stat: factor}, "got": the last pilot's
    drawn means, "own": the rest's drawn totals before the solve}, or None when no player of the game has a target.
    """
    tg = {t: {p.name: p.targets for p in game.players.get(t, []) if p.targets} for t in (game.home, game.away)}
    if not any(tg.values()):
        return None
    mult = {t: {**{s: {} for s in PROP_STATS}, "team": {}, "rest": {s: 1.0 for s in PROP_STATS}, "own": {}} for t in tg}
    seed = int(params.get("prop_seed", 20261124))
    level = {**PROP_REST_LEVEL, **(params.get("prop_rest_level") or {})}
    floor = float(params.get("prop_rest_floor", PROP_REST_FLOOR))
    step = lambda want, got: float(np.clip(want / max(got, 1e-9), 0.5, 2.0)) ** PROP_STEP      # noqa: E731
    played = str(params.get("level_basis", "all")) == "played"
    for r in range(PROP_ROUNDS):
        d = _draw_game(game, PROP_WORLDS, np.random.default_rng(seed), params, teams, prof_state, profiles, foul_state, foul_rates, groups, None, stints, mult)
        for t in tg:
            if not tg[t]:
                continue
            s = d["setups"][t]; got = _drawn_means(s, d["accs"][t]); idx = {nm: j for j, nm in enumerate(s.names)}
            mult[t]["got"] = {st: {nm: float(got[st][j]) for nm, j in idx.items()} for st in PROP_STATS}
            # the share of the worlds each man plays in: with the targets read as what he does WHEN HE PLAYS (level_basis played), his
            # mean over every world is wanted at target x that share, so the worlds he sits take their part off his mean and the
            # worlds he plays hold the prop; under "all" the target is the mean over every world whatever the share
            share = _played_share(d["accs"][t]) if played else np.ones(len(s.names))
            mult[t]["played"] = {nm: float(share[j]) for nm, j in idx.items()}
            # how much of the team the books have priced (the share of its planned minutes with a points prop): the rest are held at
            # PROP_REST_LEVEL only when most of it is, since a man without a prop on a team whose props are half posted is not a fringe man
            pj = [idx[nm] for nm, want in tg[t].items() if nm in idx and want.get("points")]
            cover = float(s.base[pj].sum() / max(float(s.base.sum()), 1e-9))
            ramp = float(np.clip((cover - PROP_COVER_LO) / (PROP_COVER_HI - PROP_COVER_LO), 0.0, 1.0))
            mult[t]["cover"] = cover
            for st in PROP_STATS:
                priced = [(idx[nm], float(want[st]) * float(share[idx[nm]])) for nm, want in tg[t].items() if nm in idx and want.get(st) and want[st] > 0]
                if not priced:
                    continue
                js = [j for j, _ in priced]
                total = float(got[st].sum()); rest_got = total - float(got[st][js].sum())
                if r == 0:                                    # the rest before the solve; its shots without the flat factor to the line
                    mult[t]["own"][st] = rest_got / (float(s.factor) if st in ("points", "fg3m") and s.factor else 1.0)
                own = mult[t]["own"][st]
                sum_t = sum(w for _, w in priced); rest_want = (1.0 - (1.0 - level.get(st, 1.0)) * ramp) * own; scale = 1.0
                if st == "points" and s.target_points and sum_t + rest_want > float(s.target_points):
                    rest_want = max(floor * own, float(s.target_points) - sum_t)
                    scale = max(0.1, float(s.target_points) - rest_want) / sum_t
                for j, w in priced:
                    if got[st][j] > 1e-6:
                        nm = s.names[j]
                        mult[t][st][nm] = float(np.clip(mult[t][st].get(nm, 1.0) * step(w * scale, got[st][j]), PROP_MULT_LO, PROP_MULT_HI))
                if rest_got > 1e-6 and rest_want > 0:
                    mult[t]["rest"][st] = float(np.clip(mult[t]["rest"][st] * step(rest_want, rest_got), PROP_MULT_LO, PROP_MULT_HI))
                if (st == "points" or st in PROP_TEAM_PIE) and total > 1e-6:
                    mult[t]["team"][st] = float(np.clip(mult[t]["team"].get(st, 1.0) * step(sum_t * scale + rest_want, total), 0.5, 1.5))
    return mult


def draw_game(game: GameIn, n: int, rng: np.random.Generator, params: dict, teams: dict, prof_state: pd.DataFrame, profiles: PR.ShootingProfiles,
              foul_state: pd.DataFrame, foul_rates: RO.FoulRates, groups: Dict[str, str], state: Optional[dict] = None, stints=None) -> dict:
    """One game, n worlds. With params["prop_targets"], the priced players' props are solved for first (`solve_targets`)."""
    mult = solve_targets(game, params, teams, prof_state, profiles, foul_state, foul_rates, groups, stints) if params.get("prop_targets") else None
    d = _draw_game(game, n, rng, params, teams, prof_state, profiles, foul_state, foul_rates, groups, state, stints, mult)
    d["prop_mult"] = mult
    return d


def _draw_game(game: GameIn, n: int, rng: np.random.Generator, params: dict, teams: dict, prof_state: pd.DataFrame, profiles: PR.ShootingProfiles,
               foul_state: pd.DataFrame, foul_rates: RO.FoulRates, groups: Dict[str, str], state: Optional[dict] = None, stints=None, mult: Optional[dict] = None) -> dict:
    """One game, n worlds. Returns per team the TeamSetup and accumulators, plus the game's margin, totals, possessions, overtime, garbage onsets."""
    P = SC.expected_possessions(game.pace_home, game.pace_away, params)
    if game.total is not None and game.spread_home is not None:
        e_h, e_a = SC.efficiencies(game.total, game.spread_home, P)
        targets = {game.home: e_h * P, game.away: e_a * P}
    else:
        targets = {game.home: None, game.away: None}
        e_h = e_a = 1.13
    script = SC.draw(n, P, e_h, e_a, params, rng)
    poss_min = np.repeat(script["poss"], SEG_MIN, axis=1) / SEG_MIN                      # (n, 48) expected possessions per minute
    home_players = game.players.get(game.home, []); away_players = game.players.get(game.away, [])
    exp_home = -float(game.spread_home) if game.spread_home is not None else 0.0          # the home side's expected margin, for steering the stint draw
    setups = {game.home: setup_team(home_players, away_players, n, rng, P, targets[game.home], prof_state, profiles, foul_state, foul_rates, groups, teams, stints, exp_home, params,
                                    opp_target=targets[game.away]),
              game.away: setup_team(away_players, home_players, n, rng, P, targets[game.away], prof_state, profiles, foul_state, foul_rates, groups, teams, stints, -exp_home, params,
                                    opp_target=targets[game.home])}
    if mult:
        for t, s in setups.items():
            if t in mult:
                _apply_mult(s, mult[t])
    accs ={t: _Acc(n, len(s.names)) for t, s in setups.items()}
    cov_plan = {t: s.F for t, s in setups.items()}
    garbage = {t: None for t in setups}                 # team -> (n, k, 48) coverage once the closers are pulled, or None
    in_garbage = np.zeros(n, dtype=bool); garbage_at = np.full(n, -1)
    margin = np.zeros(n)                                 # home minus away
    teams_order = [game.home, game.away]
    # the script's night: a fast night is a proportionally less efficient one (lambda on the pace deviation), and the lead pulls
    # the efficiencies back (kappa points per possession per point of lead), both as factors on the make percentages
    # the World's own game-level knobs (world_* in script.json, calibrated on the World by `gamesim.py calibrate-world`; the
    # script's standalone values otherwise): the pace coupling, the lead pull-back and each team's pull toward its own
    # expected scoring (gamma: real team points vary less than independent possessions say), all as factors on the makes
    lam = float(params.get("world_lambda", params.get("lambda_pace", 0.0))); kappa = float(params.get("world_kappa", params.get("kappa", 0.0)))
    gamma = float(params.get("world_gamma", 0.0))
    zp = np.log(np.maximum(script["pace"], 1e-6) / P) + 0.5 * float(params.get("sigma_pace", 0.0)) ** 2
    night = 1.0 - lam * zp
    e_of = {game.home: e_h, game.away: e_a}
    pts_so_far = {t: np.zeros(n) for t in teams_order}; poss_so_far = np.zeros(n)
    for m in range(MINUTES):
        covs = {}
        for t in teams_order:
            s = setups[t]
            if s.side is not None:                       # the stint draw: this minute's substitutions read the score so far
                s.F[:, :, m] = s.side.minute(m, margin if t == game.home else -margin)
            c = cov_plan[t][:, :, m].copy()
            if in_garbage.any() and garbage[t] is not None:
                c[in_garbage] = garbage[t][in_garbage, :, m]
            covs[t] = c
        lead = {game.home: margin, game.away: -margin}
        factors = {}
        for t in teams_order:
            own_dev = (pts_so_far[t] - poss_so_far * e_of[t]) / P                   # the team's points over its own expectation so far, per expected possession
            factors[t] = np.clip(night * (1.0 - kappa * lead[t] / max(e_of[t], 1e-6)) * (1.0 - gamma * own_dev), 0.6, 1.4)
        offs = {t: _minute(rng, poss_min[:, m], covs[t], setups[t], accs[t], teams, factors[t]) for t in teams_order}
        for t in teams_order:
            pts_so_far[t] += offs[t]["pts"]
        poss_so_far += poss_min[:, m]
        for t, o in zip(teams_order, [game.away, game.home]):
            _defence(rng, offs[t], setups[t], covs[t], accs[t], setups[o], covs[o], accs[o])
        margin += offs[game.home]["pts"] - offs[game.away]["pts"]
        # garbage time off the emergent score: pull while the lead beats the threshold, return when it falls back
        if stints is None and params.get("garbage", True) and m + 1 >= RO.GARBAGE_FROM and m + 1 < MINUTES:   # the stint draw pulls its own closers (game state)
            left = (MINUTES - (m + 1)) * 60.0
            thr = RO.garbage_threshold(left)
            enter = (~in_garbage) & (np.abs(margin) >= thr)
            leave = in_garbage & (np.abs(margin) < RO.REENTRY * thr)
            if enter.any():
                for t in teams_order:
                    if garbage[t] is None:
                        garbage[t] = setups[t].F.copy()
                    _pull_closers(garbage[t], np.flatnonzero(enter), m + 1, setups[t])
                garbage_at[enter & (garbage_at < 0)] = m + 1
                in_garbage |= enter
            if leave.any():
                in_garbage &= ~leave
    for s in setups.values():
        if s.side is not None:
            s.fouls = s.side.stepper.fouls; s.avail = s.side.avail & (s.fouls < 6)
    # the endgame tie bump and overtime
    q_tie = float(params.get("world_q_tie", params.get("q_tie", 0.0)))
    if q_tie > 0:
        close = (np.abs(margin) <= SC.TIE_WINDOW) & (margin != 0) & (rng.random(n) < q_tie)
        if close.any():
            # the trailing side scores the difference: the points go to its five on the floor at the buzzer
            for sign, t in ((1, game.away), (-1, game.home)):
                w = close & (np.sign(margin) == sign)
                if w.any():
                    acc = accs[t]; cov = cov_plan[t][:, :, MINUTES - 1]
                    extra = np.abs(margin).astype(np.int64) * w
                    acc.fg2m += _split(rng, extra // 2, setups[t].w_fg2[None, :] * cov); acc.ftm += _split(rng, extra % 2, setups[t].w_ft[None, :] * cov)
            margin[close] = 0.0
    overtime = np.zeros(n, dtype=int)
    tied = margin == 0
    guard = 0
    while tied.any() and guard < 3:
        idx = np.flatnonzero(tied)
        for _ in range(OT_MIN):
            covs = {t: cov_plan[t][:, :, MINUTES - 1] * tied[:, None] for t in teams_order}
            N = script["pace"] / MINUTES * tied
            offs = {t: _minute(rng, N, covs[t], setups[t], accs[t], teams) for t in teams_order}
            for t, o in zip(teams_order, [game.away, game.home]):
                _defence(rng, offs[t], setups[t], covs[t], accs[t], setups[o], covs[o], accs[o])
            margin += offs[game.home]["pts"] - offs[game.away]["pts"]
        overtime[idx] += 1
        tied = margin == 0; guard += 1
    pts = {t: accs[t].pts().sum(axis=1) for t in teams_order}
    return dict(game=game, setups=setups, accs=accs, margin=margin, total=pts[game.home] + pts[game.away], points=pts, poss=script["poss"].sum(axis=1),
                overtime=overtime, garbage_at=garbage_at, P=P)


def _pull_closers(Fg: np.ndarray, worlds: np.ndarray, m0: int, s: TeamSetup) -> None:
    """The garbage coverage from m0 for these worlds: the five with the most planned minutes out as far as the bench can fill, the end of the bench in."""
    k = len(s.names)
    closers = np.argsort(-s.base)[:RO.ON_COURT].tolist()
    bench = [j for j in np.argsort(s.base) if j not in closers][:RO.ON_COURT]
    if not bench:
        return
    for w in worlds:
        takers = [j for j in bench if s.avail[w, j]]
        if not takers:
            continue
        room = np.clip(1.0 - Fg[w, takers, m0:], 0.0, 1.0); tot = room.sum(axis=0)
        on_closers = Fg[w, closers, m0:]
        pull = np.minimum(on_closers.sum(axis=0), tot)
        share = np.where(on_closers.sum(axis=0) > 0, pull / np.maximum(on_closers.sum(axis=0), 1e-9), 0.0)
        Fg[w][np.ix_(closers, np.arange(m0, MINUTES))] = on_closers * (1.0 - share[None, :])
        Fg[w][np.ix_(takers, np.arange(m0, MINUTES))] += np.where(tot > 0, room / np.maximum(tot, 1e-9), 0.0) * pull[None, :]


# ----------------------------------------------------------------------------- the World
@dataclass
class World:
    n: int
    seed: Optional[int]
    names: List[str]
    pids: List[int]
    team_of: List[str]
    stats: Dict[str, np.ndarray]              # stat -> (n, players): pts, fg3m, reb, ast, stl, blk, tov, minutes, fouls, fga, fta
    fpts: np.ndarray                          # (n, players)
    games: List[dict]                         # per game: home, away, P, margin, total, poss, overtime, garbage_at, factors, targets
    drawn_at: datetime

    @classmethod
    def draw(cls, session: Session, n: int = 1000, seed: Optional[int] = None, as_of: Optional[date] = None, games: Optional[List[GameIn]] = None,
             params: Optional[dict] = None, teams: Optional[dict] = None, log=None, ctx: Optional[WorldContext] = None) -> "World":
        """
        Draw the slate. `games` (slate_inputs) may be given (the as-of runner builds them from a tip record); `as_of` cuts the
        shooting profiles and foul rates at a date (default: everything on file); `ctx` (WorldContext) skips building them.
        """
        rng = np.random.default_rng(seed)
        ctx = ctx or WorldContext.build(session, as_of=as_of, params=params, teams=teams)
        games = games if games is not None else slate_inputs(session, ctx.teams)
        names: List[str] = []; pids: List[int] = []; team_of: List[str] = []
        cols = {s: [] for s in ("pts", "fg3m", "reb", "ast", "stl", "blk", "tov", "minutes", "fouls", "fga", "fta")}
        out_games = []
        for g in games:
            d = ctx.draw_game(g, n, rng)
            for t in (g.home, g.away):
                s, a = d["setups"][t], d["accs"][t]
                names += s.names; pids += s.pids; team_of += [t] * len(s.names)
                cols["pts"].append(a.pts()); cols["fg3m"].append(a.fg3m); cols["reb"].append(a.oreb + a.dreb); cols["ast"].append(a.ast)
                cols["stl"].append(a.stl); cols["blk"].append(a.blk); cols["tov"].append(a.tov); cols["minutes"].append(a.minutes); cols["fouls"].append(s.fouls)
                cols["fga"].append(a.fg2a + a.fg3a); cols["fta"].append(a.fta)
            out_games.append(dict(home=g.home, away=g.away, P=d["P"], spread_home=g.spread_home, total=g.total, margin=d["margin"], total_pts=d["total"],
                                  poss=d["poss"], overtime=d["overtime"], garbage_at=d["garbage_at"],
                                  factor={t: d["setups"][t].factor for t in (g.home, g.away)}, exp_points={t: d["setups"][t].exp_points for t in (g.home, g.away)},
                                  target_points={t: d["setups"][t].target_points for t in (g.home, g.away)}))
            if log:
                log(f"  {g.away} @ {g.home}: P {d['P']:.1f}, factors {d['setups'][g.home].factor:.2f} / {d['setups'][g.away].factor:.2f}, "
                    f"mean total {d['total'].mean():.1f} (line {g.total}), margin {d['margin'].mean():+.1f} (spread {g.spread_home})")
        stats = {s: (np.concatenate(v, axis=1) if v else np.zeros((n, 0))) for s, v in cols.items()}
        fpts = dk_points(stats)
        return cls(n=n, seed=seed, names=names, pids=pids, team_of=team_of, stats=stats, fpts=fpts, games=out_games, drawn_at=datetime.now())

    def to_player_samples(self) -> Dict[int, np.ndarray]:
        """{player id: fantasy points (n,)}: the shape gamesim.draw.generate_player_samples returns."""
        return {int(pid): self.fpts[:, j].astype(float) for j, pid in enumerate(self.pids)}

    def frame(self) -> pd.DataFrame:
        """Per player: team, mean and sd of fantasy points and of each stat."""
        rows = []
        for j, nm in enumerate(self.names):
            rec = dict(player=nm, pid=self.pids[j], team=self.team_of[j], fpts_mean=float(self.fpts[:, j].mean()), fpts_std=float(self.fpts[:, j].std()))
            for s, arr in self.stats.items():
                rec[s] = float(arr[:, j].mean())
            rows.append(rec)
        return pd.DataFrame(rows)


def moments(w: "World") -> dict:
    """The World's game-level moments over its games: sd of the total around the line, of the margin around the spread, of a team's points, the overtime rate."""
    lined = [g for g in w.games if g["total"] is not None and g["spread_home"] is not None]
    if not lined:
        return {}
    tot = np.concatenate([g["total_pts"] - g["total"] for g in lined]); mar = np.concatenate([g["margin"] + g["spread_home"] for g in lined])
    team = np.concatenate([(g["total_pts"] + g["margin"]) / 2 - (g["total"] - g["spread_home"]) / 2 for g in lined] + [(g["total_pts"] - g["margin"]) / 2 - (g["total"] + g["spread_home"]) / 2 for g in lined])
    return dict(sd_total=float(tot.std()), sd_margin=float(mar.std()), sd_team=float(team.std()), p_ot=float(np.mean([(g["overtime"] > 0).mean() for g in lined])),
                bias_total=float(tot.mean()), bias_margin=float(mar.mean()), garbage=float(np.mean([(g["garbage_at"] >= 0).mean() for g in lined])))


def calibrate(session: Session, games: List[GameIn], params: dict, real: dict, n: int = 400, rounds: int = 2, log=print) -> dict:
    """
    The World's four game-level knobs against four real moments (script.json's real_sd_total / real_sd_margin / p_ot, and the
    real team sd implied by them: var_team = (var_total + var_margin) / 4): gamma from the team sd, kappa from the margin sd,
    lambda from the total sd, q_tie from the overtime rate, by coordinate search on the World itself (a slate's games, n worlds).
    Returns the params with world_gamma, world_kappa, world_lambda, world_q_tie set.
    """
    p = dict(params)
    p.setdefault("world_gamma", 0.0); p.setdefault("world_kappa", p.get("kappa", 0.0)); p.setdefault("world_lambda", p.get("lambda_pace", 0.0)); p.setdefault("world_q_tie", p.get("q_tie", 0.0))
    target_team = float(np.sqrt((real["sd_total"] ** 2 + real["sd_margin"] ** 2) / 4.0))
    targets = [("world_gamma", "sd_team", target_team, (0.0, 0.6)), ("world_kappa", "sd_margin", real["sd_margin"], (0.0, 0.012)),
               ("world_lambda", "sd_total", real["sd_total"], (0.0, 2.0)), ("world_q_tie", "p_ot", real["p_ot"], (0.0, 0.6))]

    ctx = WorldContext.build(session, params=p)

    def moment(key, value, which):
        q = dict(p); q[key] = float(value)
        return moments(World.draw(session, n=n, seed=11, games=games, ctx=ctx.with_params(q)))[which]

    for r in range(rounds):
        for key, which, target, (lo, hi) in targets:
            grid = np.linspace(lo, hi, 7)
            vals = [moment(key, g, which) for g in grid]
            # the knob lowers its moment (gamma, kappa, lambda) or raises it (q_tie): take the grid point nearest the target, then refine between its neighbours
            i = int(np.argmin(np.abs(np.asarray(vals) - target)))
            lo2, hi2 = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
            grid2 = np.linspace(lo2, hi2, 5); vals2 = [moment(key, g, which) for g in grid2]
            j = int(np.argmin(np.abs(np.asarray(vals2) - target)))
            p[key] = float(grid2[j])
            log(f"  round {r + 1} {key} = {p[key]:.4f} ({which} {vals2[j]:.2f} vs {target:.2f})")
    return p


def dk_points(stats: Dict[str, np.ndarray]) -> np.ndarray:
    """DraftKings points of every player in every world from the World's stat arrays (scoring.dk_points on the short keys)."""
    return scoring.dk_points({SCORING_KEYS[s]: stats[s] for s in STATS})
