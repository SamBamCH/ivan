# src/ivan/sports/nba/projection/worlds.py
"""
Layer 2 of the projection: the game simulation drawn on the mapping, read back per player.

The mapping (layer 1, projection.engine.project_team through live.LiveSlate: each player's minutes and grid row, his
per-minute rates, his scratch probability) is written to the pool first; the World (ivan.sports.nba.gamesim.world) reads
it from there and draws the game both teams are in, n worlds at once; this module turns that draw into what the pool,
the projection store and the desk hold for every player:

    simulate_game(session, ctx, home, away, n, seed)   GameSim: per team a frame indexed by player (fpts_mean, fpts_std, quantiles:
                                                       101 points of the marginal, minutes_sim, minutes_p10, minutes_p90, sim_<stat> for
                                                       points, rebounds, assists, fg3m, steals, blocks, turnovers), per team the samples
                                                       (names, pids, fpts (n, k) and minutes (n, k) as float32: the optimal-lineup share
                                                       (field.optimal) is solved on them), and the game's draw (the factor on each side's
                                                       attempts, the lines, the drawn total and margin, the overtime rate)
    game_pairs(slate_or_players)                       the slate's games as (team, opponent) pairs from the pool
    game_seed(home, away)                              the draw's seed, from the pair: a game's draw depends only on its inputs
    context(session)                                   the WorldContext (profiles, foul rates, groups) cached per process on the history key
    n_worlds(config=None)                              config projection.n_worlds (default 1000): the one number every path draws at
    apply_fpts_pin(frame, samples, name, value)        a hand fpts pin: the mean becomes the pin, the sd, the quantiles and the samples scale
    level_ratio(name, fpts, minutes, pins, pubs, w)    the factor that puts a player's draws at his level, the level read as his mean over
                                                       every world or over the worlds he plays (config gamesim.level_basis); played_mean
    public_weight(config=None)                         config projection.public_weight: the share of the World's gap to the public projection kept
    blended(mean, pub, weight)                         pub + weight x (mean - pub): the level of a player without a pin
    fpts_levels(session, overrides=None)               (hand fpts pins, public projections) by name; level_of(name, mean, pins, pubs, weight) reads them:
                                                       the one rule for a player's level, applied by ingest._draw_games and gamesim.draw alike

The pool's fpts_mean, fpts_std, fpts_quantiles, minutes_p10 and minutes_p90 are these (live.LiveSlate.write_sim). The
generator draws its own World for the field (gamesim.draw.generate_player_samples): the same inputs, the same distribution,
the same levels (level_of).
"""
from __future__ import annotations

import threading
import zlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ivan.sports.nba.gamesim import world as W

QUANTILES = 101
BLOWOUT = 20.0             # a final margin this wide either way: the share of worlds the card's World line calls 'by 20+'
STAT_COLS = {"pts": "points", "fg3m": "fg3m", "reb": "rebounds", "ast": "assists", "stl": "steals", "blk": "blocks", "tov": "turnovers"}

_CTX: dict = {}
_CTX_LOCK = threading.Lock()


@dataclass
class GameSim:
    home: str
    away: str
    n: int
    seed: int
    frames: Dict[str, pd.DataFrame]              # team -> per player (index player_name)
    samples: Dict[str, dict]                     # team -> {names, pids, fpts (n, k) float32, minutes (n, k) float32}
    game: dict = field(default_factory=dict)     # factor per team, lines, drawn total / margin, p_ot, garbage share

    def teams(self) -> Tuple[str, str]:
        return (self.home, self.away)


def n_worlds(config: Optional[dict] = None) -> int:
    """config/nba.json projection.n_worlds, default 1000."""
    try:
        from ivan.core.config import cfg, load_config
        return max(50, int(cfg(config if config is not None else load_config("nba"), "projection.n_worlds", 1000)))
    except Exception:   # noqa: BLE001 - no config: the default
        return 1000


def game_seed(home: str, away: str) -> int:
    """The same pair always draws with the same seed, so a game's draw depends only on its inputs (what the desk and a publish must agree on)."""
    key = "|".join(sorted([str(home).upper(), str(away).upper()]))
    return int(zlib.crc32(key.encode("utf-8")) & 0x7FFFFFFF)


def _history_key(session: Session) -> tuple:
    n = session.execute(text("select count(*), max(game_date) from nba_stats")).one()
    return (int(n[0]), str(n[1]))


def context(session: Session, refresh: bool = False) -> W.WorldContext:
    """The WorldContext for the live draw (everything on file), one per process, rebuilt when the box scores grew (the nightly)."""
    key = _history_key(session)
    with _CTX_LOCK:
        if refresh or _CTX.get("key") != key:
            _CTX["value"] = W.WorldContext.build(session)
            _CTX["key"] = key
        return _CTX["value"]


def game_pairs(players: Iterable) -> List[Tuple[str, str]]:
    """The slate's games as (team, opponent) pairs, each once, from pool rows (NBAPlayer or anything with team / opponent)."""
    seen = set(); out = []
    for p in players:
        t, o = getattr(p, "team", None), getattr(p, "opponent", None)
        if not t or not o:
            continue
        key = frozenset((str(t), str(o)))
        if key in seen:
            continue
        seen.add(key); out.append((str(t), str(o)))
    return out


def game_inputs(session: Session, ctx: W.WorldContext) -> Dict[frozenset, W.GameIn]:
    """Every game of the slate as the World's inputs, keyed by its pair (W.slate_inputs: the pool as it stands, so the mapping must be written first)."""
    return {frozenset((g.home, g.away)): g for g in W.slate_inputs(session, ctx.teams)}


def stat_shares(values) -> list:
    """A drawn stat as the share of the worlds at each whole value: [P(0), P(1), ..., P(max)], rounded to 4 places. What the
    desk's stat hover draws as our distribution; a record of the draw, the draw itself is untouched."""
    v = np.rint(np.asarray(values, dtype=float)).astype(int).clip(min=0)
    if not len(v):
        return []
    return [round(float(x), 4) for x in np.bincount(v) / float(len(v))]


def _frame(setup: W.TeamSetup, acc, n: int) -> Tuple[pd.DataFrame, dict]:
    stats = {"pts": acc.pts(), "fg3m": acc.fg3m, "reb": acc.oreb + acc.dreb, "ast": acc.ast, "stl": acc.stl, "blk": acc.blk, "tov": acc.tov}
    fpts = W.dk_points(stats)
    minutes = np.asarray(acc.minutes, dtype=float)
    qs = np.linspace(0.0, 1.0, QUANTILES)
    cover = np.asarray(setup.F, dtype=float).mean(axis=0) if n else np.zeros((len(setup.names), W.MINUTES))     # (k, 48): the share of worlds on the floor each minute
    rows = []
    for j, nm in enumerate(setup.names):
        x = fpts[:, j]; m = minutes[:, j]
        rec = dict(player_name=nm, pid=int(setup.pids[j]), fpts_mean=float(x.mean()), fpts_std=float(x.std()),
                   quantiles=np.quantile(x, qs).round(2).tolist(), minutes_plan=float(setup.base[j]), minutes_sim=float(m.mean()),
                   minutes_p10=float(np.percentile(m, 10)), minutes_p90=float(np.percentile(m, 90)), p_zero=float((m <= 0).mean()),
                   minutes_med=float(np.median(m)), minutes_dist=stat_shares(m), cover=[round(float(c), 3) for c in cover[j]])
        dist = {}
        for short, long in STAT_COLS.items():
            v = stats[short][:, j]
            rec[f"sim_{long}"] = float(v.mean())
            dist[long] = stat_shares(v)
        rec["stat_dist"] = dist
        rows.append(rec)
    frame = pd.DataFrame(rows).set_index("player_name") if rows else pd.DataFrame(columns=["pid", "fpts_mean", "fpts_std", "quantiles"]).rename_axis("player_name")
    samples = dict(names=list(setup.names), pids=[int(x) for x in setup.pids], fpts=fpts.astype(np.float32), minutes=minutes.astype(np.float32))
    return frame, samples


def simulate_game(session: Session, ctx: W.WorldContext, game: W.GameIn, n: Optional[int] = None, seed: Optional[int] = None) -> GameSim:
    """One game of the slate drawn n worlds on the mapping as written to the pool, read back per player (GameSim)."""
    n = int(n or n_worlds())
    seed = game_seed(game.home, game.away) if seed is None else int(seed)
    d = ctx.draw_game(game, n, np.random.default_rng(seed))
    frames, samples = {}, {}
    for t in (game.home, game.away):
        frames[t], samples[t] = _frame(d["setups"][t], d["accs"][t], n)
    info = dict(home=game.home, away=game.away, P=float(d["P"]), spread_home=game.spread_home, total=game.total,
                factor={t: float(d["setups"][t].factor) for t in (game.home, game.away)},
                exp_points={t: float(d["setups"][t].exp_points) for t in (game.home, game.away)},
                target_points={t: d["setups"][t].target_points for t in (game.home, game.away)},
                mean_total=float(np.mean(d["total"])), mean_margin=float(np.mean(d["margin"])), sd_total=float(np.std(d["total"])),
                p_home=float(np.mean(np.asarray(d["margin"]) > 0)), blowout=float(np.mean(np.abs(np.asarray(d["margin"])) >= BLOWOUT)),
                p_ot=float(np.mean(d["overtime"] > 0)), garbage=float(np.mean(d["garbage_at"] >= 0)), garbage_on=bool(ctx.params.get("garbage", True)))
    return GameSim(home=game.home, away=game.away, n=n, seed=seed, frames=frames, samples=samples, game=info)


def public_weight(config: Optional[dict] = None) -> float:
    """config/nba.json projection.public_weight: how much of the gap between the World's fantasy mean and the public projection
    is ours (1.0 = the World's number alone, the default without a config; 0.0 = the public's). Held to 0..1."""
    try:
        from ivan.core.config import cfg, load_config
        return float(min(1.0, max(0.0, float(cfg(config if config is not None else load_config("nba"), "projection.public_weight", 1.0)))))
    except Exception:   # noqa: BLE001 - no config: the World's number alone
        return 1.0


def blended(mean: float, pub, weight: float) -> float:
    """The fantasy mean the sim and the lineups use for a player: the public projection plus `weight` of the World's gap to it.
    The World's own number when the weight is 1, or when either number is missing or zero (nothing to pull toward)."""
    try:
        m = float(mean); p = float(pub) if pub is not None else 0.0
    except (TypeError, ValueError):
        return mean
    if weight >= 1.0 or not np.isfinite(m) or not np.isfinite(p) or m <= 0 or p <= 0:
        return m
    return p + float(weight) * (m - p)


def fpts_levels(session: Session, overrides: Optional[dict] = None) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    What moves a player's fantasy level off the World's own draw, by normalized name: (pins, pubs). pins: the hand fpts pins
    (the desk's fpts box; `overrides` when the caller holds them, else the slate's overrides as layered). pubs: the pool's
    public projection (nba_player.pub_fpts, a hand pub pin already in it). `level_of` reads them.
    """
    from ivan.sports.nba.models import NBAPlayer
    from ivan.sports.nba.names import normalize_name
    if overrides is None:
        try:
            from ivan.sports.nba.projection.live import read_overrides_full
            overrides = read_overrides_full()
        except BaseException:   # noqa: BLE001 - an unreadable overrides file (it raises SystemExit): no pins
            overrides = {}
    pins = {normalize_name(str(n)): float(v["fpts"]) for n, v in (overrides or {}).items() if isinstance(v, dict) and v.get("fpts") is not None}
    # an unpriced starter's public number is ours (pub_source "starter"): nothing to pull toward, his level is the World's own
    pubs = {normalize_name(str(n)): float(p) for n, p, src in session.query(NBAPlayer.name, NBAPlayer.pub_fpts, NBAPlayer.pub_source).all()
            if p and src != OURS_AS_PUBLIC}
    return pins, pubs


OURS_AS_PUBLIC = "starter"       # nba_player.pub_source of the players whose public number is our projection (field.public_projection)
OURS_AS_PUBLIC_SCALE = 0.9       # the share of our number written as theirs: at 1.0 the field over-owned these starters (+4.6 points of ownership over
                                 # 46 of them, 2026-11-10 .. 11-30: ours runs above the public's where it is high), at 0.9 it is level (+0.4)


def write_ours_as_public(players: Iterable, frame: pd.DataFrame) -> int:
    """The World's mean (x OURS_AS_PUBLIC_SCALE) written as the public number of the unpriced starters among `players` (pool rows) the frame holds:
    the field and ownership then follow tonight's five the moment we project it. The World's own mean, before any hand
    fpts pin: a pin is our opinion, not the public's. Returns the rows written."""
    from ivan.sports.nba.names import normalize_name
    n = 0
    for p in players:
        name = normalize_name(str(p.name))
        if getattr(p, "pub_source", None) != OURS_AS_PUBLIC or name not in frame.index or not (p.minutes_proj or 0) > 0:
            continue
        mean = float(frame.loc[name, "fpts_mean"])
        if np.isfinite(mean) and mean > 0:
            p.pub_fpts = OURS_AS_PUBLIC_SCALE * mean; n += 1
    return n


def all_nights_pubs(session: Session) -> set:
    """The names whose public number is a mean over every night, the ones he sits included (nba_player.pub_source in
    PUB_ALL_NIGHTS: built from his history, where the nights he did not play are in the average), not what he scores when he
    plays (a number built from tonight's props). 854 no-status bench players without a points prop on 40 slates: public 9.9,
    scored 10.1 over every night and 12.5 on the nights they played. `level_ratio` pulls these on the every-world mean."""
    from ivan.sports.nba.models import NBAPlayer
    from ivan.sports.nba.names import normalize_name
    try:
        return {normalize_name(str(n)) for n, src in session.query(NBAPlayer.name, NBAPlayer.pub_source).all() if src in PUB_ALL_NIGHTS}
    except Exception:   # noqa: BLE001 - a pool without the column: none known
        return set()


PUB_ALL_NIGHTS = ("history",)


def level_ratio(name: str, fpts, minutes, pins: Dict[str, float], pubs: Dict[str, float], weight: float, basis: Optional[str] = None,
                all_nights: Optional[set] = None) -> float:
    """
    The factor on a player's drawn fantasy points (every world of his alike, so the worlds he sits stay 0) that puts him at his
    level (`level_of`: a hand fpts pin, else the World's mean pulled toward the public projection). What the level is the mean
    of is config gamesim.level_basis (market.level_basis; `basis` when given):

      played   the worlds he gets on the floor (minutes > 0; fpts > 0 when no minutes are given). The pin and the public number
               say what he scores WHEN HE PLAYS, and his chance of sitting takes its share off his mean: a man at 20 who sits
               40% of the worlds averages 12 and never more than his 20 in the worlds he plays.
      all      every world, the ones he sits counted as 0: the mean is held at the level whatever his chance of sitting, so the
               worlds he plays carry the points of the worlds he sits (20 at 40% sitting = 33 when he plays).

    all_nights: the names whose public number is itself a mean over every night (`all_nights_pubs`): without a pin they are
    pulled on the every-world mean under either basis. 1.0 when he never plays or the draw has nothing for him.
    """
    from ivan.sports.nba.projection.market import level_basis
    x = np.asarray(fpts, dtype=float)
    if not len(x):
        return 1.0
    if (basis or level_basis()) == "played" and not (all_nights and name in all_nights and name not in pins):
        on = (np.asarray(minutes, dtype=float) > 0) if minutes is not None else (x > 0)
        if not on.any():
            return 1.0
        mean = float(x[on].mean())
    else:
        mean = float(x.mean())
    if not np.isfinite(mean) or mean <= 0:
        return 1.0
    return float(level_of(name, mean, pins, pubs, weight) / mean)


def played_mean(fpts, minutes=None) -> Optional[float]:
    """The mean of a player's drawn fantasy points over the worlds he gets on the floor; None when he never does."""
    x = np.asarray(fpts, dtype=float)
    on = (np.asarray(minutes, dtype=float) > 0) if minutes is not None else (x > 0)
    return float(x[on].mean()) if len(x) and on.any() else None


def level_of(name: str, mean: float, pins: Dict[str, float], pubs: Dict[str, float], weight: float) -> float:
    """The fantasy mean a player is drawn at: his hand fpts pin when he has one (never blended), else the World's mean pulled
    toward the public projection (`blended`)."""
    if name in pins:
        return float(pins[name])
    return blended(mean, pubs.get(name), weight)


def apply_fpts_pin(frame: pd.DataFrame, samples: Optional[dict], name: str, value: float) -> None:
    """
    A hand fpts pin on a player: his fantasy mean becomes the pin and his sd, quantiles and samples scale by the same ratio
    (the shape of his night stays, the level moves); the World's own mean is kept in fpts_model. In place.
    """
    if name not in frame.index:
        return
    if "fpts_model" not in frame.columns:
        frame["fpts_model"] = frame["fpts_mean"].astype(float)
    old = float(frame.loc[name, "fpts_mean"]); ratio = (float(value) / old) if old > 0 else 1.0
    frame.loc[name, "fpts_mean"] = float(value)
    frame.loc[name, "fpts_std"] = float(frame.loc[name, "fpts_std"]) * ratio
    q = frame.loc[name, "quantiles"]
    if isinstance(q, list):
        frame.at[name, "quantiles"] = [round(float(x) * ratio, 2) for x in q]
    if samples and name in samples.get("names", []):
        j = samples["names"].index(name)
        samples["fpts"][:, j] = (samples["fpts"][:, j] * ratio).astype(np.float32)
