"""
Rotations as a grid: who is on the floor in each minute of the game.

curves(session, team)      one row per player, 48 columns: the recency-weighted
                           share of recent games he was on the floor during
                           that minute (from the stint table, pbp.py)
typical_stints(row)        the contiguous minutes where that share is above a half
propose(curves, available, starters)
                           a full rotation for tonight: exactly five players in
                           every minute, chosen minute by minute by their curve
                           with hysteresis so stints hold together, starters
                           forced on at the tip, scratched players never on,
                           and a player's minutes capped near his own history
minutes_of(grid)           minutes per player (the row sums)
save_drawn / load_drawn    a hand-drawn grid per team (data/nba/input/rotations/<team>.json):
                           what the desk writes when a rotation is applied and
                           what the projection reads as pinned minutes

The grid is boolean players x 48; the sampler reads stints and closers off it.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ivan.sports.nba import slates as S

MINUTES = 48
ON_COURT = 5
HYSTERESIS = 0.15          # a player on the floor stays until someone's curve beats his by this
MIN_STINT = 2              # minutes: shorter stints are merged away in the proposal
GARBAGE_FROM = 34          # garbage time is only looked for from this minute on
DEFICIT = 0.5              # weight of the minutes a player is still owed against his curve
MAX_MINUTES = 40.0         # ceiling in a proposal (the top of the league plays 36-38)
MAX_STINT = 15             # minutes on the floor before a breather is forced
OPENING = 3                # minutes the named starters hold the floor before any swap


def curves(session: Session, team: Optional[str] = None, before: Optional[date] = None, n_games: int = 10, halflife: float = 4.0,
           players: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """
    index player, columns 0..47 (minute of regulation), values 0..1; plus games,
    minutes (expected), stints, played_share. With `players`, each player's own
    last n games on any team (his pattern travels with him to a new roster);
    with `team`, the team's last n games.
    """
    if players is not None:
        names = [str(n) for n in players]
        if not names:
            return pd.DataFrame()
        marks = ", ".join(f":n{i}" for i in range(len(names)))
        params = {f"n{i}": n for i, n in enumerate(names)}
        if before:
            params["d"] = before.isoformat()
        q = text(f"select game_id, game_date, player_name, start_sec, end_sec, minutes, to_buzzer, margin_out from nba_stint where player_name in ({marks})"
                 + (" and game_date < :d" if before else "") + " order by game_date, game_id").bindparams(**params)
    else:
        q = text("select game_id, game_date, player_name, start_sec, end_sec, minutes, to_buzzer, margin_out from nba_stint where team = :t"
                 + (" and game_date < :d" if before else "") + " order by game_date, game_id").bindparams(t=team, **({"d": before.isoformat()} if before else {}))
    df = pd.read_sql(q, session.get_bind())
    if df.empty:
        return pd.DataFrame()
    # the plan for a close game: in a game that went to garbage time, the closers (that game's five most-used players)
    # count as on the floor from the onset and the garbage players as off, so the curve is "who plays when it matters"
    # and the sampler applies garbage time per world without counting it twice
    onset = garbage_onsets(df)
    rows = {}
    for name, g in df.groupby("player_name"):
        games = list(dict.fromkeys(g.game_id))[-n_games:]
        g = g[g.game_id.isin(games)]
        w = {gid: 0.5 ** ((len(games) - 1 - i) / halflife) for i, gid in enumerate(games)}
        wsum = sum(w.values())
        on = np.zeros(MINUTES); n_st = []
        for gid, s in g.groupby("game_id"):
            cur = np.zeros(MINUTES)
            for a, b in zip(s.start_sec, s.end_sec):
                lo, hi = int(a // 60), int(min(b, 2880) // 60 + (1 if min(b, 2880) % 60 > 0 else 0))
                for m in range(max(0, lo), min(MINUTES, hi)):
                    cur[m] = max(cur[m], min(1.0, (min(b, (m + 1) * 60) - max(a, m * 60)) / 60.0))
            g_on, closers = onset.get(gid, (None, set()))
            if g_on is not None:
                cur[g_on:] = 1.0 if name in closers else 0.0
            on += w[gid] * cur; n_st.append(len(s))
        row = {m: on[m] / wsum for m in range(MINUTES)}
        row.update(games=len(n_st), minutes=float(on.sum() / wsum), stints=float(np.mean(n_st)), played_share=1.0,
                   last_game=str(g.game_date.max()))
        rows[name] = row
    out = pd.DataFrame(rows).T
    return out.sort_values("minutes", ascending=False)


def garbage_onsets(stints: pd.DataFrame) -> Dict[str, Tuple[Optional[int], set]]:
    """game_id -> (minute garbage time began or None, that game's closers for the stints' team): the earliest exit in the last
    fourteen minutes at a margin beyond the pull threshold for the time left."""
    from ivan.sports.nba.data_clean.pbp import garbage_threshold
    out = {}
    for gid, g in stints.groupby("game_id"):
        tot = g.groupby("player_name").minutes.sum().sort_values(ascending=False)
        closers = set(tot.index[:5])
        on = None
        late = g[(g.end_sec >= GARBAGE_FROM * 60) & (g.end_sec < 2880) & g.margin_out.notna()]
        for e, mo in zip(late.end_sec, late.margin_out):
            if abs(int(mo)) >= garbage_threshold(2880 - float(e)):
                on = int(e // 60) if on is None else min(on, int(e // 60))
        out[gid] = (on, closers)
    return out


def typical_stints(row: Sequence[float], threshold: float = 0.5) -> List[Tuple[int, int]]:
    """[(start minute, end minute)) runs where the on-court share is above threshold."""
    on = np.asarray(row[:MINUTES], dtype=float) > threshold
    out, start = [], None
    for m, v in enumerate(on):
        if v and start is None:
            start = m
        if not v and start is not None:
            out.append((start, m)); start = None
    if start is not None:
        out.append((start, MINUTES))
    return out


def propose(curve: pd.DataFrame, available: Iterable[str], starters: Optional[Iterable[str]] = None, salary_prior: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """
    A boolean grid (index player, columns 0..47) with exactly five on the floor
    every minute. Players without a curve (no history on this team) get a flat
    prior from salary_prior minutes (spread evenly) so they can be drawn in.
    """
    avail = [n for n in available]
    starters = set(starters or [])
    P = np.zeros((len(avail), MINUTES))
    for i, n in enumerate(avail):
        if n in curve.index:
            P[i] = curve.loc[n, list(range(MINUTES))].values.astype(float)
        elif salary_prior and salary_prior.get(n):
            P[i] = min(0.95, float(salary_prior[n]) / MINUTES)
    # every player's target is his expected minutes, scaled so the available roster adds to 240; the minute-by-minute
    # pick follows his curve (when he plays) and his remaining target (how much he still has to play)
    hist = np.array([float(curve.loc[n, "minutes"]) if n in curve.index else float((salary_prior or {}).get(n, 4.0)) for n in avail])
    target = scale_targets(hist)
    cap = np.minimum(MAX_MINUTES, target * 1.08 + 1.5)
    grid = np.zeros((len(avail), MINUTES), dtype=bool)
    streak = np.zeros(len(avail))                                  # consecutive minutes on the floor
    on = set()
    if starters:
        on = {i for i, n in enumerate(avail) if n in starters}
        if len(on) > ON_COURT:
            on = set(sorted(on, key=lambda i: -P[i, 0])[:ON_COURT])
    used = np.zeros(len(avail))
    for m in range(MINUTES):
        left = MINUTES - m
        need = np.maximum(target - used, 0.0)                      # minutes still owed
        score = P[:, m] + DEFICIT * (need / np.maximum(target, 1.0)) + 0.6 * np.clip(need - left * 0.8, 0, None) / max(1.0, left)
        score[used >= cap] = -1.0                                  # out of minutes
        score[streak >= MAX_STINT] -= 5.0                          # a breather after a long stretch (nobody plays 20 straight)
        if m < OPENING and starters and m == 0:
            cur = set(on)
            while len(cur) < ON_COURT:
                rest = [i for i in np.argsort(-score) if i not in cur]
                cur.add(int(rest[0]))
        elif m < OPENING and starters:
            cur = set(on)                                          # the opening unit plays the first minutes
        else:
            cur = set(on)
            # keep the floor unless a bench player's curve beats a floor player's by the hysteresis
            for _ in range(ON_COURT):
                if not cur:
                    break
                worst = min(cur, key=lambda i: score[i])
                best_off = max((i for i in range(len(avail)) if i not in cur), key=lambda i: score[i], default=None)
                if best_off is not None and score[best_off] > score[worst] + HYSTERESIS:
                    cur.remove(worst); cur.add(int(best_off))
                else:
                    break
            while len(cur) < ON_COURT:
                rest = [int(i) for i in np.argsort(-score) if i not in cur]
                if not rest:
                    break
                cur.add(rest[0])
            while len(cur) > ON_COURT:
                cur.remove(min(cur, key=lambda i: score[i]))
        for i in cur:
            grid[i, m] = True; used[i] += 1
        streak = np.where(np.isin(np.arange(len(avail)), list(cur)), streak + 1, 0.0)
        on = cur
    grid = _merge_short_stints(grid, P)
    return pd.DataFrame(grid, index=avail, columns=list(range(MINUTES)))


def scale_targets(hist: np.ndarray, budget: float = ON_COURT * MINUTES, cap: float = MAX_MINUTES, cut_tau: float = 8.0, headroom_cap: float = 38.0) -> np.ndarray:
    """
    Each player's target from his when-played minutes so the roster adds to the
    budget, the way the allocator does it: a surplus (a full roster listed, a
    coach who plays nine) comes off the bottom of the rotation (weights
    m x exp(-m / cut_tau)), a shortfall (someone out) goes to the players with
    headroom (weights m x (headroom_cap - m)), nobody above the cap.
    """
    t = np.minimum(np.asarray(hist, dtype=float), cap)
    for _ in range(12):
        gap = budget - t.sum()
        if abs(gap) < 0.05:
            break
        if gap < 0:
            w = t * np.exp(-t / cut_tau); w[t <= 0] = 0.0
            if w.sum() <= 0:
                break
            t = np.maximum(t + gap * w / w.sum(), 0.0)
        else:
            w = t * np.maximum(headroom_cap - t, 1.0); w[t < 4.0] = 0.0; w[t >= cap] = 0.0
            if w.sum() <= 0:
                w = np.where(t < cap, 1.0, 0.0)
                if w.sum() <= 0:
                    break
            t = np.minimum(t + gap * w / w.sum(), cap)
    return t


def _merge_short_stints(grid: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Remove stints shorter than MIN_STINT by handing their minutes to the best off-floor player at that time (keeps five on)."""
    g = grid.copy()
    for i in range(g.shape[0]):
        for a, b in typical_stints(g[i].astype(float)):
            if b - a < MIN_STINT:
                for m in range(a, b):
                    g[i, m] = False
                    off = [j for j in range(g.shape[0]) if not g[j, m] and j != i]
                    if off:
                        g[max(off, key=lambda j: P[j, m]), m] = True
    return g


def minutes_of(grid: pd.DataFrame) -> Dict[str, float]:
    return {str(n): float(v) for n, v in grid.sum(axis=1).items()}


def stints_of(grid: pd.DataFrame) -> Dict[str, List[Tuple[int, int]]]:
    return {str(n): typical_stints(grid.loc[n].values.astype(float)) for n in grid.index}


def column_counts(grid: pd.DataFrame) -> List[int]:
    return [int(x) for x in grid.sum(axis=0).values]


# ----------------------------------------------------------------------------- the five spots
SPOT_ORDER = {"PG": 0, "SG": 1, "G": 1, "SF": 2, "F": 2, "SF/PF": 2, "PF": 3, "C": 4, "PF/C": 4, "F/C": 4}


def _spot_rank(position: Optional[str], group: Optional[str]) -> float:
    """Starters sort into the five spots guard -> wing -> big, by their DK positions (PG first, C last)."""
    pos = [x.strip().upper() for x in str(position or "").split("/") if x.strip()]
    ranks = [SPOT_ORDER[x] for x in pos if x in SPOT_ORDER]
    if ranks:
        return float(np.mean(ranks))
    return {"guard": 0.5, "wing": 2.0, "big": 4.0}.get(group or "", 2.0)


def spots_of(grid: pd.DataFrame, starters: Optional[Iterable[str]] = None, groups: Optional[Dict[str, str]] = None,
             positions: Optional[Dict[str, str]] = None, pairs: Optional[Iterable[dict]] = None,
             shares: Optional[Dict[str, Dict[str, float]]] = None) -> Tuple[pd.DataFrame, List[str]]:
    """
    Which of the five lineup spots each player fills in each minute: the five on the floor at the tip own spots 0-4
    (guards first, bigs last), and when a player goes off, the player who comes on in his place inherits his spot.
    Who came on for whom is, in order of trust:
      1. the recorded substitution when one player came in for one (`pairs`: dicts with player_out, player_in, elapsed),
      2. a returning player's own spot when it is freed in the same minute,
      3. the likest player going off: the same position group first, within it the coach's habit (`shares`: out -> {in:
         share of his single-swap exits}, pbp.sub_shares), then the nearest position order.
    Returns (spots: index as grid, columns 0..47, -1 off the floor / unassigned, and the spot owners' names in order).
    A minute with more than five on holds the extras at -1; a spot nobody fills stays free for the next player in.
    """
    groups = groups or {}; positions = positions or {}; shares = shares or {}
    names = list(grid.index); G = grid[list(range(MINUTES))].values.astype(bool)
    idx = {n: i for i, n in enumerate(names)}
    S = np.full(G.shape, -1, dtype=int)
    tip = [n for n in names if G[names.index(n), 0]]
    st = [n for n in (starters or []) if n in tip] or tip
    st = sorted(st, key=lambda n: (_spot_rank(positions.get(n), groups.get(n)), n))[:ON_COURT]
    for k, n in enumerate(st):
        S[names.index(n), 0] = k
    free = [k for k in range(ON_COURT) if k not in set(range(len(st)))]
    rank = {n: _spot_rank(positions.get(n), groups.get(n)) for n in names}
    last_spot = {names.index(n): k for k, n in enumerate(st)}        # the spot each player held last (a returning player reclaims his when it is free)
    # recorded pairs count only when one player came in for one: at a multi-swap the feed pairs them in the scorer's
    # typing order (40% same position group against 61% at single swaps, 2026-10-24), so those moments are re-paired below
    by_moment: Dict[float, List[dict]] = {}
    for pr in pairs or []:
        try:
            by_moment.setdefault(round(float(pr["elapsed"]), 1), []).append(pr)
        except (KeyError, TypeError, ValueError):
            continue
    by_minute: Dict[int, List[Tuple[str, str]]] = {}
    for t, prs in by_moment.items():
        if len(prs) != 1:
            continue
        m0 = int(t // 60)
        for mm in (m0, m0 + 1):                                       # the grid's cells turn at the minute of the sub or the next
            by_minute.setdefault(mm, []).append((str(prs[0]["player_out"]), str(prs[0]["player_in"])))
    for m in range(1, MINUTES):
        S[:, m] = np.where(G[:, m] & G[:, m - 1], S[:, m - 1], -1)
        outs = [i for i in range(len(names)) if G[i, m - 1] and not G[i, m] and S[i, m - 1] >= 0]
        ins = [i for i in range(len(names)) if G[i, m] and not G[i, m - 1]]
        free_spots = [S[i, m - 1] for i in outs] + free
        free = []
        # 1. the recorded pairs at this minute
        for o_name, i_name in by_minute.get(m, []):
            o, i = idx.get(o_name), idx.get(i_name)
            if o is None or i is None or o not in outs or i not in ins:
                continue
            sp = S[o, m - 1]
            if sp in free_spots:
                S[i, m] = sp; last_spot[i] = sp; free_spots.remove(sp); outs.remove(o); ins.remove(i)
        # 2-4. the rest: own spot first, then the coach's habit, then the likest player going off
        def habit(i, sp):
            o = next((x for x in outs if S[x, m - 1] == sp), None)
            return float(shares.get(names[o], {}).get(names[i], 0.0)) if o is not None else 0.0
        ins_sorted = sorted(ins, key=lambda i: (0 if last_spot.get(i, -1) in free_spots else 1, rank[names[i]]))
        for i in ins_sorted:
            if not free_spots:
                break
            if last_spot.get(i, -1) in free_spots:
                best = last_spot[i]
            else:
                best = None; best_key = None
                for sp in free_spots:
                    owner = next((o for o in outs if S[o, m - 1] == sp), None)
                    h = habit(i, sp)
                    if owner is not None:      # the same line first; within it the coach's habit, then the nearest position
                        key = (0 if groups.get(names[owner], "wing") == groups.get(names[i], "wing") else 1, -h, abs(rank[names[owner]] - rank[names[i]]))
                    else:
                        key = (2, 0.0, 0.0)
                    if best_key is None or key < best_key:
                        best, best_key = sp, key
            S[i, m] = best; last_spot[i] = best; free_spots.remove(best)
        free = free_spots                                   # a spot nobody took stays free for the next entrant
    return pd.DataFrame(S, index=grid.index, columns=list(range(MINUTES))), st


# ----------------------------------------------------------------------------- the last game's rotation
def team_games(session: Session, team: str, before: Optional[date] = None, since: Optional[date] = None, limit: int = 20) -> List[dict]:
    """The team's games with stints, newest first: game_id, game_date, opp (the other team in the same game, when stored)."""
    q = text("select s.game_id, s.game_date, (select min(o.team) from nba_stint o where o.game_id = s.game_id and o.team != s.team) as opp"
             " from nba_stint s where s.team = :t" + (" and s.game_date < :d" if before else "") + (" and s.game_date >= :s" if since else "")
             + " group by s.game_id, s.game_date order by s.game_date desc, s.game_id desc limit :n")
    rows = session.execute(q.bindparams(t=team, n=int(limit), **({"d": before.isoformat()} if before else {}), **({"s": since.isoformat()} if since else {}))).all()
    return [dict(game_id=str(g), game_date=str(d), opp=o or "") for g, d, o in rows]


def played_sets(session: Session, team: str, game_ids: Iterable[str], min_minutes: float = 5.0) -> Dict[str, Dict[str, float]]:
    """{game_id: {player: minutes}} for the players who played at least `min_minutes` in each game (garbage-time cameos left out)."""
    ids = [str(g) for g in game_ids]
    if not ids:
        return {}
    q = text("select game_id, player_name, sum(minutes) as m from nba_stint where team = :t and game_id in (" + ",".join(f"'{g}'" for g in ids) + ")"
             " group by game_id, player_name having sum(minutes) >= :mm")
    out: Dict[str, Dict[str, float]] = {g: {} for g in ids}
    for g, n, m in session.execute(q.bindparams(t=team, mm=float(min_minutes))).all():
        out[str(g)][str(n)] = float(m)
    return out


def game_starters(session: Session, team: str, game_ids: Iterable[str]) -> Dict[str, set]:
    """{game_id: the five who started} from the stints' starter flag (the box score's START_POSITION at ingest)."""
    ids = [str(g) for g in game_ids]
    if not ids:
        return {}
    q = text("select distinct game_id, player_name from nba_stint where team = :t and starter = 1 and game_id in (" + ",".join(f"'{g}'" for g in ids) + ")")
    out: Dict[str, set] = {g: set() for g in ids}
    for g, n in session.execute(q.bindparams(t=team)).all():
        out[str(g)].add(str(n))
    return out


def game_scores(session: Session, game_ids: Iterable[str]) -> Dict[str, Dict[str, int]]:
    """{game_id: {team: points}} from the box scores (nba_stats), both teams of each game."""
    ids = [str(g) for g in game_ids]
    if not ids:
        return {}
    q = text("select game_id, team_abbreviation, sum(points) from nba_stats where game_id in (" + ",".join(f"'{g}'" for g in ids) + ") group by game_id, team_abbreviation")
    out: Dict[str, Dict[str, int]] = {}
    for g, t, pts in session.execute(q).all():
        if pts is not None:
            out.setdefault(str(g), {})[str(t)] = int(pts)
    return out


def new_starters(session: Session, team: str, game_id: str, game_date) -> set:
    """The game's starters who had not started the team's previous game with stints; empty when either five is unknown."""
    try:
        d = date.fromisoformat(str(game_date)[:10])
    except (ValueError, TypeError):
        return set()
    prior = team_games(session, team, before=d, limit=1)
    if not prior:
        return set()
    five = game_starters(session, team, [str(game_id), prior[0]["game_id"]])
    cur, prev = five.get(str(game_id)) or set(), five.get(str(prior[0]["game_id"])) or set()
    return (cur - prev) if cur and prev else set()


USUAL_STARTER_SHARE = 0.5     # a usual starter started this share of the games he played that season before the game
USUAL_STARTER_STARTS = 2      # and at least this many of them


def usual_starters(session: Session, team: str, game_date) -> Dict[str, dict]:
    """
    {player: {starts, played}} for the team's usual starters as things stood before `game_date`: a player who started
    USUAL_STARTER_SHARE or more of the games he played for the team that season before the day, USUAL_STARTER_STARTS at
    least (the stints' starter flag). A starter who has been out for weeks is still one: his share is over the games he
    played. What the desk's past-game grid reads to say which of the men who sat a game were starters. Empty when the day
    cannot be read or the season has no games before it.
    """
    try:
        d = date.fromisoformat(str(game_date)[:10])
    except (ValueError, TypeError):
        return {}
    since = date(d.year if d.month >= 10 else d.year - 1, 10, 1)
    q = text("select player_name, count(distinct game_id) as played, count(distinct case when starter = 1 then game_id end) as starts"
             " from nba_stint where team = :t and game_date < :d and game_date >= :s group by player_name")
    out: Dict[str, dict] = {}
    for n, played, starts in session.execute(q.bindparams(t=team, d=d.isoformat(), s=since.isoformat())).all():
        if starts >= USUAL_STARTER_STARTS and starts >= USUAL_STARTER_SHARE * played:
            out[str(n)] = dict(starts=int(starts), played=int(played))
    return out


def starter_changes(session: Session, team: str, games: List[dict]) -> Dict[str, Optional[int]]:
    """
    {game_id: how many of the game's starters had not started the team's previous game} for `games` (team_games rows,
    newest first). The previous game is the next row, or for the oldest row the team's last game with stints before it;
    None when either five is unknown (no stints, no starter flags).
    """
    if not games:
        return {}
    ids = [str(g["game_id"]) for g in games]
    oldest = games[-1]
    try:
        d = date.fromisoformat(str(oldest["game_date"])[:10])
        prior = team_games(session, team, before=d, limit=1)
    except (ValueError, TypeError):
        prior = []
    chain = ids + [str(g["game_id"]) for g in prior]
    five = game_starters(session, team, chain)
    out: Dict[str, Optional[int]] = {}
    for i, gid in enumerate(ids):
        cur = five.get(gid) or set()
        prev = five.get(chain[i + 1]) if i + 1 < len(chain) else None
        out[gid] = len(cur - prev) if cur and prev else None
    return out


def lineup_matches(games: List[dict], played: Dict[str, Dict[str, float]], tonight: Dict[str, float]) -> List[dict]:
    """
    How close each played game's group is to tonight's: `tonight` = {player: usual minutes} for the players available
    tonight who matter (the rotation), `played` from played_sets. Each game gets missing (tonight's players who did not
    play that night, with their usual minutes), extra (players who played that night and are not available tonight,
    with the minutes they played) and a score = the minutes on both lists; 0 = the same group. Games newest first, so
    the best score's first holder is the last time this group played together.
    """
    out = []
    for g in games:
        pl = played.get(str(g["game_id"]), {})
        missing = {n: m for n, m in tonight.items() if n not in pl}
        extra = {n: m for n, m in pl.items() if n not in tonight}
        out.append(dict(g, missing=missing, extra=extra, score=float(sum(missing.values()) + sum(extra.values())), exact=not missing and not extra))
    return out


BLOWOUT_MARGIN = 20          # a final margin this wide is a blowout even when the stints never crossed the garbage threshold
LEFT_EARLY_SEC = 12 * 60     # a rotation player whose last exit came with this much time left, before garbage time, left early (injury, ejection)
LEFT_EARLY_SHARE = 0.6       # ... and played under this share of his usual minutes
FOUL_TROUBLE = 5


def game_oddities(session: Session, team: str, game_ids: Iterable[str], usual: Optional[Dict[str, float]] = None) -> Dict[str, dict]:
    """
    Was each game ordinary, or not a picture of the coach's plan? {game_id: odd, reasons, margin, ot, garbage_from, fouls,
    left_early}. Odd when: a blowout (garbage time began, or the final margin is BLOWOUT_MARGIN+), overtime, a player in
    foul trouble (FOUL_TROUBLE+ personal fouls), or a rotation player who left early (last exit LEFT_EARLY_SEC+ before the
    end and before garbage time, under LEFT_EARLY_SHARE of his usual minutes). The desk prefers an ordinary game as the
    played-game default and dims the garbage-time columns.
    """
    ids = [str(g) for g in game_ids]
    out: Dict[str, dict] = {g: dict(odd=False, reasons=[], margin=None, ot=False, garbage_from=None, fouls={}, left_early=[]) for g in ids}
    if not ids:
        return out
    inl = ",".join(f"'{g}'" for g in ids)
    st = pd.read_sql(text(f"select game_id, player_name, start_sec, end_sec, minutes, margin_out, to_buzzer from nba_stint where team = :t and game_id in ({inl})").bindparams(t=team),
                     session.get_bind())
    if st.empty:
        return out
    st["game_id"] = st["game_id"].astype(str)
    onsets = garbage_onsets(st)
    fouls = pd.read_sql(text(f"select game_id, player_name, count(*) as n from nba_foul where team = :t and personal = 1 and game_id in ({inl}) group by game_id, player_name").bindparams(t=team),
                        session.get_bind())
    usual = usual or {}
    for gid, g in st.groupby("game_id"):
        o = out[str(gid)]
        last = g.sort_values("end_sec").iloc[-1]
        o["margin"] = None if pd.isna(last.margin_out) else int(last.margin_out)
        o["ot"] = bool(g.end_sec.max() > 2880)
        on, _ = onsets.get(gid, (None, set()))
        o["garbage_from"] = on
        if on is not None:
            o["reasons"].append(f"blowout {o['margin']:+d}, garbage time from minute {on}" if o["margin"] is not None else f"garbage time from minute {on}")
        elif o["margin"] is not None and abs(o["margin"]) >= BLOWOUT_MARGIN:
            o["reasons"].append(f"blowout {o['margin']:+d}")
        if o["ot"]:
            o["reasons"].append("overtime")
        f = fouls[fouls.game_id.astype(str) == str(gid)]
        o["fouls"] = {str(r.player_name): int(r.n) for r in f.itertuples()}
        for n, k in o["fouls"].items():
            if k >= FOUL_TROUBLE:
                o["reasons"].append(f"{n.split()[-1]} {k} fouls")
        cutoff = (on * 60) if on is not None else 2880
        for n, pg in g.groupby("player_name"):
            u = float(usual.get(str(n), 0.0))
            end = float(pg.end_sec.max()); mins = float(pg.minutes.sum())
            if u >= 15 and end <= cutoff - LEFT_EARLY_SEC and mins < LEFT_EARLY_SHARE * u:
                o["left_early"].append(str(n)); o["reasons"].append(f"{n.split()[-1]} left early ({mins:.0f} of {u:.0f} min)")
        o["odd"] = bool(o["reasons"])
    return out


REGULAR_MIN = 24.0           # a regular: averaged this many minutes (a starter's share) over the games he played among...
REGULAR_LOOKBACK = 5         # ...the team's previous games of the season (this many)...
REGULAR_PLAYED = 3           # ...having played at least this many of them
GARBAGE_SHADE_MIN = 6        # a game is "not close" when garbage time ran this many minutes or more (it began by minute 42)...
                             # ...or the final margin reached BLOWOUT_MARGIN; a lead that only opened in the last minutes left the rotation alone
GONE_EARLY_SHARE = LEFT_EARLY_SHARE   # a regular who left early counts when he played under this share of his season's minutes: the share the exit itself is judged by (at 0.5 a 35-minute starter gone after 19 was not shaded: 28 of 77 such games)


def _season_of(d) -> int:
    return d.year if d.month >= 10 else d.year - 1


def absent_regulars(box: pd.DataFrame, team: str) -> Dict[str, List[str]]:
    """
    {game_id: the team's regulars who did not play it}, from the box scores alone, as things stood on the day: a regular is a
    player who played REGULAR_PLAYED or more of the team's previous REGULAR_LOOKBACK games of that season at REGULAR_MIN or
    more minutes a game. Out injured, resting, suspended or just traded away: either way the minutes that night were handed
    out without him. The first games of a season (fewer than REGULAR_PLAYED before them) say nothing. Heaviest minutes first.
    """
    b = box[(box.team == team) & box.played]
    out: Dict[str, List[str]] = {}
    if b.empty:
        return out
    seasons = b.game_date.map(_season_of)
    for _, sb in b.groupby(seasons):
        order = [str(g) for g in sb[["game_date", "game_id"]].drop_duplicates().sort_values(["game_date", "game_id"]).game_id]
        mins = {str(gid): dict(zip(g.player_name, g.minutes.astype(float))) for gid, g in sb.groupby("game_id")}
        for i, gid in enumerate(order):
            prior = order[max(0, i - REGULAR_LOOKBACK):i]
            out[gid] = []
            if len(prior) < REGULAR_PLAYED:
                continue
            tally: Dict[str, List[float]] = {}
            for pg in prior:
                for n, m in mins[pg].items():
                    tally.setdefault(str(n), []).append(m)
            usual = {n: sum(ms) / len(ms) for n, ms in tally.items() if len(ms) >= REGULAR_PLAYED and sum(ms) / len(ms) >= REGULAR_MIN}
            out[gid] = sorted((n for n in usual if n not in mins[gid]), key=lambda n: -usual[n])
    return out


def games_without(box: pd.DataFrame, team: str, names: List[str]) -> List[dict]:
    """The team's games none of `names` (NBA name keys) played, newest first: [{game_id, date}]. A man counts as not playing
    when he has no minutes in the game's box score: out, not used, or not on the team yet."""
    mine = box[box.team == team]
    hit = set(mine[mine.played & mine.player_name.isin(list(names))].game_id.astype(str))
    games = mine.drop_duplicates("game_id").sort_values(["game_date", "game_id"], ascending=False)
    return [dict(game_id=str(g), date=str(d)[:10]) for g, d in zip(games.game_id, games.game_date) if str(g) not in hit]


def find_without(box: pd.DataFrame, team: str, names: List[str]) -> dict:
    """
    The most recent game the team played without every man named: {names (last names), sel (the keys), found, game_id,
    date, n (the games that match), relax}. When none matches, found is False, game_id None and `relax` lists, for each
    man left out of the condition, the most recent game without the others: [{drop, names, game_id, date, n}], newest
    first; empty when leaving any one man out matches no game either, or one man was named and he has played every game.
    """
    last = lambda n: str(n).split()[-1].title()   # noqa: E731
    games = games_without(box, team, names)
    out = dict(names=[last(n) for n in names], sel=list(names), found=bool(games), game_id=games[0]["game_id"] if games else None,
               date=games[0]["date"] if games else None, n=len(games), relax=[])
    if not games and len(names) > 1:
        for drop in names:
            rest = [n for n in names if n != drop]
            g = games_without(box, team, rest)
            if g:
                out["relax"].append(dict(drop=last(drop), names=[last(n) for n in rest], game_id=g[0]["game_id"], date=g[0]["date"], n=len(g)))
        out["relax"].sort(key=lambda x: x["date"], reverse=True)
    return out


def game_context(session: Session, box: pd.DataFrame, team: str) -> Dict[str, dict]:
    """
    Which of the team's played games are a picture of its usual rotation, for reading its history (the desk shades the rest:
    the played-game picker and every player's recent games). {game_id: {margin, not_close, garbage_from, ot, absent,
    left_early, injury, shade, tag, why}}:
      not_close   a blowout: garbage time ran GARBAGE_SHADE_MIN minutes or more (the stints, game_oddities) or the final
                  margin is BLOWOUT_MARGIN or more (the box score's points, so a game with no stints is still judged)
      injury      a regular did not play (absent_regulars) or a regular left early (game_oddities: his last exit
                  LEFT_EARLY_SEC before the end and before garbage time; here only a REGULAR_MIN player of the season
                  who played under GONE_EARLY_SHARE of his minutes: a bench player who sat the fourth is not an injury)
      shade       the css classes ("g-blow", "g-inj", both or ""), tag a few words for a list, why the full sentence
    Overtime is said in `why` and does not shade.
    """
    b = box[box.team == team]
    ids = [str(g) for g in b.game_id.unique()]
    if not ids:
        return {}
    pts = box[box.game_id.isin(set(b.game_id))].groupby(["game_id", "team"]).points.sum()
    margin: Dict[str, Optional[int]] = {}
    for gid, g in pts.groupby(level=0):
        us = g.get((gid, team)); them = [v for (_, t), v in g.items() if t != team]
        margin[str(gid)] = int(us - them[0]) if us is not None and len(them) == 1 and not pd.isna(us) and not pd.isna(them[0]) else None
    played = b[b.played]
    # each game is read against its own season's minutes (a player's role last season is not this season's)
    odd: Dict[str, dict] = {}; usual_of: Dict[str, Dict[str, float]] = {}
    for _, sb in played.groupby(played.game_date.map(_season_of)):
        usual = {str(n): float(m) for n, m in sb.groupby("player_name").minutes.mean().items()}
        gids = [str(g) for g in sb.game_id.unique()]
        usual_of.update({g: usual for g in gids})
        try:
            odd.update(game_oddities(session, team, gids, usual))
        except Exception:   # noqa: BLE001 - no stints or fouls table: the box score still says who was absent and by how much it ended
            pass
    absent = absent_regulars(box, team)
    game_min = {(str(g), str(n)): float(m) for g, n, m in zip(played.game_id, played.player_name, played.minutes)}
    last = lambda n: str(n).split()[-1].title()   # noqa: E731
    out: Dict[str, dict] = {}
    for gid in ids:
        o = odd.get(gid) or {}
        m = margin.get(gid) if margin.get(gid) is not None else o.get("margin")
        garbage = o.get("garbage_from")
        long_garbage = garbage is not None and (48 - int(garbage)) >= GARBAGE_SHADE_MIN
        not_close = bool(long_garbage or (m is not None and abs(m) >= BLOWOUT_MARGIN))
        gone = list(absent.get(gid) or [])
        usual = usual_of.get(gid) or {}
        left = [n for n in (o.get("left_early") or []) if usual.get(n, 0.0) >= REGULAR_MIN and game_min.get((gid, n), 0.0) < GONE_EARLY_SHARE * usual[n]]
        why, tag = [], []
        if not_close:
            why.append("not close: " + (f"{m:+d}" if m is not None else "a blowout") + (f", garbage time from minute {garbage}" if long_garbage else ""))
            tag.append("blowout" + (f" {m:+d}" if m is not None else ""))
        if gone:
            why.append("without " + ", ".join(last(n) for n in gone) + " (regular" + ("s" if len(gone) != 1 else "") + " who did not play)")
            tag.append("no " + ", ".join(last(n) for n in gone[:2]) + (f" +{len(gone) - 2}" if len(gone) > 2 else ""))
        if left:
            why.append(", ".join(last(n) for n in left) + " left early")
            tag.append(", ".join(last(n) for n in left[:2]) + " left early")
        if o.get("ot"):
            why.append("overtime")
        injury = bool(gone or left)
        out[gid] = dict(margin=m, not_close=not_close, garbage_from=garbage, ot=bool(o.get("ot")), absent=gone, left_early=left, injury=injury,
                        shade=" ".join(c for c, on in (("g-blow", not_close), ("g-inj", injury)) if on), tag=" · ".join(tag), why=" · ".join(why))
    return out


POOL_USUAL_MIN = 15.0        # a returner (available, not in the matched game) joins the pool when his usual minutes reach this
POOL_PLAYED_MIN = 5.0        # minutes in the matched game that put a player in its rotation


def last_game_pool(session: Session, team: str, available: Iterable[str], usual: Dict[str, float], before: Optional[date] = None,
                   since: Optional[date] = None, limit: int = 20) -> Optional[dict]:
    """
    The pool rule "last game": tonight's rotation is the rotation of the last ordinary game this group played together,
    minus anyone out tonight, plus the returners (available tonight, not in that game, usual minutes POOL_USUAL_MIN+).
    `available` = tonight's available players, `usual` = {player: usual minutes}. The matched game is the closest ordinary
    group match (lineup_matches / game_oddities / best_match) among the team's games with stints (`before` / `since`
    bound them: the backtest asks for the games known before the case's date). None when the team has no such game.
    Returns pool (set), base (the game's rotation still available), returners, dropped (available players left out),
    game_id, game_date, odd, reasons, match (the label pieces).
    """
    games = team_games(session, team, before=before, since=since, limit=limit)
    if not games:
        return None
    avail = [str(n) for n in available]
    tonight = {n: float(usual.get(n, 0.0)) for n in avail if float(usual.get(n, 0.0)) >= POOL_USUAL_MIN}
    played = played_sets(session, team, [g["game_id"] for g in games], min_minutes=POOL_PLAYED_MIN)
    matches = lineup_matches(games, played, tonight)
    odd = game_oddities(session, team, [g["game_id"] for g in games], usual)
    for m in matches:
        m.update(odd.get(str(m["game_id"]), {}))
    best = best_match(matches)
    if best is None:
        return None
    rotation = set(played.get(str(best["game_id"]), {}))
    base = sorted(n for n in rotation if n in avail)
    returners = sorted(n for n in avail if n not in rotation and float(usual.get(n, 0.0)) >= POOL_USUAL_MIN)
    pool = set(base) | set(returners)
    dropped = sorted(n for n in avail if n not in pool)
    return dict(pool=pool, base=base, returners=returners, dropped=dropped, game_id=str(best["game_id"]), game_date=str(best["game_date"]),
                odd=bool(best.get("odd")), reasons=list(best.get("reasons") or []), missing=best.get("missing") or {}, extra=best.get("extra") or {},
                exact=bool(best.get("exact")))


def best_match(matches: List[dict]) -> Optional[dict]:
    """The lowest score among the ordinary games, else the lowest overall; the newest game on ties (the list is newest first)."""
    if not matches:
        return None
    return min(matches, key=lambda m: (bool(m.get("odd")), m["score"]))


def last_game_grid(session: Session, team: str, before: Optional[date] = None, since: Optional[date] = None, game_id: Optional[str] = None) -> Optional[dict]:
    """
    The team's most recent game (or `game_id`) as a grid (index player, columns
    0..47; each stint runs from its start rounded to the nearest minute to its
    end rounded the same way; overtime is not on the grid), with the game id and
    date, and what each player really played: "minutes" (his stints added up in
    seconds, overtime included: the box score's number, which the cells only
    approximate, each edge being rounded and overtime having no column) and
    "overtime" (the part of it after regulation). None
    when the team has no stints (since `since`, when given: the desk asks for
    this season only).
    """
    if game_id:
        row = session.execute(text("select game_id, game_date from nba_stint where team = :t and game_id = :g limit 1").bindparams(t=team, g=str(game_id))).first()
    else:
        q = text("select game_id, game_date from nba_stint where team = :t" + (" and game_date < :d" if before else "") + (" and game_date >= :s" if since else "")
                 + " order by game_date desc, game_id desc limit 1")
        row = session.execute(q.bindparams(t=team, **({"d": before.isoformat()} if before else {}), **({"s": since.isoformat()} if since else {}))).first()
    if row is None:
        return None
    gid, gdate = row
    st = pd.read_sql(text("select player_name, start_sec, end_sec, minutes from nba_stint where game_id = :g and team = :t").bindparams(g=gid, t=team), session.get_bind())
    names = list(dict.fromkeys(st.player_name))
    grid = np.zeros((len(names), MINUTES), dtype=bool)
    # every boundary is cut at its nearest minute, so one substitution time moves the player going off and the player
    # coming on in the same column (the older "on if 30 seconds of the minute" rule put both on at an exact half minute
    # and let a swap straddle two columns: 102 columns without five on the floor over 50 team-games, 2026-10-24)
    for i, nm in enumerate(names):
        for a, b in zip(st[st.player_name == nm].start_sec, st[st.player_name == nm].end_sec):
            a_m = int(np.floor(float(a) / 60.0 + 0.5)); b_m = int(np.floor(min(float(b), 2880.0) / 60.0 + 0.5))
            for m in range(max(0, a_m), min(MINUTES, b_m)):          # a stint that rounds to nothing shows nothing (a forced cell made six on the floor)
                grid[i, m] = True
    g = pd.DataFrame(grid, index=names, columns=list(range(MINUTES)))
    g = g.loc[sorted(g.index, key=lambda n: -int(g.loc[n].sum()))]
    secs = (st.end_sec.astype(float) - st.start_sec.astype(float)).groupby(st.player_name).sum()
    ot = ((st.end_sec.astype(float).clip(lower=2880.0) - st.start_sec.astype(float).clip(lower=2880.0))).groupby(st.player_name).sum()
    return {"grid": g, "game_id": str(gid), "game_date": str(gdate), "minutes": {str(n): float(v) / 60.0 for n, v in secs.items()},
            "overtime": {str(n): float(v) / 60.0 for n, v in ot.items()}}


# ----------------------------------------------------------------------------- the mapping record (rotations/<team>.json)


def drawn_path(team: str) -> Path:
    return S.rotations_dir() / f"{team}.json"


def drawn_source(team: str) -> Optional[str]:
    """Where the team's mapping comes from: 'local' (mapped on this machine), 'published' (the producer's, pulled), or None."""
    if drawn_path(team).exists():
        return "local"
    if S.published_grid(team) is not None:
        return "published"
    return None


def save_drawn(team: str, grid: pd.DataFrame, note: str = "", locked: Optional[Iterable[str]] = None, fingerprint: Optional[dict] = None) -> Path:
    """
    The team's mapping record (Desk.map_team): the plan's grid as it stood when the team was mapped, `locked` the players
    held (every one with minutes; None = every row) and `fingerprint` what it was mapped against (availability, statuses,
    starters: desk.fingerprint); the desk compares it to the live pool and says "mapped" or "changed since mapped". The
    projection does not read it: the minutes are held by the pins Map sets. Records from the painted grid (before
    2026-11-17) have the same shape; their cells are no longer held.
    """
    p = drawn_path(team); p.parent.mkdir(parents=True, exist_ok=True)
    names = [str(n) for n in grid.index]
    p.write_text(json.dumps({"team": team, "saved_at": datetime.now().isoformat(timespec="seconds"), "note": note,
                             "players": names, "grid": [[int(x) for x in row] for row in grid[list(range(MINUTES))].values],
                             "locked": names if locked is None else [str(n) for n in locked if str(n) in names],
                             "fingerprint": fingerprint}, indent=0))
    return p


def load_drawn(team: str) -> Optional[pd.DataFrame]:
    """The saved mapping record as its grid; .attrs["locked"] names the players held, .attrs["fingerprint"] and ["saved_at"] what
    it was mapped against and when. This machine's own first, else the producer's published one (a consumer); .attrs["source"] says which."""
    p = drawn_path(team)
    if not p.exists():
        p = S.published_grid(team)
        if p is None:
            return None
    d = json.loads(p.read_text())
    g = pd.DataFrame(np.array(d["grid"], dtype=bool).reshape(len(d["players"]), MINUTES), index=d["players"], columns=list(range(MINUTES)))
    g.attrs["locked"] = list(d.get("locked", d["players"]))
    g.attrs["fingerprint"] = d.get("fingerprint"); g.attrs["saved_at"] = d.get("saved_at"); g.attrs["source"] = "local" if p == drawn_path(team) else "published"
    return g


def clear_drawn(team: str) -> bool:
    p = drawn_path(team)
    if p.exists():
        p.unlink(); return True
    return False


def drawn_minutes(team: str) -> Dict[str, float]:
    g = load_drawn(team)
    return minutes_of(g) if g is not None else {}




# ----------------------------------------------------------------------------- the stint-level sampler
DEFAULT_BOUNDARY_SD = {"star": 1.6, "starter": 2.2, "rotation": 3.0, "deep": 4.5}      # minutes, by minutes level
MARGIN_SD = 14.75               # final margin around the spread (team_minutes.json has the fitted value)
P_OT = 0.052
JITTER_SCALE = 1.6              # boundary jitter multiplier that puts the 10-90 band at ~80% coverage (January 2026 walk-forward)
# spread multipliers: January coverage by level (star 88%, rotation 74%) and the weaker history classes seen on 2026-10-21
SPREAD_MULT = {"star": 0.85, "starter": 1.0, "rotation": 1.15, "deep": 1.0, "same_team": 1.0, "new_team": 1.3, "no_history": 1.5}


def boundary_spreads(session: Session, players: Iterable[str], before: Optional[date] = None, n_games: int = 12) -> Dict[str, float]:
    """
    player -> the typical spread (sd, minutes) of his stint boundaries: for each
    stint number, the sd across his recent games of that stint's entry and exit
    minute, averaged over the stints he usually has. Players with under four
    games fall back to the level default by minutes.
    """
    names = [str(n) for n in players]
    if not names:
        return {}
    marks = ", ".join(f":n{i}" for i in range(len(names)))
    params = {f"n{i}": n for i, n in enumerate(names)}
    if before:
        params["d"] = before.isoformat()
    q = text(f"select game_id, game_date, player_name, stint_no, start_sec, end_sec, minutes from nba_stint where player_name in ({marks})"
             + (" and game_date < :d" if before else "") + " order by game_date, game_id").bindparams(**params)
    df = pd.read_sql(q, session.get_bind())
    out: Dict[str, float] = {}
    for name, g in df.groupby("player_name"):
        games = list(dict.fromkeys(g.game_id))[-n_games:]
        g = g[g.game_id.isin(games)]
        if len(games) < 4:
            continue
        # the spread per boundary that reproduces his game-to-game minutes sd: sd_total^2 = 2 x stints x sd_boundary^2
        per_game = g.groupby("game_id").agg(minutes=("minutes", "sum"), stints=("stint_no", "max"))
        sd_total = float(per_game.minutes.std(ddof=1)); n_st = float(per_game.stints.mean())
        if np.isfinite(sd_total) and n_st > 0:
            out[name] = float(np.clip(sd_total / np.sqrt(2.0 * n_st), 0.5, 6.0))
    return out


def default_spread(minutes: float) -> float:
    return DEFAULT_BOUNDARY_SD["star" if minutes >= 28 else "starter" if minutes >= 18 else "rotation" if minutes >= 9 else "deep"]


def sub_events(grid: pd.DataFrame) -> List[dict]:
    """The grid's substitutions: {minute, outs, ins} at every minute where the floor changes."""
    g = grid.values.astype(bool); names = list(grid.index)
    events = []
    for m in range(1, MINUTES):
        outs = [names[i] for i in range(len(names)) if g[i, m - 1] and not g[i, m]]
        ins = [names[i] for i in range(len(names)) if g[i, m] and not g[i, m - 1]]
        if outs or ins:
            events.append(dict(minute=m, outs=outs, ins=ins))
    return events


def garbage_threshold_minutes(minutes_left: float) -> float:
    from ivan.sports.nba.data_clean.pbp import garbage_threshold
    return garbage_threshold(minutes_left * 60.0)


def sample_worlds(grid: pd.DataFrame, spreads: Dict[str, float], n: int, rng: np.random.Generator, spread: Optional[float] = None,
                  p_out: Optional[Dict[str, float]] = None, margin: Optional[np.ndarray] = None, overtime: Optional[np.ndarray] = None,
                  margin_sd: float = MARGIN_SD, p_ot: float = P_OT, jitter_scale: Optional[float] = None, curve: Optional[pd.DataFrame] = None) -> dict:
    """
    n worlds of minutes from a rotation grid. Every substitution's time is jittered
    once per world (so the floor stays at five), a scratched player's stints go to
    the best substitute off the floor at those minutes, garbage time (the world's
    margin path crossing the threshold for the time left) sends the closers off for
    good and the garbage minutes to the end of the bench, and overtime adds five
    minutes to whoever is on the floor at the buzzer.
    Returns {"minutes": (n, k) in the grid's row order, "margin", "overtime", "garbage_at": (n,) minute or -1}.
    """
    jitter_scale = JITTER_SCALE if jitter_scale is None else float(jitter_scale)
    names = list(grid.index); k = len(names); idx = {nm: i for i, nm in enumerate(names)}
    G = grid.values.astype(bool)
    base = G.sum(axis=1).astype(float)
    if margin is None:
        margin = rng.normal(-(spread or 0.0), margin_sd, n)
    if overtime is None:
        overtime = (rng.random(n) < p_ot).astype(int)
    events = sub_events(grid)
    # each boundary is an event; a player's stint = (entry event or tip) .. (exit event or buzzer)
    bounds: List[Tuple[int, Optional[int], Optional[int]]] = []     # (player, entry event index or None, exit event index or None)
    entry_ev: Dict[int, Optional[int]] = {}
    for i in range(k):
        if G[i, 0]:
            entry_ev[i] = None
    for e_i, e in enumerate(events):
        for nm in e["outs"]:
            i = idx[nm]
            if i in entry_ev:
                bounds.append((i, entry_ev.pop(i), e_i))
        for nm in e["ins"]:
            entry_ev[idx[nm]] = e_i
    for i, e_i in entry_ev.items():
        bounds.append((i, e_i, None))
    sd_ev = np.array([jitter_scale * np.mean([spreads.get(nm, default_spread(base[idx[nm]])) for nm in e["outs"] + e["ins"]] or [2.0]) for e in events])
    t_ev = np.array([e["minute"] for e in events], dtype=float)
    T = t_ev[None, :] + rng.standard_normal((n, len(events))) * sd_ev[None, :] if events else np.zeros((n, 0))
    T = np.clip(T, 0.5, MINUTES - 0.5)
    minutes = np.zeros((n, k))
    # each player's boundaries in his own order (a jitter cannot put an exit before its entry)
    per_player: Dict[int, List[Tuple[Optional[int], Optional[int]]]] = {}
    for i, a, b in bounds:
        per_player.setdefault(i, []).append((a, b))
    for i, stints in per_player.items():
        cols = []
        for a, b in stints:
            cols.append(np.zeros(n) if a is None else T[:, a]); cols.append(np.full(n, float(MINUTES)) if b is None else T[:, b])
        B = np.sort(np.column_stack(cols), axis=1)
        minutes[:, i] = (B[:, 1::2] - B[:, 0::2]).sum(axis=1)
    # the sort can move a minute between players; every world goes back to 240 (overtime is added later)
    tot = minutes.sum(axis=1, keepdims=True)
    minutes = minutes * (ON_COURT * MINUTES) / np.maximum(tot, 1e-9)
    # scratches: a world where he is out hands each of his stints to the best substitute off the floor then
    avail = np.ones((n, k), dtype=bool)
    if p_out:
        for nm, p in p_out.items():
            if nm not in idx or not p:
                continue
            i = idx[nm]; outw = rng.random(n) < float(p)
            if not outw.any():
                continue
            avail[outw, i] = False
            lost = minutes[outw, i].copy(); minutes[outw, i] = 0.0
            for a, b in typical_stints(G[i].astype(float)):
                share = (b - a) / max(1.0, base[i])
                off = [j for j in range(k) if j != i and not G[j, a:b].any()]
                if not off:
                    off = [j for j in range(k) if j != i]            # a thin roster: whoever has the fewest minutes
                    pick = min(off, key=lambda j: base[j]) if off else None
                else:
                    pick = max(off, key=lambda j: (float(curve.loc[names[j], list(range(a, b))].mean()) if curve is not None and names[j] in curve.index else base[j] / MINUTES))
                if pick is None:
                    continue
                minutes[outw, pick] += lost * share
    # garbage time: the margin path is a bridge to the final margin; once it crosses the threshold for the time left,
    # the closers (starters / the five with the most minutes) are done and the end of the bench plays out the game
    closers = set(np.argsort(-base)[:5].tolist())
    garbage_at = np.full(n, -1)
    ms = np.arange(GARBAGE_FROM, MINUTES)
    frac = ms / MINUTES
    path_sd = margin_sd * np.sqrt(frac * (1 - frac))
    paths = margin[:, None] * frac[None, :] + rng.standard_normal((n, len(ms))) * path_sd[None, :]
    thr = np.array([garbage_threshold_minutes(MINUTES - m) for m in ms])
    hit = np.abs(paths) >= thr[None, :]
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    bench = [j for j in np.argsort(base) if j not in closers][:5]
    for w in np.flatnonzero(first >= 0):
        m0 = int(ms[first[w]]); garbage_at[w] = m0
        freed = 0.0
        for i in closers:
            if not avail[w, i]:
                continue
            on_after = float(G[i, m0:].sum())
            take = min(on_after, minutes[w, i]); minutes[w, i] -= take; freed += take
        takers = [j for j in bench if avail[w, j]]
        if takers and freed > 0:
            for j in takers:
                minutes[w, j] += freed / len(takers)
    # overtime: five extra minutes for whoever closes
    closers_at_end = [i for i in range(k) if G[i, MINUTES - 1]]
    if closers_at_end:
        for w in np.flatnonzero(overtime > 0):
            if garbage_at[w] < 0:
                for i in closers_at_end:
                    if avail[w, i]:
                        minutes[w, i] += 5.0 * overtime[w]
    minutes = np.clip(minutes, 0.0, 53.0)
    return {"minutes": minutes, "margin": margin, "overtime": overtime, "garbage_at": garbage_at, "names": names}

