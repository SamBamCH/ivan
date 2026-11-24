"""
ivan.sports.nba.projection.minutes_states

A player's minutes by the state of his night: he starts, he comes off the bench, or he does not play. One minutes number
per player (the pin) treats the three as one, and on the tip records it is wrong in a way that depends on the state: a man
off the bench pinned at 25 plays 22.6, a starter pinned at 27.5 plays 28.0, a starter pinned at 34 plays 32.2. This module
gives the stint draw (gamesim.stints.Context.side, config gamesim.minutes_states) what to steer to instead:

    centre      the minutes of a man who plays, given his state tonight: a + b x the pin + c x his own minutes in that
                state (the recency-weighted mean of his last games started, or off the bench); a + b x the pin when he
                has under MIN_GAMES games in the state. Fitted per state on the tip records against the box scores.
    dnp         the chance a man the plan has coming off the bench does not get on the floor, by his pin (a logistic).

The shape around the centre stays the stint draw's own (its spread is close to the real one at every quantile, tail audit
2026-11-24). Who starts is the mapping's five; a man who takes a scratched starter's place in a world is steered to his
centre as a starter in that world.

    fit(rows)                    the table from training rows
    training_rows(...)           one row per player per slate from each slate's first tip record and the box scores
    StateHistory(box)            every player's minutes by state before a day
    Targets.of(...)              tonight's centres and DNP chances for one team

The table is data/nba/models/minutes_states.json, written by scripts/nba/fit_minutes_states.py.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.paths import MODELS_DIR

TABLE_JSON = MODELS_DIR / "minutes_states.json"
STATES = ("start", "bench")
HALFLIFE = 8.0               # games in the state: the weight of a game halves this many games back
LOOKBACK_GAMES = 40          # a player's last games on file, within LOOKBACK_DAYS
LOOKBACK_DAYS = 400
MIN_GAMES = 3                # games in the state before his own minutes there are used
CENTRE_LO, CENTRE_HI = 1.0, 44.0
DNP_MAX = 0.9
Log = Callable[[str], None]


# ----------------------------------------------------------------------------- a player's minutes by state
class StateHistory:
    """Every player's box score rows (normalized name), for his minutes by state before a day."""
    def __init__(self, box: pd.DataFrame):
        b = box[["player_name", "game_date", "minutes", "starter", "played"]].copy()
        b["name"] = b.player_name.map(normalize_name)
        b = b.sort_values("game_date", kind="stable")
        self._by: Dict[str, tuple] = {nm: (np.asarray(g.game_date.values), g.minutes.fillna(0).values.astype(float), g.starter.values.astype(float) > 0, g.played.values.astype(bool))
                                      for nm, g in b.groupby("name", sort=False)}

    def at(self, name: str, day: Optional[date]) -> dict:
        """His weighted mean minutes in games started and in games off the bench (played), and the games behind each, before `day` (None: everything on file)."""
        out = dict(start=None, n_start=0, bench=None, n_bench=0)
        rec = self._by.get(name)
        if rec is None:
            return out
        days, mins, st, played = rec
        keep = np.ones(len(days), dtype=bool) if day is None else (days < day) & (days >= day - timedelta(days=LOOKBACK_DAYS))
        idx = np.flatnonzero(keep)[-LOOKBACK_GAMES:]
        if not len(idx):
            return out
        w = 0.5 ** (np.arange(len(idx))[::-1] / HALFLIFE)
        for key, mask in (("start", st[idx] & played[idx]), ("bench", ~st[idx] & played[idx])):
            if mask.any():
                out[key] = float(np.average(mins[idx][mask], weights=w[mask])); out["n_" + key] = int(mask.sum())
        return out


# ----------------------------------------------------------------------------- the table
def load_table(path: Path = TABLE_JSON) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def save_table(table: dict, path: Path = TABLE_JSON) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(table, indent=1))
    return Path(path)


def centre(table: dict, state: str, pin: float, own: Optional[float], n_own: int) -> float:
    """The minutes of a man who plays, given his state: the pin shrunk toward his own minutes in that state."""
    t = table["centre"][state]
    if own is not None and n_own >= int(table.get("min_games", MIN_GAMES)):
        a, b, c = t["own"]
        v = a + b * pin + c * own
    else:
        a, b = t["pin"]
        v = a + b * pin
    return float(np.clip(v, CENTRE_LO, CENTRE_HI))


def dnp_chance(table: dict, pin: float) -> float:
    """P(a man the plan has off the bench does not get on the floor), by his pin."""
    a, b = table["dnp"]
    return float(np.clip(1.0 / (1.0 + np.exp(-(a + b * pin))), 0.0, DNP_MAX))


def _ols(X: np.ndarray, y: np.ndarray) -> List[float]:
    return [float(v) for v in np.linalg.lstsq(X, y, rcond=None)[0]]


def _logit(x: np.ndarray, y: np.ndarray, rounds: int = 50) -> List[float]:
    """P(y) = sigmoid(a + b x) by Newton steps (one feature; a tiny ridge keeps a separable sample finite)."""
    X = np.c_[np.ones(len(x)), x]; w = np.zeros(2)
    for _ in range(rounds):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        g = X.T @ (p - y) + 1e-4 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + 1e-4 * np.eye(2)
        step = np.linalg.solve(Hm, g); w = w - step
        if np.abs(step).max() < 1e-8:
            break
    return [float(w[0]), float(w[1])]


def fit(rows: pd.DataFrame, min_games: int = MIN_GAMES) -> dict:
    """
    rows: one per player-game with pin (> 0), state (the plan's: 'start' / 'bench'), minutes (real, 0 = did not play), own
    (his minutes in that state before the day, NaN without), n_own. The centres are fitted on the rows that played; the DNP
    chance on the plan's bench rows.
    """
    d = rows[rows.pin > 0].copy()
    pl = d[d.minutes > 0]
    table = dict(version=1, min_games=int(min_games), halflife=HALFLIFE, rows=int(len(d)), slates=int(d.slate.nunique()) if "slate" in d else None,
                 days=[str(d.day.min()), str(d.day.max())] if "day" in d and len(d) else None, centre={}, sd={})
    for st in STATES:
        a = pl[pl.state == st]
        has = a[(a.n_own >= min_games) & a.own.notna()]
        if len(a) < 30 or len(has) < 30:
            raise ValueError(f"too few rows to fit the '{st}' state ({len(a)} played, {len(has)} with their own minutes in it)")
        c_pin = _ols(np.c_[np.ones(len(a)), a.pin], a.minutes.values)
        c_own = _ols(np.c_[np.ones(len(has)), has.pin, has.own], has.minutes.values)
        table["centre"][st] = dict(pin=c_pin, own=c_own, n=int(len(a)), n_own=int(len(has)))
        table["sd"][st] = float((has.minutes - (c_own[0] + c_own[1] * has.pin + c_own[2] * has.own)).std())
    b = d[d.state == "bench"]
    table["dnp"] = _logit(b.pin.values.astype(float), (b.minutes <= 0).values.astype(float))
    table["dnp_rate"] = float((b.minutes <= 0).mean())
    return table


def predict(table: dict, rows: pd.DataFrame) -> np.ndarray:
    return np.array([centre(table, r.state, float(r.pin), None if pd.isna(r.own) else float(r.own), int(r.n_own)) for r in rows.itertuples()])


def planned_starters(pins: Sequence[float], first: Sequence[bool]) -> np.ndarray:
    """The five the draw has at the tip: the mapping's (first cell of the grid row) first, then by minutes (gamesim.stints.Context.side's rule)."""
    pins = np.asarray(pins, dtype=float); first = np.asarray(first, dtype=bool)
    order = np.lexsort((-pins, ~first))
    out = np.zeros(len(pins), dtype=bool); out[order[:5]] = True
    return out


def training_rows(session, since: Optional[str] = None, until: Optional[str] = None, root: Optional[Path] = None, log: Log = print) -> pd.DataFrame:
    """One row per player with a pin in each slate's first tip record: slate, day, team, player, pin, state, minutes (real), own, n_own."""
    from ivan.sports.nba import slates as S
    from ivan.sports.nba.backtest import tips as T
    from ivan.sports.nba.projection import history as H
    box = H.load_box_scores(session)
    hist = StateHistory(box)
    box = box.assign(name=box.player_name.map(normalize_name))
    real = {(nm, d): float(m or 0.0) for nm, d, m in zip(box.name, box.game_date, box.minutes.fillna(0))}
    teams_played = set(zip(box.team, box.game_date))
    rows = []
    base = Path(root) if root else S.SLATES_DIR
    for dg in sorted(int(p.name) for p in base.iterdir() if p.name.isdigit()):
        tips = T.tips_of(dg, root)
        if not tips:
            continue
        day = tips[0].date()
        if (since and str(day) < since) or (until and str(day) > until):
            continue
        rec = T.read_tip(dg, tips[0], root)
        if not rec:
            continue
        by_team: Dict[str, list] = {}
        for p in rec["players"]:
            if p.get("team") and float(p.get("minutes_proj") or 0.0) > 0:
                by_team.setdefault(str(p["team"]), []).append(p)
        n0 = len(rows)
        for team, ps in by_team.items():
            if (team, day) not in teams_played:          # the game was not played (or its box score is not on file)
                continue
            pins = [float(p["minutes_proj"]) for p in ps]
            first = [bool(p["rotation_cells"][0]) if isinstance(p.get("rotation_cells"), list) and p["rotation_cells"] else str(p.get("starter") or "") in ("confirmed", "expected")
                     for p in ps]
            st = planned_starters(pins, first)
            for p, pin, s in zip(ps, pins, st):
                nm = normalize_name(str(p["name"])); state = "start" if s else "bench"
                h = hist.at(nm, day)
                rows.append(dict(slate=dg, day=day, team=team, player=nm, pin=pin, state=state, minutes=real.get((nm, day), 0.0), own=h[state] if h[state] is not None else np.nan,
                                 n_own=h["n_" + state]))
        log(f"slate {dg} {day}: {len(rows) - n0} players")
    return pd.DataFrame(rows)


def leave_one_slate_out(rows: pd.DataFrame, min_games: int = MIN_GAMES) -> pd.DataFrame:
    """The centre against the pin on slates the fit did not see: per state and pin band, MAE and bias of each over the players who played."""
    out = []
    for s in sorted(rows.slate.unique()):
        tr, te = rows[rows.slate != s], rows[(rows.slate == s) & (rows.minutes > 0) & (rows.pin > 0)].copy()
        if not len(te):
            continue
        te["centre"] = predict(fit(tr, min_games), te)
        out.append(te)
    d = pd.concat(out, ignore_index=True)
    d["band"] = pd.cut(d.pin, [0, 12, 22, 30, 99], labels=["up to 12", "12-22", "22-30", "30+"])
    g = d.groupby(["state", "band"], observed=True)
    card = g.apply(lambda x: pd.Series(dict(n=len(x), pin=x.pin.mean(), centre=x.centre.mean(), real=x.minutes.mean(), pin_mae=(x.pin - x.minutes).abs().mean(), pin_bias=(x.pin - x.minutes).mean(),
                                            centre_mae=(x.centre - x.minutes).abs().mean(), centre_bias=(x.centre - x.minutes).mean())), include_groups=False).reset_index()
    tot = d.groupby("state").apply(lambda x: pd.Series(dict(band="all", n=len(x), pin=x.pin.mean(), centre=x.centre.mean(), real=x.minutes.mean(), pin_mae=(x.pin - x.minutes).abs().mean(),
                                                            pin_bias=(x.pin - x.minutes).mean(), centre_mae=(x.centre - x.minutes).abs().mean(), centre_bias=(x.centre - x.minutes).mean())),
                                   include_groups=False).reset_index()
    return pd.concat([card, tot], ignore_index=True)


# ----------------------------------------------------------------------------- tonight
class Targets:
    """The table and the history as of a day: what the stint draw asks for a team."""
    def __init__(self, table: dict, history: StateHistory, day: Optional[date] = None):
        self.table = table; self.history = history; self.day = day

    @classmethod
    def build(cls, session, as_of: Optional[date] = None, path: Path = TABLE_JSON) -> Optional["Targets"]:
        """None when the table has not been fitted (the draw then steers to the pins as before)."""
        table = load_table(path)
        if table is None:
            return None
        from ivan.sports.nba.projection import history as H
        return cls(table, StateHistory(H.load_box_scores(session)), as_of)

    def of(self, names: Iterable[str], pins: Sequence[float], starter: Sequence[bool]) -> dict:
        """
        Per player (arrays in the order given): centre (his minutes when he plays, in the plan's state), as_starter (the same
        were he to start), dnp (the chance he does not get on the floor: 0 for the five at the tip). A player without a pin
        (0 minutes: a fringe man) keeps 0 in all three; the draw handles him as before.
        """
        names = list(names); pins = np.asarray(pins, dtype=float); starter = np.asarray(starter, dtype=bool)
        ctr = np.zeros(len(names)); as_st = np.zeros(len(names)); dnp = np.zeros(len(names))
        for i, nm in enumerate(names):
            if pins[i] <= 0:
                continue
            h = self.history.at(nm, self.day)
            as_st[i] = centre(self.table, "start", pins[i], h["start"], h["n_start"])
            ctr[i] = as_st[i] if starter[i] else centre(self.table, "bench", pins[i], h["bench"], h["n_bench"])
            dnp[i] = 0.0 if starter[i] else dnp_chance(self.table, pins[i])
        return dict(centre=ctr, as_starter=as_st, dnp=dnp)
