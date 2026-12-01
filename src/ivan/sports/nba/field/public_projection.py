# src/ivan/sports/nba/field/public_projection.py
"""
A replica of the public's projection (Stokastic, the provider the field model was built
on last season), from public inputs only: the books' player props and box-score history.
The field model uses it; our own projections never enter it.

Priced players   stok ~= PRICED_SCALE * prop_sum + PRICED_SHIFT, where prop_sum is the DK points
                 implied by the consensus prop means (projection.market.market_means): points + 1.25
                 rebounds + 1.5 assists + 0.5 threes + 2 (steals + blocks), minus 0.5 x history's turnovers
Partly priced    points priced, rebounds or assists not (a fill-in starter's props an hour before lock: the books post points
                 and rebounds for a big and no assists): the missing one is his history's rate of it per point x the prop
                 points, then the priced formula. Without this he fell to the unpriced ridge (2026-11-30, a $3,000 starter
                 at 8 public points, 49% owned)
Unpriced starter no points prop, Rotowire has him in tonight's five (expected or confirmed): source "starter". The ridge
                 below knows his past role alone, so a bench player starting for a man ruled out an hour before lock
                 stayed at his bench number (2026-11-30, 2% in our field, 38% owned). His public number is OUR projection
                 of him (the World's mean x worlds.OURS_AS_PUBLIC_SCALE, written by ingest._draw_games; the ridge until the first projection):
                 the one number we have that moves with tonight's news the minute it lands. Over 46 such starters
                 (2026-11-10 .. 11-30) our number followed their real ownership (r 0.62) where history's rate x a flat 28
                 minutes did not (0.24: it made chalk of every $3,000 starter)
Unpriced         a ridge on history-only fantasy points, salary, how often he starts, recent minutes

Fitted 2026-10-23 on 11 days of last season (2025-11-20 .. 2025-12-27; 1,363 player-days with a Stokastic
projection, historical props bought for those days): held out by day, the priced replica is within 1.13 pts
of Stokastic on average (bias 0.00, 761 player-days), the unpriced one within 3.05 (bias +0.03, 602). The raw
prop sum alone, unfitted, is within 1.60 (R^2 0.96): Stokastic is essentially the props where they exist.
"""
from __future__ import annotations

from datetime import date
from typing import Dict, Optional

import pandas as pd

from ivan.sports.nba.projection.history import HistoryState
from ivan.sports.nba.projection.market import market_means
from ivan.sports.nba.projection.rates import shrunk_rates
from ivan.sports.nba.scoring import DK_WEIGHTS, STATS

PRICED_SCALE, PRICED_SHIFT = 0.886, 3.57
UNPRICED = {"hist_fpts": 0.765, "salary_k": 1.852, "start_ewm": 1.009, "hist_min": 0.025}
UNPRICED_INTERCEPT = -4.96
PROP_WEIGHTS = {"points": 1.0, "rebounds": 1.25, "assists": 1.5, "fg3m": 0.5, "steals": 2.0, "blocks": 2.0}
CORE = ("points", "rebounds", "assists")
STARTER_LABELS = ("expected", "confirmed")      # nba_player.starter, Rotowire's five
SOURCES = ("props", "partial", "starter", "history")


def history_features(state_row: Optional[pd.Series], league_rates: Dict[str, float]) -> dict:
    rates = shrunk_rates(state_row, league_rates)
    fpm = sum(DK_WEIGHTS[k] * rates.get(k, 0.0) for k in STATS)
    if state_row is None:
        return dict(hist_min=0.0, hist_fpts=0.0, hist_tov=0.0, start_ewm=0.0, fpm=fpm, rates=rates)
    mins = float(state_row["min_ewm"]) * float(state_row["play_ewm"])
    return dict(hist_min=mins, hist_fpts=mins * fpm, hist_tov=mins * rates["turnovers"], start_ewm=float(state_row["start_ewm"]), fpm=fpm, rates=rates)


def fill_core(means: Dict[str, float], rates: Dict[str, float]) -> Optional[Dict[str, float]]:
    """The prop means with a missing rebounds or assists filled from history: his rate of it per point x the prop points. None
    when points are not priced (nothing to scale by) or nothing is missing."""
    missing = lambda k: means.get(k) is None or pd.isna(means.get(k))
    if missing("points") or not any(missing(k) for k in CORE) or not rates.get("points"):
        return None
    out = dict(means)
    for k in CORE:
        if missing(k):
            out[k] = float(means["points"]) * float(rates[k]) / float(rates["points"])
    return out


def prop_sum(means: Dict[str, float], hist_tov: float, hist: Optional[dict] = None) -> Optional[float]:
    """DK points implied by the prop means; None unless points, rebounds and assists are all priced. A missing minor market
    (threes, steals, blocks) counts as zero, as in the fit."""
    if any(means.get(k) is None or pd.isna(means.get(k)) for k in CORE):
        return None
    val = lambda k: 0.0 if means.get(k) is None or pd.isna(means.get(k)) else float(means[k])     # NaN is truthy: test it explicitly
    return float(sum(PROP_WEIGHTS[k] * val(k) for k in PROP_WEIGHTS) - 0.5 * hist_tov)


def project_detail(players: pd.DataFrame, odds: pd.DataFrame, history: HistoryState, on: date) -> pd.DataFrame:
    """
    players: rows with player_name (normalized) and salary, and `starter` (Rotowire's label) when the caller has it. odds: the
    props table (player, market, sportsbook, side, point, price). Returns pub and source (SOURCES) per player_name.
    """
    mm = market_means(odds).pivot(index="player", columns="stat", values="mean") if len(odds) else pd.DataFrame()
    st = history.before(on)
    labels = dict(zip(players.player_name, players.starter)) if "starter" in players else {}
    out = {}
    for r in players.itertuples():
        h = history_features(st.loc[r.player_name] if r.player_name in st.index else None, history.league_rates)
        means = mm.loc[r.player_name].to_dict() if r.player_name in mm.index else {}
        ps, source = prop_sum(means, h["hist_tov"]), "props"
        if ps is None:
            filled = fill_core(means, h["rates"])
            ps, source = (prop_sum(filled, h["hist_tov"]), "partial") if filled is not None else (None, "history")
        if ps is not None:
            out[r.player_name] = (PRICED_SCALE * ps + PRICED_SHIFT, source)
            continue
        x = dict(salary_k=float(r.salary) / 1000.0, **{k: h[k] for k in UNPRICED if k != "salary_k"})
        pub = max(0.0, UNPRICED_INTERCEPT + sum(UNPRICED[k] * x[k] for k in UNPRICED))
        if str(labels.get(r.player_name) or "").lower() in STARTER_LABELS:
            source = "starter"                              # the number is ours once the projection has run (module docstring)
        out[r.player_name] = (pub, source)
    return pd.DataFrame.from_dict(out, orient="index", columns=["pub", "source"]).astype({"pub": float})


def project(players: pd.DataFrame, odds: pd.DataFrame, history: HistoryState, on: date) -> pd.Series:
    """The public projection per player_name (project_detail's pub)."""
    return project_detail(players, odds, history, on)["pub"]
