# src/ivan/sports/nba/projection/checks.py
"""
The draw against the desk: where the worlds the lineups are built on say something about a player the team page does not.

The page shows a man's minutes, his fantasy points and (in a hover) how often he sits. The draw holds three more numbers
nobody typed: what he scores in the worlds he plays, how long he plays in them, and what he scores a minute. When those
drift from the mapping the contest sim is working from a player the desk never showed (2026-12-02, Santi Aldama: 19 minutes
and 20.7 points on the page; in the draw, out of 41% of the worlds and 31 points in 21.5 minutes in the rest). This module
reads a team's projection store record (projection.store: the mapping, the World's draw, the per-world samples) and lists
every such player, loudest first:

  sits      a man with a points prop and no hand play chance out of SIT_PRICED or more of the worlds (the books do not post a
            line on a man who may not be used: 1.3% of them sat), or any rotation man out of SIT_ANY or more
  status    a questionable man with no hand play chance the draw has on the floor in 90%+ of the worlds
  level     his fantasy points in the worlds he plays against the mapping's (minutes x his per-minute rate) and against the
            public number (a history-built public number against his mean over every world): LEVEL_RATIO over either
  rate      his fantasy points a minute in the worlds he plays against the mapping's rate
  minutes   his minutes in the worlds he plays against the minutes on the page

    draw_checks(rec, pubs, typed_play, statuses)   [{level, kind, name, text, ...numbers}] for one store record
    slate_checks(pubs, typed_play, statuses)       team -> list, for every record in the loaded slate's store

The desk appends them to the team card's special considerations (desk.rows.RowsMixin.considerations);
scripts/nba/draw_check.py prints them for a slate. Nothing here changes a draw.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MIN_PLAN = 8.0           # players the plan has on the floor this long
SIT_PRICED = 0.10        # a priced man sitting this share of the worlds or more
SIT_ANY = 0.30           # any rotation man
LEVEL_RATIO = 1.25       # played-worlds fantasy points over the mapping's (or the public number) by this factor ...
LEVEL_MIN_GAP = 4.0      # ... and by at least this many points
RATE_RATIO = 1.25        # fantasy points a minute when he plays over the mapping's rate
MINUTES_GAP = 4.0        # minutes when he plays against the page's, either way
QUESTIONABLE = ("Q", "GTD", "D")
STATUS_PLAYS = 0.10      # a man with one of those statuses out of fewer of the worlds than this


def _num(row, key) -> Optional[float]:
    v = row.get(key) if row is not None else None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def draw_checks(rec: Optional[dict], pubs: Optional[Dict[str, float]] = None, typed_play: Optional[set] = None, statuses: Optional[Dict[str, str]] = None,
                all_nights: Optional[set] = None) -> List[dict]:
    """pubs: name -> the public projection (the pool's pub_fpts); typed_play: the names with a hand play chance (their sitting is the
    user's own number, not a surprise); statuses: name -> the DK injury status (a questionable man the draw almost always plays);
    all_nights: the names whose public number is a mean over every night (worlds.all_nights_pubs): set against his mean over
    every world, not over the worlds he plays."""
    if not rec or rec.get("samples") is None or rec.get("frame") is None:
        return []
    frame: pd.DataFrame = rec["frame"]; s = rec["samples"]; names = list(s.get("names") or [])
    pubs = pubs or {}; typed_play = typed_play or set(); statuses = statuses or {}; all_nights = all_nights or set()
    out: List[tuple] = []
    for name in frame.index:
        row = frame.loc[name]
        plan = _num(row, "minutes") or 0.0
        if plan < MIN_PLAN or name not in names or bool(row.get("fringe")):
            continue
        j = names.index(name)
        x = np.asarray(s["fpts"][:, j], dtype=float); m = np.asarray(s["minutes"][:, j], dtype=float)
        on = m > 0
        if not len(x) or not on.any():
            continue
        sat = float(1.0 - on.mean()); fp = float(x[on].mean()); mp = float(m[on].mean()); rate = float(x[on].sum() / max(m[on].sum(), 1e-9))
        fpm = _num(row, "fpm"); mapped = _num(row, "fpts_mean") or (plan * fpm if fpm else None); pub = pubs.get(name)
        priced = bool(row.get("priced")); who = name.title()
        base = dict(name=name, sat=sat, played_fpts=fp, played_minutes=mp, played_rate=rate, plan=plan, mapped=mapped, fpm=fpm, pub=pub, mean=float(x.mean()))
        if name not in typed_play and ((priced and sat >= SIT_PRICED) or sat >= SIT_ANY):
            why = "with a points prop posted" if priced else "of the rotation"
            out.append((sat + (1.0 if priced else 0.0), dict(base, level="warn" if priced else "info", kind="draw sits",
                        text=f"{who} ({why}) is out of {sat:.0%} of the worlds: his mean of {x.mean():.1f} is {fp:.1f} when he plays. Type a play% if you know.")))
        st = str(statuses.get(name) or "").strip().upper()
        if st in QUESTIONABLE and name not in typed_play and sat < STATUS_PLAYS:
            out.append((2.0 - sat, dict(base, level="warn", kind="draw status", text=f"{who} is {st} and in {1 - sat:.0%} of the worlds at {fp:.1f}: questionable men sat 46% of "
                                                                                    f"the time off the bench and 15% in the five. Type a play%.")))
        nights = name in all_nights
        ref = [(fp, v, lab, "in the worlds he plays") for v, lab in ((mapped, "the mapping"), (None if nights else pub, "the public number")) if v and v > 0]
        if nights and pub and pub > 0:
            ref.append((float(x.mean()), pub, "the public number (a mean over every night)", "over every world"))
        over = [(got / v, got, v, lab, where) for got, v, lab, where in ref if got >= LEVEL_RATIO * v and got - v >= LEVEL_MIN_GAP]
        if over:
            r, got, v, lab, where = max(over)
            out.append((r, dict(base, level="warn", kind="draw level", text=f"{who} scores {got:.1f} {where} against {v:.1f} from {lab} "
                                                                           f"({mp:.1f} minutes at {rate:.2f} a minute when he plays; the page has {plan:g} minutes).")))
        elif fpm and fpm > 0 and rate >= RATE_RATIO * fpm:
            out.append((rate / fpm, dict(base, level="info", kind="draw rate", text=f"{who} is drawn at {rate:.2f} fantasy points a minute when he plays, the mapping has {fpm:.2f}.")))
        if abs(mp - plan) >= MINUTES_GAP:
            out.append((abs(mp - plan) / 10.0, dict(base, level="info", kind="draw minutes", text=f"{who} plays {mp:.1f} minutes in the worlds he plays, the page has {plan:g}.")))
    order = {"warn": 0, "info": 1}
    return [d for _, d in sorted(out, key=lambda t: (order[t[1]["level"]], -t[0]))]


def slate_checks(pubs: Optional[Dict[str, float]] = None, typed_play: Optional[set] = None, statuses: Optional[Dict[str, str]] = None,
                 all_nights: Optional[set] = None) -> Dict[str, List[dict]]:
    """Every team with a record in the loaded slate's projection store."""
    from ivan.sports.nba import slates as S
    from ivan.sports.nba.projection import store as PSTORE
    out = {}
    d = S.store_dir()
    for f in sorted(d.glob("*.pkl")) if d.exists() else []:
        rec = PSTORE.load(f.stem)
        if rec is not None:
            out[f.stem] = draw_checks(rec, pubs, typed_play, statuses, all_nights)
    return out
