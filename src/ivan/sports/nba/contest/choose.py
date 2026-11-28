# src/ivan/sports/nba/contest/choose.py
"""
Pick lineups for one contest from its simulation results. The numerics are
ivan.core.chooser (shared with NFL); this module reads the NBA rows.

greedy     a greedy blend of quality (cash % and average ROI, weighted) and
           diversity (distance between lineups' simulated point traces).
portfolio  judge the book, not the lineup: the greedy adds the lineup that most
           raises the book's log utility summed over simulated worlds
           (ivan.core.portfolio), so the picks spread across outcomes.
slate      the whole slate as one book in dollars (choose_slate,
           ivan.core.slate_book): every contest of the entries file chosen in
           one pass from one bankroll; the candidates are (contest, lineup)
           pairs carrying fee x ROI per world, the worlds the sim run's one
           shared draw (contest.simulate.slate_draw), so world w is the same
           games in each contest. Needs every contest's sim report to say
           contest.draw == "slate" (one sim run over the whole entries file).

The candidates are every lineup the sim scored (contest.results: nothing is
cut before the choice). The rows a method ranks on are the run's ROI estimate
(chooser.estimate_rows, weights roi_estimate): "shrunk" pulls every row toward
the pool by its standard error, "raw" is the sim's own, "swing" believes only
weights["swing"] of each lineup's simulated swing around its median. Each
pick's claim carries both the estimate (avg_roi) and the sim's own
(avg_roi_raw).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.spatial.distance import pdist, squareform
from sqlalchemy.orm import Session

from ivan.core.chooser import (DEFAULT_ROI_ESTIMATE, DEFAULT_SWING, SampledDistances, cross_fit_book, estimate_rows, fill_stats, pick_greedy,
                               quality_features)
from ivan.core.portfolio import DEFAULT_BANKROLL, MIN_BANKROLL, book_summary, pick_portfolio
from ivan.core.slate_book import DEFAULT_BANKROLL_DOLLARS, ContestCandidates, bankroll_dollars_of, choose_book  # noqa: F401  (the slate as one book)
from ivan.core.utils import coerce_player_ids
from ivan.sports.nba.contest import results as RS
from ivan.sports.nba.models import ContestSimReport, Lineup, NBAPlayer

METHODS = ("greedy", "portfolio", "slate")
DEFAULT_METHOD = "slate"
DEFAULT_WEIGHTS = {"cash_pct": 0.5, "avg_roi_win": 0.5, "diversity_lambda": 0.1, "method": DEFAULT_METHOD, "bankroll": DEFAULT_BANKROLL,
                   "bankroll_dollars": None,      # None: read from our results (ivan.core.bankroll)
                   "roi_estimate": DEFAULT_ROI_ESTIMATE, "swing": DEFAULT_SWING}     # the rows the chooser ranks on (chooser.estimate_rows)


def method_of(weights: dict) -> str:
    m = str(weights.get("method") or DEFAULT_METHOD).strip().lower()
    if m not in METHODS:
        raise ValueError(f"unknown chooser method {m!r}; expected one of {METHODS}")
    return m


def bankroll_of(weights: dict) -> float:
    return max(MIN_BANKROLL, float(weights.get("bankroll") or DEFAULT_BANKROLL))


def _candidates(session: Session, contest_id: int, roi_filter: bool):
    """
    The contest's simulated lineups (contest.results.load: every candidate the
    sim scored), filtered: optionally (greedy, big pool) those with mean ROI
    >= 0, then those still in the lineup table whose players are all still on
    the slate, then one per composition. Returns (results or None, n_results,
    n_after_roi, n_valid, missing_player_ids).
    """
    res = RS.load(session, contest_id)
    if res is None or not len(res.lineup_ids):
        return None, 0, 0, 0, []
    n_results = len(res.lineup_ids)
    if roi_filter and n_results > 5000:
        res = res.take(np.flatnonzero(res.payout.mean(axis=1) >= res.fee))
    n_after_roi = len(res.lineup_ids)
    if not n_after_roi:
        return None, n_results, 0, 0, []
    pids_of: Dict[int, list] = {}
    ids = [int(i) for i in res.lineup_ids]
    for i in range(0, len(ids), 900):
        for lid, raw in session.query(Lineup.id, Lineup.player_ids_list).filter(Lineup.id.in_(ids[i:i + 900])).all():
            pids_of[int(lid)] = coerce_player_ids(raw)
    all_pids = {p for v in pids_of.values() for p in v}
    existing = {pid for (pid,) in session.query(NBAPlayer.id).filter(NBAPlayer.id.in_(list(all_pids))).all()} if all_pids else set()
    missing_players = sorted(all_pids - existing)
    keep, seen, n_valid = [], set(), 0
    for k, lid in enumerate(ids):
        pl = pids_of.get(lid)
        if pl is None or (set(pl) - existing):
            continue
        n_valid += 1
        comp = tuple(sorted(pl))
        if comp not in seen:
            seen.add(comp); keep.append(k)
    return (res.take(keep) if keep else None), n_results, n_after_roi, n_valid, missing_players


def choose_lineup_ids(session: Session, weights: dict, num_lineups: int, contest_id: int, stats: Optional[dict] = None) -> List[int]:
    """
    Select `num_lineups` lineup ids for the contest. weights: method, cash_pct,
    avg_roi_win, diversity_lambda, bankroll (see DEFAULT_WEIGHTS). `stats`,
    when a dict, is filled with the selection's summary.
    """
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    method = method_of(weights)
    if method == "slate":
        raise ValueError("the slate method chooses every contest at once: use choose_slate (contest.export.choose_entries does)")
    res, n_results, n_after_roi, n_valid, missing_players = _candidates(session, contest_id, roi_filter=method == "greedy")
    N = 0 if res is None else len(res.lineup_ids)
    if N == 0:
        _fill(stats, n_results, n_after_roi, n_valid, 0, [], [], [], weights, len(missing_players))
        return []

    roi_raw = res.roi
    fpts_matrix = np.asarray(res.fpts, dtype=float)
    roi_matrix, shrink = estimate_rows(roi_raw, fpts_matrix, weights)
    raw, q, w_feat, (mins, maxs) = quality_features((res.payout > 0).mean(axis=1), roi_matrix, weights)

    lam = float(weights.get("diversity_lambda", 0.5))
    num_lineups = min(int(num_lineups), N)
    bankroll = bankroll_of(weights)
    ids = [int(i) for i in res.lineup_ids]
    if method == "portfolio":
        selected, trace = pick_portfolio(roi_matrix, num_lineups, bankroll, q=q, lineup_ids=ids)
        top_q = [int(i) for i in np.argsort(-q)[:num_lineups]]
        dist_mat = SampledDistances(fpts_matrix, keep=set(selected) | set(top_q))
    else:
        dist_mat = squareform(pdist(fpts_matrix, metric="euclidean"))
        dist_mat = (dist_mat - dist_mat.min()) / (dist_mat.max() - dist_mat.min() + 1e-6)
        selected, trace = pick_greedy(q, dist_mat, lam, num_lineups, lineup_ids=ids)
        top_q = [int(i) for i in np.argsort(-q)[:num_lineups]]
    book = {"method": method, "bankroll": bankroll, "shrinkage": shrink,
            "chosen": book_summary(roi_matrix[selected]), "top_quality": book_summary(roi_matrix[top_q]),
            "chosen_unshrunk": book_summary(roi_raw[selected]),
            "cross_fit": cross_fit_book(method, roi_raw, num_lineups, bankroll, lam, dist_mat if method != "portfolio" else None, w_feat,
                                        fpts_matrix=fpts_matrix, weights=weights)}
    _fill(stats, n_results, n_after_roi, n_valid, N, raw[top_q], raw[selected], selected, weights, len(missing_players),
          by_lineup={ids[i]: {"cash_pct": float(raw[i, 0]), "avg_roi": float(raw[i, 1]), "avg_roi_raw": float(roi_raw[i].mean())} for i in selected}, book=book, trace=trace)
    return [ids[i] for i in selected]


def _fill(stats, n_results, n_after_roi, n_valid, n_unique, top_raw, sel_raw, selected, weights, n_missing, by_lineup=None, book=None, trace=None):
    fill_stats(stats, n_results, n_after_roi, n_valid, n_unique, top_raw, sel_raw, selected, weights, n_missing,
               by_lineup=by_lineup, book=book if book is not None else {}, trace=trace)


# ------------------------------------------------------------------------------ the slate as one book
def shared_worlds(session: Session, contest_ids: Sequence[int]) -> dict:
    """
    Check that the contests' sim reports come from one run's shared draw
    (contest.draw == "slate", contest.simulate.slate_draw) with one seed, so
    world w is the same games in each. Raises ValueError when they do not;
    returns what was shared.
    """
    draws, seeds, missing = set(), set(), []
    for cid in contest_ids:
        rep = session.get(ContestSimReport, int(cid))
        r = (rep.report or {}) if rep else None
        if not r:
            missing.append(str(cid))
            continue
        draws.add(str((r.get("contest") or {}).get("draw") or "contest"))
        seeds.add(r.get("seed"))
    if missing:
        raise ValueError("no sim report for contest " + ", ".join(missing) + ": simulate the slate first")
    if draws != {"slate"}:
        raise ValueError(f"the contests were not all simulated on the run's shared draw (contest.draw: {sorted(draws)}); "
                         "re-run the sim over the whole entries file so world w is the same games in every contest")
    if len(seeds) != 1:
        raise ValueError(f"the contests' sims carry {len(seeds)} different draw seeds; re-run the sim over the whole entries file")
    seed = seeds.pop()
    return {"method": "montecarlo", "draw": "slate" if seed is None else f"slate (seed {seed})"}


def _slate_candidates(session: Session, contest: dict) -> ContestCandidates:
    """One contest's simulated lineups as the shared slate book reads them (every candidate: the book wants the steady cashers too)."""
    res, n_results, n_after_roi, n_valid, missing = _candidates(session, int(contest["contest_id"]), roi_filter=False)
    n = 0 if res is None else len(res.lineup_ids)
    return ContestCandidates(contest_id=int(contest["contest_id"]), contest_name=str(contest["contest_name"]), fee=float(contest["fee"]),
                             slots=int(contest["entries"]), lineup_ids=[int(i) for i in res.lineup_ids] if n else [],
                             roi_raw=res.roi if n else np.zeros((0, 0), dtype=np.float32),
                             fpts=res.fpts if n else np.zeros((0, 0)),
                             cash=(res.payout > 0).mean(axis=1) if n else np.zeros(0),
                             counts=(n_results, n_after_roi, n_valid, n, len(missing)))


def choose_slate(session: Session, contests: Sequence[dict], weights: dict, log=None) -> dict:
    """
    Choose every contest of the slate as one book in dollars
    (ivan.core.slate_book.choose_book).

    contests: [{"contest_id", "contest_name", "entries", "fee"}], the entries
    file grouped by contest. weights: bankroll_dollars (the real bankroll),
    cash_pct / avg_roi_win (only for the quality shown beside the picks).
    Returns {"picks": {contest_id: [lineup_id, ...]}, "stats": {contest_id:
    stats as choose_lineup_ids fills them}, "book": the slate book}.
    """
    log = log or (lambda *_: None)
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    bankroll = bankroll_dollars_of(weights)
    ids = [int(c["contest_id"]) for c in contests]
    shared = shared_worlds(session, ids)
    cands = [_slate_candidates(session, c) for c in contests]
    out = choose_book(cands, bankroll, weights, shared=shared, log=log)
    return {"picks": dict(zip(ids, out["picks"])), "stats": dict(zip(ids, out["stats"])), "book": out["book"]}


def sim_roi_traces(session: Session, contest_id: int, lineup_ids, column: str = "roi") -> Dict[int, np.ndarray]:
    """lineup_id -> its per-simulation ROI (or payout / fpts) in this contest's results, as the sim scored it (contest.results.traces)."""
    return RS.traces(session, contest_id, lineup_ids, column)
