# src/ivan/sports/nba/backtest/choosers.py
"""
Books of lineups scored in the real contests of past slates: what we entered next to what other ways of choosing from
the same pool would have entered (scripts/nba/compare_choosers.py). Read only: the slate's database is opened read-only,
nothing is written to a slate.

For each contest of a slate that has a final standings export and entries of ours, with N = our entries in it:

    entered        our N entries as DraftKings scored them (late swaps included): the ledger's number
    chosen         the N lineups the chooser gave them before lock (the newest chosen_entries.lineups file before lock),
                   scored without a late swap: the fair pair for the books below, which are not swapped either
    top_proj       the N lineups of the pool with the highest summed projection (ours, as it stood when the chooser ran)
    top_proj_cap   the same, no player in more than EXPOSURE_CAP of the N
    top_proj_tip   the N with the highest summed projection of ours as it stood at the first tip (the first tip record's
                   fpts_mean): later than the chooser ran, so it knows the late news, as top_pub does
    top_pub        the N with the highest summed public projection (the first tip record's pub_fpts); read it against
                   top_proj_tip, the same moment
    pool_random    N lineups of the pool at random, the mean of RANDOM_REPEATS draws: the pool's floor

A book is scored by taking our entries out of the export, putting the book in, and ranking and paying everyone again
(results.ranked_payouts: ties share the places they cover, so a copy of a field lineup splits with it). The field's points
are DraftKings'; a book lineup's points are its players' in the export's player table (the box score for a player nobody
drafted). `rescored` is the share of the field's entries whose points come back within 0.3 from the same table: the check
that names and points line up.

    load_slate(dg)                 the slate's pool, picks, projections and names (SlateData)
    compare_slate(dg)              one row per contest and book
    compare(dgs)                   every slate's rows, {"rows", "by_slate", "total", "paired", "skipped"}
    top_by(values, pool, n, cap)   the top-n rule itself (shared with the live projection chooser)
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from ivan.core import raw
from ivan.sports.nba import slates as S
from ivan.sports.nba.backtest import results as R
from ivan.sports.nba.data_clean.standings import export_is_final, parse_export
from ivan.sports.nba.names import normalize_name

SPORT = "nba"
BOOKS = ("entered", "chosen", "top_proj", "top_proj_cap", "top_proj_tip", "top_pub", "pool_random")
EXPOSURE_CAP = 0.6
RANDOM_REPEATS = 20
STAMP = re.compile(r"(\d{8}-\d{6})")
Log = Callable[[str], None]


# ----------------------------------------------------------------------------- the top-n rule
def top_by(values: np.ndarray, pool: np.ndarray, n: int, cap: Optional[float] = None) -> List[int]:
    """
    Row indices of the n lineups of `pool` (lineups x 8 player ids) with the highest `values`, one per composition. With
    `cap`, no player is in more than max(1, ceil(cap x n)) of them: the lineups are taken in order and one that would put a
    player over is passed by (so the book can come back short when the pool is too narrow).
    """
    n = int(n)
    if n <= 0 or len(pool) == 0:
        return []
    order = np.argsort(-np.asarray(values, dtype=float), kind="stable")
    limit = max(1, int(math.ceil(float(cap) * n))) if cap else None
    used: Counter = Counter(); seen = set(); out: List[int] = []
    for i in order:
        row = pool[i]
        key = tuple(sorted(int(p) for p in row))
        if key in seen:
            continue
        if limit is not None and any(used[p] >= limit for p in key):
            continue
        seen.add(key); out.append(int(i))
        if limit is not None:
            used.update(key)
        if len(out) == n:
            break
    return out


# ----------------------------------------------------------------------------- one slate's stored state
@dataclass
class SlateData:
    dg: int
    day: Optional[str]
    lock: Optional[datetime]
    lineup_ids: np.ndarray                       # (L,) the pool's lineup ids
    pool: np.ndarray                             # (L, 8) player ids
    name: Dict[int, str]                         # player id -> normalized name
    proj: Dict[int, float]                       # ours, when the chooser ran
    pub: Dict[int, float]                        # the public projection at the first tip
    proj_tip: Dict[int, float] = field(default_factory=dict)          # ours at the first tip
    proj_source: str = ""
    chosen: Dict[int, List[tuple]] = field(default_factory=dict)      # contest id -> the chooser's lineups (player ids)
    chosen_at: Optional[datetime] = None
    contests: Dict[int, dict] = field(default_factory=dict)           # contest id -> name, entry_fee, total_entries
    claims: Dict[int, dict] = field(default_factory=dict)             # contest id -> the chooser's claim (roi, cash, method)
    out_dir: Optional[Path] = None


def ro_session(path: Path) -> Session:
    """A session on a SQLite file opened read-only (nothing a past slate holds can be changed through it)."""
    eng = create_engine(f"sqlite:///file:{Path(path).resolve()}?mode=ro&uri=true", future=True)
    return sessionmaker(bind=eng, future=True)()


def _stamp_of(path: Path) -> Optional[datetime]:
    m = STAMP.search(path.name)
    return datetime.strptime(m.group(1), "%Y%m%d-%H%M%S") if m else None


def _newest_before(files: Iterable[Path], when: Optional[datetime]) -> Optional[Path]:
    """The newest stamped file at or before `when`; the oldest one when none is that early (or `when` is unknown: the newest)."""
    st = sorted(((t, f) for f in files if (t := _stamp_of(f)) is not None), key=lambda x: x[0])
    if not st:
        return None
    if when is None:
        return st[-1][1]
    before = [f for t, f in st if t <= when]
    return before[-1] if before else st[0][1]


def _ids(rawv) -> List[int]:
    v = json.loads(rawv) if isinstance(rawv, str) else rawv
    return [int(x) for x in (v or [])]


def _first_tip(sp: S.SlatePaths) -> List[dict]:
    tips = sorted(d for d in (sp.root / "tips").glob("*") if (d / "players.json").exists())
    if not tips:
        return []
    try:
        d = json.loads((tips[0] / "players.json").read_text())
    except (OSError, ValueError):
        return []
    return d if isinstance(d, list) else list(d.get("players") or [])


def load_slate(dg: int, root: Optional[Path] = None) -> SlateData:
    """Everything the comparison reads of one slate, from its directory. Raises ValueError when the slate has no pool."""
    sp = S.paths(int(dg), root)
    meta = S.read_meta(int(dg), root)
    lock = S.meta_time(meta, "lock")
    if not sp.db.exists():
        raise ValueError("no slate.sqlite")
    ses = ro_session(sp.db)
    try:
        rows = ses.execute(text("select id, player_ids_list from lineup where draft_group_id = :d or draft_group_id is null").bindparams(d=int(dg))).all()
        pool = [(int(i), _ids(r)) for i, r in rows]
        pool = [(i, p) for i, p in pool if len(p) == 8]
        if not pool:
            raise ValueError("no candidate pool (the lineup table is empty)")
        name = {int(i): normalize_name(str(n)) for i, n in ses.execute(text("select id, name from nba_player")).all() if n}
        try:
            for i, n in ses.execute(text("select player_id, name from lineup_pool where draft_group_id = :d").bindparams(d=int(dg))).all():
                name.setdefault(int(i), normalize_name(str(n)))
        except Exception:   # noqa: BLE001 - an older slate file without the table
            pass
        contests = {int(c): dict(contest_id=int(c), name=str(nm or ""), entry_fee=float(fee or 0.0), total_entries=int(tot or 0))
                    for c, nm, fee, tot in ses.execute(text("select contest_id, name, entry_fee, total_entries from historical_contest_information "
                                                            "where draft_group_id = :d").bindparams(d=int(dg))).all()}
    finally:
        ses.close()
    tip = _first_tip(sp)
    pub = {int(p["id"]): float(p["pub_fpts"]) for p in tip if p.get("id") is not None and p.get("pub_fpts")}
    for p in tip:
        if p.get("id") is not None and p.get("name"):
            name.setdefault(int(p["id"]), normalize_name(str(p["name"])))
    out = sp.output
    # the chooser's picks: the newest lineups file before lock
    chosen: Dict[int, List[tuple]] = {}; chosen_at = None
    f = _newest_before(out.glob("chosen_entries.lineups.*.csv"), lock)
    if f is not None:
        chosen_at = _stamp_of(f)
        by: Dict[tuple, List[int]] = defaultdict(list)
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    by[(int(r["contest_id"]), str(r["entry_id"]).strip())].append(int(r["player_id"]))
                except (KeyError, ValueError, TypeError):
                    continue
                if r.get("name"):
                    name.setdefault(int(r["player_id"]), normalize_name(str(r["name"])))
        for (cid, _), ids in by.items():
            if len(ids) == 8:
                chosen.setdefault(cid, []).append(tuple(sorted(ids)))
    # our projection as the chooser saw it: the newest projections file at or before the choose stamp, else the first tip record
    proj: Dict[int, float] = {}; src = ""
    pf = _newest_before((out / "projections").glob("projections.*.csv"), chosen_at or lock)
    if pf is not None:
        try:
            df = pd.read_csv(pf, usecols=["player_id", "fpts_mean"])
            proj = {int(i): float(v) for i, v in zip(df.player_id, df.fpts_mean) if pd.notna(v)}
            src = pf.name
        except (OSError, ValueError):
            proj = {}
    if not proj:
        proj = {int(p["id"]): float(p["fpts_mean"]) for p in tip if p.get("id") is not None and p.get("fpts_mean") is not None}
        src = "the first tip record" if proj else ""
    if not proj:
        raise ValueError("no projection on file (neither output/projections nor a tip record)")
    from ivan.sports.nba.backtest.slate import claims as _claims
    return SlateData(dg=int(dg), day=str(meta.get("day") or "")[:10] or None, lock=lock, lineup_ids=np.array([i for i, _ in pool], dtype=np.int64),
                     pool=np.array([p for _, p in pool], dtype=np.int64), name=name, proj=proj, pub=pub, proj_source=src, chosen=chosen,
                     proj_tip={int(p["id"]): float(p["fpts_mean"]) for p in tip if p.get("id") is not None and p.get("fpts_mean") is not None},
                     chosen_at=chosen_at, contests=contests, claims=_claims(contests.keys(), lock, out) if contests else {}, out_dir=out)


# ----------------------------------------------------------------------------- real points and the real field
def final_export(arts: Sequence[raw.RawArtifact]):
    """(entries, players, stamp) of the newest of a contest's exports that is final; None when none is."""
    for a in sorted(arts, key=lambda a: a.stamp, reverse=True):
        txt = raw.load(a.path, SPORT)
        if isinstance(txt, bytes):
            txt = txt.decode("utf-8", errors="replace")
        try:
            ent, side = parse_export(txt)
        except ValueError:
            continue
        if export_is_final(ent):
            return ent, side, a.stamp
    return None


def exports_by_contest(contest_ids: Iterable[int]) -> Dict[int, List[raw.RawArtifact]]:
    want = {str(int(c)) for c in contest_ids}
    out: Dict[int, List[raw.RawArtifact]] = defaultdict(list)
    for a in raw.index(SPORT):
        if a.kind == "dk/standings" and a.key in want:
            out[int(a.key)].append(a)
    return dict(out)


def box_points(day: Optional[str]) -> Dict[str, float]:
    """normalized name -> DraftKings points that day from the box scores (for a pool player no entry in the export drafted)."""
    if not day:
        return {}
    ses = ro_session(S.history_db_path())
    try:
        rows = ses.execute(text("select player_name, dk_fpts from nba_stats where substr(game_date, 1, 10) = :d").bindparams(d=str(day))).all()
    finally:
        ses.close()
    return {normalize_name(str(n)): float(v) for n, v in rows if n and v is not None}


def _vec(d: Dict[int, float], pool: np.ndarray) -> np.ndarray:
    """(L,) the sum over each lineup's players of d (a player without a value counts 0)."""
    ids = np.unique(pool)
    look = np.array([float(d.get(int(i), 0.0)) for i in ids])
    return look[np.searchsorted(ids, pool)].sum(axis=1)


def score_book(field_pts: np.ndarray, book_pts: np.ndarray, pay: np.ndarray, fee: float) -> dict:
    """The book put into the field: everyone ranked and paid again. pay must cover len(field) + len(book) places."""
    n = len(book_pts)
    if n == 0:
        return dict(n=0, fees=0.0, won=0.0, net=0.0, cashed=0, best_rank=None, payouts=np.zeros(0))
    allp = np.concatenate([np.asarray(field_pts, dtype=float), np.asarray(book_pts, dtype=float)])
    rank, won = R.ranked_payouts(allp, pay)
    w = won[-n:]
    return dict(n=n, fees=float(fee) * n, won=float(w.sum()), net=float(w.sum()) - float(fee) * n, cashed=int((w > 0).sum()),
                best_rank=int(rank[-n:].min()), payouts=w)


def _row(sd: SlateData, c: dict, book: str, s: dict, pts: np.ndarray, proj: float, pub: float, own: float, t1: float, t10: float, extra: Optional[dict] = None) -> dict:
    r = dict(slate=sd.dg, day=sd.day, contest_id=c["contest_id"], contest=c["name"], fee=c["entry_fee"], field=c.get("field"), book=book, n=s["n"],
             fees=s["fees"], won=s["won"], net=s["net"], roi=(s["net"] / s["fees"]) if s["fees"] else None, cashed=s["cashed"], best_rank=s["best_rank"],
             points=float(np.mean(pts)) if len(pts) else None, proj=proj, pub=pub, own=own,
             top1=float(np.mean(pts >= t1)) if len(pts) else None, top10=float(np.mean(pts >= t10)) if len(pts) else None)
    r.update(extra or {})
    return r


def compare_slate(dg: int, root: Optional[Path] = None, books: Sequence[str] = BOOKS, seed: int = 0, log: Log = lambda m: None,
                  payouts: Optional[Callable[[int, int], np.ndarray]] = None) -> List[dict]:
    """One row per contest and book for the slate. `payouts(contest id, places)` stands in for the slate's payouts table in tests."""
    sd = load_slate(dg, root)
    arts = exports_by_contest(sd.contests.keys())
    user = R.our_user()
    from ivan.sports.nba.backtest.slate import our_entry_ids
    ours_ids = our_entry_ids(sd.contests.keys(), sd.out_dir)
    box = box_points(sd.day)
    proj_l = _vec(sd.proj, sd.pool); pub_l = _vec(sd.pub, sd.pool) if sd.pub else None
    tip_l = _vec(sd.proj_tip, sd.pool) if sd.proj_tip else None
    name_proj = {sd.name[i]: v for i, v in sd.proj.items() if i in sd.name}
    name_pub = {sd.name[i]: v for i, v in sd.pub.items() if i in sd.name}
    row_of = {tuple(sorted(int(p) for p in r)): k for k, r in enumerate(sd.pool)}
    ses = ro_session(S.paths(dg, root).db) if payouts is None else None
    rows: List[dict] = []
    try:
        for cid in sorted(arts):
            got = final_export(arts[cid])
            if got is None:
                continue
            ent, side, stamp = got
            mine = R.ours_mask(ent, ours_ids.get(cid, set()), user)
            n = int(mine.sum())
            if n == 0:
                continue
            c = dict(sd.contests[cid], field=int(len(ent)))
            fee = float(c["entry_fee"])
            pay = payouts(cid, len(ent)) if payouts is not None else R.payout_table(ses, cid, len(ent))
            pts_all = ent.points.fillna(0).to_numpy(dtype=float)
            field_pts = pts_all[~mine]
            real = dict(box)
            real.update({normalize_name(str(nm)): float(v) for nm, v in zip(side.name, side.fpts) if pd.notna(v)})
            drafted = {normalize_name(str(nm)): float(v) for nm, v in zip(side.name, side.drafted_pct) if pd.notna(v)}
            re_pts = ent.names.map(lambda ns: sum(real.get(normalize_name(x), 0.0) for x in ns if x)).to_numpy(dtype=float)
            rescored = float(np.mean(np.abs(re_pts - pts_all) <= 0.3))
            t1 = float(np.quantile(field_pts, 0.99)) if len(field_pts) else 0.0
            t10 = float(np.quantile(field_pts, 0.90)) if len(field_pts) else 0.0
            real_l = _vec({i: real.get(nm, 0.0) for i, nm in sd.name.items()}, sd.pool)
            own_l = _vec({i: drafted.get(nm, 0.0) for i, nm in sd.name.items()}, sd.pool)
            claim = sd.claims.get(cid) or {}
            extra = dict(rescored=rescored, export=stamp, proj_source=sd.proj_source)

            def by_names(names_list) -> tuple:
                """(mean projection, mean public projection, mean real ownership) of lineups given as names."""
                ls = [[normalize_name(x) for x in ns if x] for ns in names_list]
                f = lambda d: float(np.mean([sum(d.get(x, 0.0) for x in l) for l in ls])) if ls else None      # noqa: E731
                return f(name_proj), (f(name_pub) if name_pub else None), f(drafted)

            def pool_book(idx: Sequence[int]) -> tuple:
                idx = np.asarray(idx, dtype=int)
                return (real_l[idx], float(proj_l[idx].mean()) if len(idx) else None, float(pub_l[idx].mean()) if pub_l is not None and len(idx) else None,
                        float(own_l[idx].mean()) if len(idx) else None)

            for book in books:
                if book == "entered":
                    p = pts_all[mine]
                    pr, pb, ow = by_names(ent.names[mine])
                    rows.append(_row(sd, c, book, score_book(field_pts, p, pay, fee), p, pr, pb, ow, t1, t10, extra))
                elif book == "chosen":
                    lus = sd.chosen.get(cid) or []
                    if not lus:
                        continue
                    idx = [row_of[l] for l in lus if l in row_of]
                    if len(idx) == len(lus):
                        p, pr, pb, ow = pool_book(idx)
                    else:                                              # a pick that is no longer in the pool: score it from its players
                        p = np.array([sum(real.get(sd.name.get(i, ""), 0.0) for i in l) for l in lus])
                        pr, pb, ow = by_names([[sd.name.get(i, "") for i in l] for l in lus])
                    rows.append(_row(sd, c, book, score_book(field_pts, p, pay, fee), p, pr, pb, ow, t1, t10, dict(extra, claimed_roi=claim.get("roi"), method=claim.get("method"),
                                                                                    chosen_at=sd.chosen_at.isoformat(timespec="minutes") if sd.chosen_at else None)))
                elif book in ("top_proj", "top_proj_cap", "top_proj_tip", "top_pub"):
                    vals = pub_l if book == "top_pub" else tip_l if book == "top_proj_tip" else proj_l
                    if vals is None:
                        continue
                    idx = top_by(vals, sd.pool, n, EXPOSURE_CAP if book == "top_proj_cap" else None)
                    p, pr, pb, ow = pool_book(idx)
                    rows.append(_row(sd, c, book, score_book(field_pts, p, pay, fee), p, pr, pb, ow, t1, t10, extra))
                elif book == "pool_random":
                    rng = np.random.default_rng([int(seed), int(cid)])
                    acc = defaultdict(list); allp = []
                    for _ in range(RANDOM_REPEATS):
                        idx = rng.choice(len(sd.pool), size=min(n, len(sd.pool)), replace=False)
                        p, pr, pb, ow = pool_book(idx)
                        s = score_book(field_pts, p, pay, fee)
                        for k in ("won", "net", "cashed"):
                            acc[k].append(s[k])
                        acc["proj"].append(pr); acc["pub"].append(pb if pb is not None else np.nan); acc["own"].append(ow); allp.append(p)
                    p = np.concatenate(allp)
                    s = dict(n=min(n, len(sd.pool)), fees=fee * min(n, len(sd.pool)), won=float(np.mean(acc["won"])), net=float(np.mean(acc["net"])),
                             cashed=float(np.mean(acc["cashed"])), best_rank=None)
                    pbm = float(np.nanmean(acc["pub"])) if pub_l is not None else None
                    rows.append(_row(sd, c, book, s, p, float(np.mean(acc["proj"])), pbm, float(np.mean(acc["own"])), t1, t10, extra))
            log(f"  {sd.dg} {cid} {c['name'][:44]:44s} ours {n:3d} of {len(ent):,}; names and points line up for {rescored:.1%} of the field")
    finally:
        if ses is not None:
            ses.close()
    return rows


# ----------------------------------------------------------------------------- many slates
def _agg(df: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    def one(g: pd.DataFrame) -> pd.Series:
        n = g.n.sum(); w = g.n / n if n else g.n
        mean = lambda col: float((g[col].astype(float) * w).sum()) if g[col].notna().all() and n else np.nan      # noqa: E731
        d = dict(contests=len(g), entries=int(n), fees=g.fees.sum(), won=g.won.sum(), net=g.net.sum(), roi=g.net.sum() / g.fees.sum() if g.fees.sum() else np.nan,
                 cash_rate=g.cashed.sum() / n if n else np.nan, points=mean("points"), proj=mean("proj"), own=mean("own"), top1=mean("top1"), top10=mean("top10"))
        d["claimed_roi"] = np.nan                                          # the chooser's own claim, fee-weighted (the `chosen` book only)
        if "claimed_roi" in g and g.claimed_roi.notna().any():
            k = g[g.claimed_roi.notna()]
            d["claimed_roi"] = float((k.claimed_roi.astype(float) * k.fees).sum() / k.fees.sum()) if k.fees.sum() else np.nan
        return pd.Series(d)
    return df.groupby(keys, sort=False).apply(one).reset_index()


def paired(df: pd.DataFrame, base: str = "chosen", draws: int = 10000, seed: int = 0) -> pd.DataFrame:
    """
    Each book against `base` over the contests both have, slates resampled with replacement: the gap in net dollars and in real
    points per entry, with the 5th and 95th percentile of the resampled gap and the share of resamples where the book is ahead.
    """
    rng = np.random.default_rng(seed)
    out = []
    b = df[df.book == base].set_index(["slate", "contest_id"])
    for book in [x for x in df.book.unique() if x != base]:
        a = df[df.book == book].set_index(["slate", "contest_id"])
        j = a.join(b, how="inner", lsuffix="_a", rsuffix="_b").reset_index()
        if j.empty:
            continue
        g = j.groupby("slate").apply(lambda x: pd.Series(dict(net=(x.net_a - x.net_b).sum(), fees=x.fees_b.sum(), n=x.n_b.sum(),
                                                               pts=((x.points_a - x.points_b) * x.n_b).sum()))).reset_index()
        k = len(g)
        idx = rng.integers(0, k, size=(int(draws), k))
        net = g.net.to_numpy()[idx].sum(axis=1)
        pts = g.pts.to_numpy()[idx].sum(axis=1) / np.maximum(g.n.to_numpy()[idx].sum(axis=1), 1)
        out.append(dict(book=book, vs=base, slates=k, contests=len(j), fees=float(g.fees.sum()), net_gap=float(g.net.sum()), net_lo=float(np.quantile(net, 0.05)),
                        net_hi=float(np.quantile(net, 0.95)), net_ahead=float((net > 0).mean()), slates_ahead=int((g.net > 0).sum()),
                        points_gap=float(g.pts.sum() / max(g.n.sum(), 1)), points_lo=float(np.quantile(pts, 0.05)), points_hi=float(np.quantile(pts, 0.95)),
                        points_ahead=float((pts > 0).mean())))
    return pd.DataFrame(out)


def compare(dgs: Optional[Iterable[int]] = None, since: Optional[str] = None, until: Optional[str] = None, root: Optional[Path] = None,
            books: Sequence[str] = BOOKS, seed: int = 0, log: Log = print) -> dict:
    """Every slate asked for (default: every held slate, optionally from `since` to `until` by day). A slate that cannot be compared is listed in `skipped` with the reason."""
    want = [int(d) for d in dgs] if dgs else sorted(S.held(root))
    rows: List[dict] = []; skipped = []
    for dg in want:
        day = str(S.read_meta(dg, root).get("day") or "")[:10]
        if (since and day and day < since) or (until and day and day > until):
            continue
        try:
            r = compare_slate(dg, root, books, seed, log)
        except ValueError as e:
            skipped.append(dict(slate=dg, day=day, why=str(e))); continue
        if not r:
            skipped.append(dict(slate=dg, day=day, why="no contest with a final export and entries of ours")); continue
        rows += r
        log(f"{dg} {day}: {len({x['contest_id'] for x in r})} contest(s)")
    df = pd.DataFrame(rows)
    if df.empty:
        return dict(rows=df, by_slate=df, total=df, paired=df, skipped=skipped)
    pr = paired(df, seed=seed)
    if {"top_pub", "top_proj_tip"} <= set(df.book):                    # ours against the public number at the same moment
        pr = pd.concat([pr, paired(df[df.book.isin(["top_pub", "top_proj_tip"])], base="top_proj_tip", seed=seed)], ignore_index=True)
    return dict(rows=df, by_slate=_agg(df, ["slate", "day", "book"]), total=_agg(df, ["book"]), paired=pr, skipped=skipped)


def report(out: dict) -> str:
    """The comparison as text: the books over every slate, each against the chooser's picks, then slate by slate."""
    df = out["rows"]
    if df.empty:
        return "nothing to compare" + "".join(f"\n  skipped {s['slate']} {s['day']}: {s['why']}" for s in out["skipped"])
    L = []
    money = lambda v: f"{v:+,.2f}"      # noqa: E731
    L.append(f"Books scored in the real contests: {df.slate.nunique()} slate(s) {df.day.min()} to {df.day.max()}, {df.contest_id.nunique()} contest(s)")
    L.append("Books other than `entered` are not late-swapped (a player ruled out after the chooser ran scores what he scored).")
    L.append("")
    L.append(f"{'book':13s} {'entries':>7s} {'fees':>9s} {'won':>9s} {'net':>10s} {'ROI':>7s} {'cash':>6s} {'points':>7s} {'proj':>6s} {'own':>6s} {'top 1%':>7s} {'top 10%':>8s} {'claimed':>8s}")
    for r in out["total"].itertuples():
        cl = f"{r.claimed_roi:+.0%}" if pd.notna(r.claimed_roi) else ""
        L.append(f"{r.book:13s} {int(r.entries):7d}{r.fees:9,.2f} {r.won:9,.2f} {money(r.net):>10s} {r.roi:+7.0%} {r.cash_rate:6.1%} {r.points:7.1f} {r.proj:6.1f} {r.own:6.0f} {r.top1:7.1%} {r.top10:8.1%} {cl:>8s}")
    L.append("")
    L.append("Book against book over the contests both have (slates resampled; 5th to 95th percentile of the gap):")
    for r in out["paired"].itertuples():
        L.append(f"  {r.book:13s} vs {r.vs:13s} net{money(r.net_gap):>10s} [{money(r.net_lo)} .. {money(r.net_hi)}], ahead in {r.net_ahead:.0%} of resamples and {r.slates_ahead} of {r.slates} slates; "
                 f"points per entry {r.points_gap:+.1f} [{r.points_lo:+.1f} .. {r.points_hi:+.1f}], ahead in {r.points_ahead:.0%}")
    L.append("")
    L.append("By slate (net dollars; real points per entry in brackets):")
    bs = out["by_slate"]
    books = [b for b in BOOKS if b in set(bs.book)]
    L.append(f"  {'slate':7s} {'day':10s} {'fees':>8s} " + " ".join(f"{b:>20s}" for b in books))
    for (dg, day), g in bs.groupby(["slate", "day"], sort=False):
        by = {r.book: r for r in g.itertuples()}
        fees = by[books[0]].fees if books[0] in by else float("nan")
        L.append(f"  {dg:<7d} {day:10s} {fees:8,.2f} " + " ".join((f"{money(by[b].net):>11s} [{by[b].points:6.1f}]" if b in by else " " * 20).rjust(20) for b in books))
    low = df[df.rescored < 0.98].drop_duplicates(["slate", "contest_id"])
    if len(low):
        L.append("")
        L.append("Contests where names and points line up for under 98% of the field (read their rows with care):")
        for r in low.itertuples():
            L.append(f"  {r.slate} {r.contest_id} {r.contest[:50]}: {r.rescored:.1%}")
    if out["skipped"]:
        L.append("")
        L.append("Skipped:")
        for s in out["skipped"]:
            L.append(f"  {s['slate']} {s['day']}: {s['why']}")
    return "\n".join(L)
