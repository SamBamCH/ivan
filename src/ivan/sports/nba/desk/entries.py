"""
Our entries of a slate as they stand now: one lineup per DraftKings entry, from whatever wrote it last.

Three things write an entry's lineup on this machine, each with its own time:

    choose        output/chosen_entries.lineups.<stamp>.csv   the lineups the chooser gave the entries (the run's stamp)
    entries file  input/entries.csv                           DraftKings' own export, uploaded to the desk (the file's time):
                                                              what the entries hold on DraftKings when it was downloaded
    late swap     output/lateswap.<stamp>.json                the swap's report: an improved entry's new lineup (its stamp)

`latest_entries` lays them over each other oldest first, entry by entry, so every entry shows the newest lineup anything
gave it: before lock the chooser's (the entries file uploaded before the choose holds reservations or older lineups), after
a late swap the swapped lineups, and after the next download of the entries file DraftKings' own word again. A swap that
covered some contests only changes those contests' entries.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from ivan.sports.nba import slates as S

SOURCES = {"choose": "chosen", "file": "entries file", "swap": "late swap"}


def _stamp_time(stamp: str) -> Optional[datetime]:
    try:
        return datetime.strptime(str(stamp), "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def _key(entry_id) -> str:
    s = str(entry_id).strip()
    return s[:-2] if s.endswith(".0") else s


def _from_choose(out_dir: Path, mine: Optional[set]) -> Optional[dict]:
    for classic in sorted(out_dir.glob("chosen_entries.classic.*.csv"), reverse=True):
        stamp = classic.name.split(".")[2]
        lu = out_dir / f"chosen_entries.lineups.{stamp}.csv"
        when = _stamp_time(stamp)
        if not lu.exists() or when is None:
            continue
        try:
            L = pd.read_csv(lu)
        except Exception:   # noqa: BLE001 - a half-written file: the run before it
            continue
        if mine is not None:
            L = L[L["contest_id"].astype(int).isin(mine)]
        if not len(L):
            continue
        rows = {}
        for eid, g in L.groupby("entry_id", sort=False):
            rows[_key(eid)] = dict(contest_id=int(g["contest_id"].iloc[0]), contest=str(g["contest_name"].iloc[0]),
                                   ids=[int(x) for x in g["player_id"].tolist()],
                                   then={int(p): (None if pd.isna(v) else float(v)) for p, v in zip(g["player_id"], g["projection"])})
        return dict(source="choose", when=when, entries=rows)
    return None


def _from_file(session, entries_csv: Path, mine: Optional[set]) -> Optional[dict]:
    from ivan.sports.nba.contest.export import read_entries
    from ivan.sports.nba.lateswap.swap import our_entries
    if not entries_csv.exists():
        return None
    try:
        by_contest = our_entries(session, entries_csv)
        names = {int(c): str(n) for c, n in read_entries(entries_csv).groupby("Contest ID")["Contest Name"].first().items()}
    except Exception:   # noqa: BLE001 - not an entries export
        return None
    rows = {}
    for cid, group in by_contest.items():
        if mine is not None and int(cid) not in mine:
            continue
        for e in group:
            rows[_key(e.entry_id)] = dict(contest_id=int(cid), contest=names.get(int(cid), str(cid)), ids=[int(x) for x in e.player_ids()], then={})
    if not rows:
        return None
    return dict(source="file", when=datetime.fromtimestamp(entries_csv.stat().st_mtime), entries=rows)


def _from_swaps(out_dir: Path, mine: Optional[set]) -> List[dict]:
    """Every late swap report of the slate, oldest first: only the entries a report changed (the others are the file it read)."""
    out = []
    for js in sorted(out_dir.glob("lateswap.*.json")):
        when = _stamp_time(js.name.split(".")[1])
        if when is None:
            continue
        try:
            rep = json.loads(js.read_text())
        except ValueError:
            continue
        rows = {}
        for c in rep.get("contests", []):
            if mine is not None and int(c["contest_id"]) not in mine:
                continue
            for e in c.get("entries", []):
                if e.get("improved"):
                    rows[_key(e["entry_id"])] = dict(contest_id=int(c["contest_id"]), contest=str(c.get("name") or c["contest_id"]),
                                                     ids=[int(x) for x in e["best"]["ids"]], then={})
        if rows:
            out.append(dict(source="swap", when=when, entries=rows))
    return out


def latest_entries(session, contest_ids: Optional[Iterable[int]] = None, out_dir: Optional[Path] = None, entries_csv: Optional[Path] = None) -> Optional[dict]:
    """
    {when, entries: {entry id: {contest_id, contest, ids, then, source, when}}, contests: [(id, name, n)], sources: {source: n},
    label}: every entry of the slate with the newest lineup anything gave it (see the module's head). `contest_ids` keeps the
    slate's contests only (an older slate's rows left in a file are dropped). `then` is the projection at pick per player, for
    a lineup the chooser wrote. None when nothing has given any entry a lineup.
    """
    out_dir = Path(out_dir) if out_dir else S.output_dir()
    entries_csv = Path(entries_csv) if entries_csv else S.entries_csv()
    mine = None if contest_ids is None else {int(c) for c in contest_ids}
    layers = [x for x in (_from_choose(out_dir, mine), _from_file(session, entries_csv, mine)) if x] + _from_swaps(out_dir, mine)
    layers.sort(key=lambda x: x["when"])
    entries: Dict[str, dict] = {}
    for layer in layers:
        for eid, row in layer["entries"].items():
            entries[eid] = dict(row, source=layer["source"], when=layer["when"])
    if not entries:
        return None
    by_contest: Dict[int, list] = {}
    for row in entries.values():
        by_contest.setdefault(row["contest_id"], [row["contest"], 0])[1] += 1
    sources: Dict[str, int] = {}
    for row in entries.values():
        sources[row["source"]] = sources.get(row["source"], 0) + 1
    when = max(row["when"] for row in entries.values())
    label = ", ".join(f"{n} {SOURCES[s]}" for s, n in sorted(sources.items(), key=lambda kv: -kv[1])) if len(sources) > 1 else SOURCES[next(iter(sources))]
    return dict(when=when, entries=entries, contests=[(cid, name, n) for cid, (name, n) in by_contest.items()], sources=sources,
                label=f"{label} · {when:%H:%M}")


def format_exposure(session, latest: dict, top: int = 40) -> str:
    """The latest entries' exposure as a fixed-width table (scripts/nba/entries.py)."""
    from ivan.sports.nba.models import NBAPlayer
    meta = {int(p.id): p for p in session.query(NBAPlayer).all()}
    n = len(latest["entries"]); counts: Dict[int, int] = {}
    for row in latest["entries"].values():
        for pid in row["ids"]:
            counts[pid] = counts.get(pid, 0) + 1
    lines = [f"{n} entries · {latest['label']}", f"{'player':<26} team  {'in':>4} {'exp':>6}"]
    for pid, k in sorted(counts.items(), key=lambda kv: -kv[1])[:top]:
        p = meta.get(pid)
        lines.append(f"{(p.name if p else str(pid)):<26} {(p.team if p else ''):<4}  {k:>4} {100.0 * k / n:>5.1f}%")
    return "\n".join(lines)
