# src/ivan/sports/nba/draft/lists.py
"""
The draft room's list: DraftKings sorts the room by ADP (average draft position), and that order is what the other
drafters pick from (core.draft.PickModel). It is kept per slate in data/nba/slates/<draft group>/draft_list.json and is
the night's (the draft's own slate holds it for every game of the pool):

    {"at": "...", "source": "pasted", "adp": {"<player key>": 3.4, ...}}

    parse(text)        DraftKings' rankings download (a csv with a header: parse_csv finds the name column and the ADP
                       column by their headers), else the list as copied out of the draft room (or any table): one player
                       a line, his name and his ADP in any order, separated by tabs, commas or spaces ("Nikola Jokic  C
                       DEN  1.3", "1.3, Nikola Jokic"). A line without a number takes its place in the order given (the
                       room's own order, top first)
    columns(text)      which csv columns parse reads ({name, adp}), None when the text is not such a csv
    write(dg, adp)     store it;  read(dg)  -> {at, source, adp} or None;  clear(dg)

No list on file: the pool orders the room by the public number (core.draft.list_positions), a stand-in.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from ivan.sports.nba import slates as S
from ivan.sports.nba.names import normalize_name

_NUM = re.compile(r"\d{1,3}(?:\.\d+)?")
_POS = re.compile(r"(?:PG|SG|SF|PF|C|G|F|UTIL)(?:/(?:PG|SG|SF|PF|C|G|F))*")
TEAMS = frozenset("ATL BOS BKN CHA CHI CLE DAL DEN DET GSW GS HOU IND LAC LAL MEM MIA MIL MIN NOP NO NYK NY OKC ORL PHI PHX PHO POR SAC SAS SA TOR UTA WAS".split())


def path(dg: int) -> Path:
    return S.paths(int(dg)).root / "draft_list.json"


NAME_HEADS = ("name", "player", "playername", "player name", "displayname", "full name", "fullname")
ADP_HEADS = ("adp", "average draft position", "avg draft position", "averagedraftposition", "avg pick", "average pick", "avgpick")
RANK_HEADS = ("rank", "ranking", "overall rank", "overall", "dk rank", "pre-draft rank", "predraftrank", "pre draft rank", "#")


def _csv(text: str):
    """(header cells lower-cased, rows) when the text is a delimited table with a header that names a player column."""
    import csv
    import io
    text = str(text or "").lstrip("\ufeff")
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    delim = "\t" if first.count("\t") > first.count(",") else ","
    if delim not in first:
        return None
    rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
    if len(rows) < 2:
        return None
    head = [c.strip().lower() for c in rows[0]]
    if not any(h in NAME_HEADS or h in ("first name", "firstname", "first") for h in head):
        return None
    return head, rows[1:]


def columns(text: str) -> Optional[dict]:
    """The columns parse_csv reads: {name: header(s), adp: header, by: 'adp' | 'rank' | 'order'}; None: not a csv with a header."""
    got = _csv(text)
    if got is None:
        return None
    head, _ = got
    find = lambda opts: next((i for o in opts for i, h in enumerate(head) if h == o), None)
    near = lambda word: next((i for i, h in enumerate(head) if word in h), None)
    name = find(NAME_HEADS)
    first, last = find(("first name", "firstname", "first")), find(("last name", "lastname", "last"))
    adp = find(ADP_HEADS)
    if adp is None:
        adp = near("adp")
    by = "adp"
    if adp is None:
        adp = find(RANK_HEADS)
        if adp is None:
            adp = near("rank")
        by = "rank" if adp is not None else "order"
    return dict(name=name, first=first, last=last, adp=adp, by=by,
                names=head[name] if name is not None else f"{head[first]} + {head[last]}" if first is not None and last is not None else head[first],
                adp_name=head[adp] if adp is not None else None)


def parse_csv(text: str) -> Dict[str, float]:
    """{player key: ADP} from a csv with a header. The name is the column headed name / player (or first + last name); the
    ADP the column headed adp (else a rank column, else the order of the rows). A row with no number there (a player nobody
    has drafted yet) follows the rest in the order given."""
    cols = columns(text)
    if cols is None:
        return {}
    _, rows = _csv(text)
    out: Dict[str, float] = {}
    bare = []
    cell = lambda r, i: r[i].strip() if i is not None and i < len(r) else ""
    for r in rows:
        raw = cell(r, cols["name"]) if cols["name"] is not None else f"{cell(r, cols['first'])} {cell(r, cols['last'])}"
        name = normalize_name(raw)
        if not name or name in out:
            continue
        v = cell(r, cols["adp"]).replace(",", "") if cols["adp"] is not None else ""
        try:
            val = float(v)
            if val > 0:
                out[name] = val
                continue
        except ValueError:
            pass
        bare.append(name)
    last = max(out.values(), default=0.0)
    for j, name in enumerate(n for n in bare if n not in out):
        out[name] = last + 1.0 + j
    return out


def parse(text: str) -> Dict[str, float]:
    """{player key: ADP}. A csv with a header goes to parse_csv. Else per line: the last number on it is the ADP (the room's ADP column is to the right of the name; a
    line of "rank name adp" keeps the adp), the words left once numbers, positions and team codes are dropped are the name.
    Lines without a number are numbered in the order given, after the largest ADP read."""
    if columns(text) is not None:
        return parse_csv(text)
    out: Dict[str, float] = {}
    bare = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith(("name", "player", "rank", "#")):
            continue
        tokens = [t for t in re.split(r"[\s,;|]+", line) if t]
        nums = [t for t in tokens if _NUM.fullmatch(t)]
        name = normalize_name(" ".join(t for t in tokens if not _NUM.fullmatch(t) and not _POS.fullmatch(t) and t not in TEAMS
                                       and t.upper() not in ("Q", "O", "OUT", "GTD", "D", "P", "@", "VS", "VS.")))
        if not name:
            continue
        if nums:
            out[name] = float(nums[-1])
        else:
            bare.append(name)
    last = max(out.values(), default=0.0)
    for j, name in enumerate(n for n in bare if n not in out):
        out[name] = last + 1.0 + j
    return out


def write(dg: int, adp: Dict[str, float], source: str = "pasted") -> dict:
    rec = dict(at=datetime.now().isoformat(timespec="seconds"), source=str(source), adp={str(k): float(v) for k, v in adp.items()})
    p = path(dg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, p)
    return rec


def read(dg: int) -> Optional[dict]:
    try:
        rec = json.loads(path(dg).read_text())
        return rec if rec.get("adp") else None
    except (OSError, ValueError):
        return None


def clear(dg: int) -> bool:
    p = path(dg)
    if p.exists():
        p.unlink()
        return True
    return False
