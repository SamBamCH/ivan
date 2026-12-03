# src/ivan/sports/nba/draft/lists.py
"""
The draft room's list: DraftKings sorts the room by ADP (average draft position), and that order is what the other
drafters pick from (core.draft.PickModel). It is kept per slate in data/nba/slates/<draft group>/draft_list.json and is
the night's (the draft's own slate holds it for every game of the pool):

    {"at": "...", "source": "pasted", "adp": {"<player key>": 3.4, ...}}

    parse(text)        the list as copied out of the draft room (or any table): one player a line, his name and his ADP in
                       any order, separated by tabs, commas or spaces ("Nikola Jokic  C  DEN  1.3", "1.3, Nikola Jokic").
                       A line without a number takes its place in the order given (the room's own order, top first)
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


def parse(text: str) -> Dict[str, float]:
    """{player key: ADP}. Per line: the last number on it is the ADP (the room's ADP column is to the right of the name; a
    line of "rank name adp" keeps the adp), the words left once numbers, positions and team codes are dropped are the name.
    Lines without a number are numbered in the order given, after the largest ADP read."""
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
