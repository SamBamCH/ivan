# src/ivan/sports/nba/draft/lists.py
"""
The draft room's list: DraftKings sorts the room by ADP (average draft position), and that order is what the other
drafters pick from (core.draft.PickModel). It is kept per slate in data/nba/slates/<draft group>/draft_list.json and is
the night's (the draft's own slate holds it for every game of the pool):

    {"at": "...", "source": "pasted", "adp": {"<player key>": 3.4, ...}}

The reading is ivan.core.drafts.lists (the rankings csv by its headers, or pasted lines), bound here to the NBA's name key
and to the words of a pasted line that are not a name (positions, team codes):

    parse(text)        {player key: ADP}
    columns(text)      which csv columns parse reads ({name, adp}), None when the text is not such a csv
    write(dg, adp)     store it;  read(dg)  -> {at, source, adp} or None;  clear(dg)

No list on file: the pool orders the room by the public number (core.draft.list_positions), a stand-in.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

from ivan.core.drafts import lists as _L
from ivan.core.drafts.lists import columns                              # noqa: F401
from ivan.sports.nba import slates as S
from ivan.sports.nba.names import normalize_name

_POS = re.compile(r"(?:PG|SG|SF|PF|C|G|F|UTIL)(?:/(?:PG|SG|SF|PF|C|G|F))*")
TEAMS = frozenset("ATL BOS BKN CHA CHI CLE DAL DEN DET GSW GS HOU IND LAC LAL MEM MIA MIL MIN NOP NO NYK NY OKC ORL PHI PHX PHO POR SAC SAS SA TOR UTA WAS".split())


def path(dg: int) -> Path:
    return S.paths(int(dg)).root / "draft_list.json"


def drop(token: str) -> bool:
    """A word of a pasted line that is not part of the player's name: a position, a team code, a status."""
    return bool(_POS.fullmatch(token)) or token in TEAMS or token.upper() in ("Q", "O", "OUT", "GTD", "D", "P", "@", "VS", "VS.")


def parse_csv(text: str) -> Dict[str, float]:
    return _L.parse_csv(text, normalize_name)


def parse(text: str) -> Dict[str, float]:
    return _L.parse(text, normalize_name, drop)


def write(dg: int, adp: Dict[str, float], source: str = "pasted") -> dict:
    return _L.write(path(dg), adp, source)


def read(dg: int) -> Optional[dict]:
    return _L.read(path(dg))


def clear(dg: int) -> bool:
    return _L.clear(path(dg))
