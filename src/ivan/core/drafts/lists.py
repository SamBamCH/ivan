# src/ivan/core/drafts/lists.py
"""
The draft room's list: DraftKings sorts the room by ADP (average draft position), and that order is what the other
drafters pick from (core.draft.PickModel). It is kept per slate (Room.list_path) for the slate's drafts:

    {"at": "...", "source": "pasted", "adp": {"<player key>": 3.4, ...}, "positions": {"<player key>": "F/C", ...}}

The draft room has its own positions: one a player (an NBA room's G or F/C), where the classic slate may give him two
(SG/SF). They come with the rankings csv (its position column) and decide which seats he can take (DraftSpec.room_mask).

    parse(text, normalize, drop)   DraftKings' rankings download (a csv with a header: parse_csv finds the name column and
                       the ADP column by their headers), else the list as copied out of the draft room (or any table): one
                       player a line, his name and his ADP in any order, separated by tabs, commas or spaces ("Nikola Jokic
                       C  DEN  1.3", "1.3, Nikola Jokic"). A line without a number takes its place in the order given (the
                       room's own order, top first). normalize: the sport's name key; drop(token): a word of a line that is
                       not part of a name (a position, a team code)
    columns(text)      which csv columns parse reads ({name, adp, position}), None when the text is not such a csv
    positions(text, normalize)     {player key: the room's position} from the csv's position column ({}: no such column)
    write(path, adp, source, positions)   store it;  read(path)  -> {at, source, adp, positions} or None;  clear(path)
    read_positions(path) / keep_positions(path, positions)   the sport's own set of room positions, kept across slates
                       ({player key: position}; every csv read adds to it): what a slate with no list yet goes by

No list on file: the pool orders the room by the public number (core.draft.list_positions), a stand-in.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Optional

from ivan.core.drafts.records import write_json

_NUM = re.compile(r"\d{1,3}(?:\.\d+)?")

NAME_HEADS = ("name", "player", "playername", "player name", "displayname", "full name", "fullname")
ADP_HEADS = ("adp", "average draft position", "avg draft position", "averagedraftposition", "avg pick", "average pick", "avgpick")
POS_HEADS = ("position", "pos", "positions", "roster position", "rosterposition", "roster positions")
RANK_HEADS = ("rank", "ranking", "overall rank", "overall", "dk rank", "pre-draft rank", "predraftrank", "pre draft rank", "#")


def _csv(text: str):
    """(header cells lower-cased, rows) when the text is a delimited table with a header that names a player column."""
    import csv
    import io
    text = str(text or "").lstrip("﻿")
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
    find = lambda opts: next((i for o in opts for i, h in enumerate(head) if h == o), None)   # noqa: E731
    near = lambda word: next((i for i, h in enumerate(head) if word in h), None)              # noqa: E731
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
    pos = find(POS_HEADS)
    return dict(name=name, first=first, last=last, adp=adp, by=by, position=pos, position_name=head[pos] if pos is not None else None,
                names=head[name] if name is not None else f"{head[first]} + {head[last]}" if first is not None and last is not None else head[first],
                adp_name=head[adp] if adp is not None else None)


def parse_csv(text: str, normalize: Callable[[str], str]) -> Dict[str, float]:
    """{player key: ADP} from a csv with a header. The name is the column headed name / player (or first + last name); the
    ADP the column headed adp (else a rank column, else the order of the rows). A row with no number there (a player nobody
    has drafted yet) follows the rest in the order given."""
    cols = columns(text)
    if cols is None:
        return {}
    _, rows = _csv(text)
    out: Dict[str, float] = {}
    bare = []
    cell = lambda r, i: r[i].strip() if i is not None and i < len(r) else ""   # noqa: E731
    for r in rows:
        raw = cell(r, cols["name"]) if cols["name"] is not None else f"{cell(r, cols['first'])} {cell(r, cols['last'])}"
        name = normalize(raw)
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


def positions(text: str, normalize: Callable[[str], str]) -> Dict[str, str]:
    """{player key: the draft room's position for him} from a csv with a position column, upper-cased as written ("G",
    "F/C"). {}: pasted lines, or a csv without the column."""
    cols = columns(text)
    if cols is None or cols["position"] is None:
        return {}
    _, rows = _csv(text)
    cell = lambda r, i: r[i].strip() if i is not None and i < len(r) else ""   # noqa: E731
    out: Dict[str, str] = {}
    for r in rows:
        raw = cell(r, cols["name"]) if cols["name"] is not None else f"{cell(r, cols['first'])} {cell(r, cols['last'])}"
        name, pos = normalize(raw), cell(r, cols["position"]).upper().replace(" ", "")
        if name and pos and name not in out:
            out[name] = pos
    return out


def parse(text: str, normalize: Callable[[str], str], drop: Callable[[str], bool]) -> Dict[str, float]:
    """{player key: ADP}. A csv with a header goes to parse_csv. Else per line: the last number on it is the ADP (the room's
    ADP column is to the right of the name; a line of "rank name adp" keeps the adp), the words left once numbers and the
    words `drop` names (positions, team codes) are dropped are the name. Lines without a number are numbered in the order
    given, after the largest ADP read."""
    if columns(text) is not None:
        return parse_csv(text, normalize)
    out: Dict[str, float] = {}
    bare = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line or line.lower().startswith(("name", "player", "rank", "#")):
            continue
        tokens = [t for t in re.split(r"[\s,;|]+", line) if t]
        nums = [t for t in tokens if _NUM.fullmatch(t)]
        name = normalize(" ".join(t for t in tokens if not _NUM.fullmatch(t) and not drop(t)))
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


def write(path: Path, adp: Dict[str, float], source: str = "pasted", positions: Optional[Dict[str, str]] = None) -> dict:
    rec = dict(at=datetime.now().isoformat(timespec="seconds"), source=str(source), adp={str(k): float(v) for k, v in adp.items()})
    if positions:
        rec["positions"] = {str(k): str(v) for k, v in positions.items()}
    write_json(Path(path), rec)
    return rec


def read(path: Path) -> Optional[dict]:
    try:
        rec = json.loads(Path(path).read_text())
        return rec if rec.get("adp") else None
    except (OSError, ValueError):
        return None


def clear(path: Path) -> bool:
    p = Path(path)
    if p.exists():
        p.unlink()
        return True
    return False


# ----------------------------------------------------------------------------- the sport's set of room positions
def read_positions(path: Optional[Path]) -> Dict[str, str]:
    """The sport's draft-room positions as kept across slates: {player key: position}. {}: no file."""
    try:
        return {str(k): str(v) for k, v in (json.loads(Path(path).read_text()).get("positions") or {}).items()} if path else {}
    except (OSError, ValueError):
        return {}


def keep_positions(path: Path, positions: Dict[str, str]) -> Dict[str, tuple]:
    """Lay a list's positions over the kept set (the newest reading of a player wins). Returns the players whose position
    moved: {player key: (was, now)}."""
    kept = read_positions(path)
    moved = {k: (kept[k], v) for k, v in positions.items() if k in kept and kept[k] != v}
    if any(kept.get(k) != v for k, v in positions.items()):
        kept.update({str(k): str(v) for k, v in positions.items()})
        write_json(Path(path), dict(at=datetime.now().isoformat(timespec="seconds"), positions=dict(sorted(kept.items()))))
    return moved
