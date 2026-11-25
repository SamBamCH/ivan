# src/ivan/sports/nba/data_fetch/sat.py
"""
Who was with a team for a game and did not play it, from the league's box score feed (data_fetch.live.boxscore, kept raw
under nba_live/boxscore/<game id>): the table nba_sat, one row per player.

    kind "out"   inactive for the game (hurt, a two-way player not called up, on assignment, a coach's inactive), or on the
                 active list and held out (the feed's DND_ / NWT_ codes, an injury code): the coach could not use him
    kind "dnp"   on the active list, available, not used

The box scores in nba_stats carry the active list alone (a zero-minute row says "did not play", not why); the inactive
list is only in this feed.

    parse_sat                 one feed payload -> rows
    process_game              the stored final payload, else a fetch; parse; store
    games_without_sat         what the nightly still has to process
    game_sat                  one game's rows for one team (the desk's past-game grid)
    reason_text               a row's reason in words
"""
from __future__ import annotations

from datetime import date
from typing import Callable, List, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from ivan.core import raw
from ivan.sports.nba.data_fetch import live
from ivan.sports.nba.models import NBASat
from ivan.sports.nba.names import normalize_name

Log = Callable[[str], None]
FINAL = 3                     # the feed's gameStatus of a finished game
HELD_OUT = ("DND_", "NWT_")   # active-list codes that mean the coach could not use him (did not dress, not with the team)
REASONS = {"INACTIVE_GLEAGUE_TWOWAY": "two-way, not active", "INACTIVE_GLEAGUE_ON_ASSIGNMENT": "on G League assignment",
           "INACTIVE_COACH": "inactive, coach's decision", "INACTIVE_INJURY": "injury", "INACTIVE_PERSONAL": "personal reasons",
           "INACTIVE_SUSPENSION": "suspended", "INACTIVE_NOT_WITH_TEAM": "not with the team", "INACTIVE_REST": "rest",
           "DND_INJURY": "injury", "DNP_INJURY": "injury", "DNP_COACH": "coach's decision"}


def kind_of(status: str, reason: str) -> str:
    """"out" or "dnp" for a player who did not play, from the feed's status and notPlayingReason."""
    status, reason = str(status or "").upper(), str(reason or "").upper()
    if status == "INACTIVE" or reason.startswith(HELD_OUT) or reason.startswith("INACTIVE") or "INJURY" in reason:
        return "out"
    return "dnp"


def reason_text(reason: Optional[str], note: Optional[str] = None) -> str:
    """The reason in words: the feed's description when it gives one ("Left Ankle; Sprain" -> "left ankle sprain"), else the code's meaning."""
    if note and str(note).strip():
        return " ".join(str(note).replace(";", " ").split()).lower()
    code = str(reason or "").upper()
    if not code:
        return ""
    return REASONS.get(code, code.replace("_", " ").lower())


def parse_sat(game: dict) -> List[dict]:
    """The players of a finished game's payload who did not play: team, player_name (normalized), display, kind, reason, note.
    Nothing for a game that is not final (a bench player has not played *yet*)."""
    if int(game.get("gameStatus") or 0) != FINAL:
        return []
    rows, seen = [], set()
    for side in ("homeTeam", "awayTeam"):
        t = game.get(side) or {}
        for p in t.get("players") or []:
            if str(p.get("played")) == "1":
                continue
            shown = " ".join(x for x in [str(p.get("firstName") or "").strip(), str(p.get("familyName") or "").strip()] if x) or str(p.get("name") or "")
            key = normalize_name(shown)
            if not key or key in seen:
                continue
            seen.add(key)
            reason = str(p.get("notPlayingReason") or "").strip().upper() or None
            note = str(p.get("notPlayingDescription") or "").strip() or None
            rows.append(dict(team=t.get("teamTricode"), player_name=key, display=shown, kind=kind_of(p.get("status"), reason), reason=reason, note=note))
    return rows


def load_raw(game_id: str) -> Optional[dict]:
    """The stored payload of the game when it is the final one (the late swap stores payloads of games in progress under the same key)."""
    art = raw.latest("nba", "nba_live/boxscore", str(game_id))
    if art is None:
        return None
    try:
        d = raw.load(art.path, "nba")
    except Exception:   # noqa: BLE001 - an unreadable copy is no copy
        return None
    game = (d or {}).get("game") or {}
    return game if int(game.get("gameStatus") or 0) == FINAL else None


def store_sat(session: Session, game_id: str, game_date, rows: List[dict]) -> int:
    session.query(NBASat).filter(NBASat.game_id == str(game_id)).delete(synchronize_session=False)
    if rows:
        session.bulk_insert_mappings(NBASat, [dict(game_id=str(game_id), game_date=game_date, **r) for r in rows])
    session.commit()
    return len(rows)


def process_game(session: Session, game_id: str, log: Log = print, refetch: bool = False) -> int:
    game = None if refetch else load_raw(game_id)
    if game is None:
        game = live.boxscore(str(game_id))
    if int(game.get("gameStatus") or 0) != FINAL:
        log(f"{game_id}: not final in the feed, nothing stored")
        return 0
    gd = session.execute(text("select game_date from nba_stats where game_id = :g limit 1").bindparams(g=str(game_id))).scalar()
    rows = parse_sat(game)
    n = store_sat(session, game_id, pd.to_datetime(gd).date() if gd is not None else None, rows)
    log(f"{game_id} {gd}: {sum(1 for r in rows if r['kind'] == 'out')} out, {sum(1 for r in rows if r['kind'] == 'dnp')} available and not used")
    return n


def games_without_sat(session: Session, since: Optional[date] = None) -> List[str]:
    """Games with box scores and no nba_sat rows, newest first (the desk reads the latest games most)."""
    q = "select game_id, max(game_date) d from nba_stats where game_id not in (select distinct game_id from nba_sat)" + (" and game_date >= :s" if since else "") + \
        " group by game_id order by d desc, game_id desc"
    return [str(g) for g, _ in session.execute(text(q).bindparams(**({"s": since.isoformat()} if since else {}))).all()]


def game_sat(session: Session, game_id: str, team: Optional[str] = None) -> List[dict]:
    """One game's rows (one team when given): player_name, display, team, kind, reason, note, why (reason_text). Empty when the
    game was never processed, or the table is not there yet (a consumer before its first pull)."""
    q = "select player_name, display, team, kind, reason, note from nba_sat where game_id = :g" + (" and team = :t" if team else "") + " order by id"
    try:
        got = session.execute(text(q).bindparams(g=str(game_id), **({"t": team} if team else {}))).mappings().all()
    except Exception:   # noqa: BLE001
        session.rollback()
        return []
    return [dict(r, why=reason_text(r["reason"], r["note"])) for r in got]
