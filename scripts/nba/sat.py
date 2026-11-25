#!/usr/bin/env python3
"""
scripts/nba/sat.py

Who sat a game: out, or available and not used (ivan.sports.nba.data_fetch.sat, the table nba_sat). The team page's
past-game grid lists them under the players who played.

    scripts/nba/sat.py fetch [--since 2026-10-01] [--max-games 200]   games in nba_stats without rows yet, newest first (the nightly job's call)
    scripts/nba/sat.py fetch --game-ids 0022600053 [--refetch]
    scripts/nba/sat.py show --game-id 0022600053 [--team BOS]

One request a game to the league's box score feed (no key); the payload is kept raw under nba_live/boxscore/<game id>.
"""
from __future__ import annotations

import argparse
import time
from datetime import date

from ivan.database.session import get_session, init_db
from ivan.sports.nba.data_fetch import sat as S
from ivan.sports.nba.ingest import ensure_schema


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--since", default=None); f.add_argument("--max-games", type=int, default=200); f.add_argument("--game-ids", default=None)
    f.add_argument("--refetch", action="store_true"); f.add_argument("--sleep", type=float, default=0.3)
    s = sub.add_parser("show"); s.add_argument("--game-id", required=True); s.add_argument("--team", default=None)
    a = ap.parse_args()
    engine = init_db("nba"); ensure_schema(engine); session = get_session(engine)

    if a.cmd == "fetch":
        ids = [x.strip() for x in a.game_ids.split(",")] if a.game_ids else S.games_without_sat(session, date.fromisoformat(a.since) if a.since else None)[: a.max_games]
        print(f"{len(ids)} game(s) to process")
        ok = 0
        for i, gid in enumerate(ids, 1):
            try:
                S.process_game(session, gid, log=print, refetch=a.refetch); ok += 1
            except Exception as e:   # noqa: BLE001
                print(f"{gid}: {type(e).__name__}: {e}")
            if i < len(ids):
                time.sleep(a.sleep)
        print(f"done: {ok} of {len(ids)}")
        return 0
    rows = S.game_sat(session, a.game_id, a.team)
    if not rows:
        print("no rows: the game was not processed (scripts/nba/sat.py fetch --game-ids ...)")
        return 1
    for r in rows:
        print(f"{r['team']:4} {r['kind']:4} {r['display'] or r['player_name']:26} {r['why']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
