#!/usr/bin/env python3
"""
scripts/nfl/draft.py

The NFL Battle Royale draft board from a terminal: everything the desk's Draft view does (docs/nfl/battle-royale.md,
docs/web/nfl-app.md). Both call ivan.sports.nfl.draft.room.BOARD; the commands are ivan.core.drafts.cli's, the same as
scripts/nba/draft.py.

    scripts/nfl/draft.py contests [--fetch]                       # the Battle Royale contests on file for the slate (--fetch: read the lobby first)
    scripts/nfl/draft.py new --seat 3 --contest 187654321         # start a draft from seat 3 in that DraftKings contest
    scripts/nfl/draft.py new --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300, 6-20:60"   # the contest typed by hand
    scripts/nfl/draft.py saved                                    # the contests kept from earlier drafts (--forget KEY drops one)
    scripts/nfl/draft.py new --seat 3 --saved "royale" --teams 4  # a saved contest (its key, or a piece of its name); the draft has 4 teams
    scripts/nfl/draft.py pick 2 "gibbs"                           # in draft 2 the player goes to whoever is on the clock
    scripts/nfl/draft.py pick 2 "Some Player" --outside           # a player the slate does not hold: taken, not in the pool
    scripts/nfl/draft.py pick 2 "chase" --at 9                    # correct pick 9 in place
    scripts/nfl/draft.py undo 2
    scripts/nfl/draft.py board 2 [--rows 25]                      # the ranked table
    scripts/nfl/draft.py list                                     # the slate's drafts
    scripts/nfl/draft.py exposure                                 # across the slate's drafts, in money
    scripts/nfl/draft.py delete 2
    scripts/nfl/draft.py sim --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300"   # a mock draft; nothing is written
    scripts/nfl/draft.py adp DkPreDraftRankings.csv               # the room's list: DraftKings' rankings csv, or a player and his ADP a line ("-": stdin; --clear)
    scripts/nfl/draft.py games 2 ATL-DET BUF-NE                   # draft 2 is over these games only (no keys: every game; --show lists them)
    scripts/nfl/draft.py news 2 --before 0.6 --move "burrow=out" --move "chase=14"
    scripts/nfl/draft.py fit [--dry]                              # the pick model's looseness (tau) from the recorded drafts -> data/nfl/models/draft_pick.json
    scripts/nfl/draft.py pool                                     # the slate's pool: its players by position, when its worlds were drawn

Every command takes --slate KEY (default: the working slate, the one the ingest loaded; a past slate with drafts on file
opens on the pool kept with them).
"""
from collections import Counter

from ivan.core.drafts import cli
from ivan.sports.nfl.draft.room import BOARD, ROOM, slate_key


def add_slate_arg(ap) -> None:
    ap.add_argument("--slate", default=None, help="the slate's key (DraftKings' draft group); default: the working slate")


def open_slate(a):
    from ivan.database.session import get_session, init_db
    session = get_session(init_db("nfl"))
    return slate_key(session, a.slate), session


def pool(a, slate, session) -> int:
    sp = ROOM.spec()
    po = ROOM.load_pool(session, slate, sp)
    info = ROOM.pool_info(slate, po)
    cli.log(f"slate {slate}: {len(po)} players in {info['worlds']} worlds" + (f", drawn {info['projected_at']:%a %H:%M:%S}" if info.get("projected_at") else ""))
    cli.log("seats: " + ", ".join(f"{s.count} {s.name}" + ("" if s.counted else " (not counted)") for s in sp.seats) + f" · {sp.lobby_size} teams unless the draft says otherwise")
    cli.log("by position: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(m["position"] for m in po.meta).items())))
    cli.log(f"games ({len(info['games'])}): {' '.join(info['games'])}")
    lst = info.get("list")
    cli.log(f"list: {lst['n']} players ({lst['source']}), {lst['matched']} in the pool" if lst else "list: none on file, the room is ordered by what each player's salary says he scores")
    return 0 if len(po) else 1


def main() -> int:
    return cli.main(BOARD, doc=__doc__, add_slate_arg=add_slate_arg, open_slate=open_slate, extra={"pool": (lambda p: None, pool)})


if __name__ == "__main__":
    raise SystemExit(main())
