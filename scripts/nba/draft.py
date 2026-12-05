#!/usr/bin/env python3
"""
scripts/nba/draft.py

The Battle Royale draft board from a terminal: everything the desk's Draft view does (docs/nba/battle-royale.md,
docs/web/nba-desk.md). Both call ivan.sports.nba.draft.board; the commands themselves are ivan.core.drafts.cli's, shared
with scripts/nfl/draft.py (night is the NBA's own).

    scripts/nba/draft.py contests [--fetch]                       # the Battle Royale contests on file for the slate (--fetch: read the lobby first)
    scripts/nba/draft.py new --seat 3 --contest 187654321         # start a draft from seat 3 in that DraftKings contest
    scripts/nba/draft.py new --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300, 6-20:60"   # the contest typed by hand
    scripts/nba/draft.py saved                                    # the contests kept from earlier drafts (a contest typed by hand is saved when its draft starts)
    scripts/nba/draft.py new --seat 3 --saved "royale"            # start a draft in a saved contest (its key, or a piece of its name); --forget KEY drops one
    scripts/nba/draft.py new --seat 3 --saved "royale" --teams 4  # the draft has 4 teams (new and sim; default: the saved contest's own, else config lobby_size)
    scripts/nba/draft.py pick 2 "jokic"                           # in draft 2 the player goes to whoever is on the clock
    scripts/nba/draft.py pick 2 "Some Player" --outside           # a player of a game no held slate covers: taken, not in the pool
    scripts/nba/draft.py pick 2 "murray" --at 9                   # correct pick 9 in place (a click that went to the wrong row)
    scripts/nba/draft.py undo 2
    scripts/nba/draft.py night [--odds]                           # load tonight's classic slates not held: every game of the night on the board
    scripts/nba/draft.py board 2 [--rows 25]                      # the ranked table
    scripts/nba/draft.py list                                     # the slate's drafts
    scripts/nba/draft.py exposure                                 # across the slate's drafts, in money
    scripts/nba/draft.py delete 2                                 # a draft started by mistake
    scripts/nba/draft.py sim --seat 3 --contest 187654321         # a mock draft against the pick model; nothing is written
    scripts/nba/draft.py adp DkPreDraftRankings.csv               # the room's list: DraftKings' rankings csv (or a text file, a player and his ADP a line; "-": stdin; --clear)
    scripts/nba/draft.py games 2 BOS-NYK LAL-DEN                  # draft 2 is over these games only (no keys: every game; --show lists them)
    scripts/nba/draft.py news 2 --before 0.6 --move "barnes=out" --move "quickley=14"   # 60% of the contest's pods drafted before the news;
                                                                  # for the rest Barnes is off the list and Quickley is 14th (--move "barnes=": drop a move)
    scripts/nba/draft.py fit [--dry]                              # the pick model's looseness (tau) from the recorded drafts -> data/nba/models/draft_pick.json

Every command takes --slate DG (default: today's main held slate).
"""
from ivan.core.drafts import cli
from ivan.sports.nba import slates as S
from ivan.sports.nba.draft import board as B


def add_night(p) -> None:
    p.add_argument("--odds", action="store_true", help="fetch the props for the slates loaded (odds-API credits); default: free, history only")


def night(a, dg, session) -> int:
    from ivan.sports.nba.draft import night as N
    out = N.load_night(dg, log=cli.log, odds=a.odds)
    cli.log(f"tonight's held slates: {', '.join(str(x) for x in out['slates'])}" + (f"; failed: {', '.join(str(x) for x in out['failed'])}" if out["failed"] else ""))
    return 1 if out["failed"] else 0


def main() -> int:
    return cli.main(B.ENGINE, doc=__doc__, add_slate_arg=S.add_arg, open_slate=lambda a: S.open(a.slate), extra={"night": (add_night, night)})


if __name__ == "__main__":
    raise SystemExit(main())
