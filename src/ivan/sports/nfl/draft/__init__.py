"""
DraftKings Battle Royale on an NFL slate: a live snake draft worked from the working slate's projection (docs/nfl/battle-royale.md).
The board itself is the shared one (ivan.core.drafts); this package is the NFL's side of it:

    pool.py       the slate's players and their per-world draws (the contest sim's own correlated draw) as ivan.core.draft's
                  Pool, kept per slate under data/nfl/drafts/<slate key>/
    contests.py   the tournament a draft is in from DraftKings' contest detail (by hand and saved: ivan.core.drafts.contests)
    room.py       the NFL Room, and BOARD: the Board over it, which the desk's Draft view and scripts/nfl/draft.py both call
"""
