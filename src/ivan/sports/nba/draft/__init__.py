"""
DraftKings Battle Royale on an NBA slate: a live snake draft worked from the slate's projection (docs/nba/battle-royale.md).

    pool.py       the slate's players and their per-world draws out of the projection store, as ivan.core.draft's Pool
    contests.py   the tournament a draft is in: its size, fee and payout table (DraftKings' contest detail, or typed by hand)
    records.py    one file per draft under the slate's directory: the seat, the contest, every pick in order
    board.py      what the desk's Draft view and scripts/nba/draft.py both call: new, pick, undo, the board, the exposure
"""
