"""
The draft board every sport shares: a live snake draft into a large tournament (DraftKings Battle Royale; a best ball draft
is the same mechanism), worked from a sport's own projection and score draws. ivan.core.draft holds the numerics (no I/O);
this package holds everything around them that knows no sport:

    room.py       Room: what a sport gives the board (its format, its pool and draws, where its drafts are kept, its names)
    records.py    one file per draft: the seat, the contest, every pick in order
    contests.py   the tournament a draft is in typed by hand, and the contests kept from one slate to the next
    lists.py      the room's list (DraftKings' ADP): the rankings csv or a pasted table -> {player key: ADP}
    fit.py        the pick model's looseness (tau) from the drafts on file
    board.py      Board(room): new, pick, undo, the board's state, the exposure, the book and the coverage, a mock draft
    cli.py        the terminal's commands over a Board (scripts/<sport>/draft.py)

A sport is a Room and the thin modules that bind it: ivan.sports.nba.draft, ivan.sports.nfl.draft. The web's Draft view is
ivan.web.drafts over the same Board.
"""
