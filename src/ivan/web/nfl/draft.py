"""
The NFL Draft view: the Battle Royale draft board of one slate (docs/nfl/battle-royale.md), the shared view (ivan.web.drafts,
templates _draft*.html) over ivan.sports.nfl.draft.room.BOARD, the same functions scripts/nfl/draft.py calls.

    /<day>/<key>/?view=draft     the page (nfl_draft.html): the frame's bar and the section, loaded by htmx
    /<day>/<key>/draft ...       the section and its actions (ivan.web.drafts lists every route beside its command)

The board's pool is the working slate's (the one the ingest loaded); a slate that is not the working one opens on the pool
kept with its drafts (data/nfl/drafts/<key>/pool.npz), or says there is none. The view is the laptop's: a consumer desk
(the server) has no Draft view, as it shows no money.
"""
from __future__ import annotations

from fastapi import HTTPException, Request

from ivan.sports.nfl.draft.room import BOARD
from ivan.web import auth, drafts
from . import core

WORDS = drafts.words(
    BOARD, when="on this slate", drafts_title="This slate's drafts",
    ours="our projection: the mean of the slate's draws (the contest sim's own correlated draw of every game)",
    pub="what his DraftKings salary says he scores (a line of our mean on salary within his position): the room's order until the ADP list is on file",
    pool_title="the pool is the working slate's players as the ingest projected them; a game not listed is not on the working slate",
    games_note="a game not listed is not on the working slate: ingest the classic slate that holds the draft's games",
    outside="the working slate does not hold him, or he is ruled out", list_example="Jahmyr Gibbs  RB  DET  1.2\nBijan Robinson  RB  ATL  2.4",
    contest_example="NFL Battle Royale $20",
    pool_note="The pool is the working slate's players (the desk's Ingest loads a slate; its worlds are drawn again after every ingest or odds refresh). "
              "For a draft over other games, ingest the classic slate that holds them, then tick the draft's games on its panel.")


def _slate(request: Request) -> str:
    if core._consumer():
        raise HTTPException(404, "the Draft view runs on the laptop")
    return str(request.path_params["key"])


def _render(request: Request, template: str, slate, ctx: dict):
    root = f"{auth.root_of(request)}/{request.path_params['day']}/{slate}"
    return core.templates.TemplateResponse(request, template, {"request": request, "root": root, **ctx})


def page(request: Request, slate):
    """The slate's Draft page: the frame and an empty section that loads itself (GET <slate>/draft)."""
    if core._consumer():
        raise HTTPException(404, "the Draft view runs on the laptop")
    notice = None if slate.loaded else (f"{slate.label} is not the working slate: its board reads the pool kept with its drafts, if there is one. "
                                       "Ingest it on the desk to draft on it.")
    return core.templates.TemplateResponse(request, "nfl_draft.html", core._ctx(request, page="draft", slate=slate, notice=notice,
                                                                               droot=f"{auth.root_of(request)}/{slate.day.isoformat()}/{slate.key}"))


if not core._consumer():
    core.VIEWS.insert(1, ("draft", "draft"))                          # the producer's only, like the money
drafts.install(core.app, BOARD, base="/{day}/{key}/draft", slate_of=_slate, render=_render, w=WORDS)
