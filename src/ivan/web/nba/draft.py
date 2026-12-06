"""
The Draft view: the Battle Royale draft board of one slate (docs/nba/battle-royale.md). The view itself is the shared one
(ivan.web.drafts: its routes under /draft, the templates _draft*.html) over ivan.sports.nba.draft.board's Board, the same
functions scripts/nba/draft.py calls; ivan.web.drafts lists every route beside its command. The NBA's own here:

    POST /draft/night            load tonight's classic slates not held, so every game is on the board    draft.py night
    the section's night block    the held slates the pool is read from, the lobby's slates of the day not held

A consumer desk (the server) has the view too, over the slates it has pulled from the laptop (their projection stores come
with the pull) and its own drafts: no bankroll (no book column), nothing asked of DraftKings, the laptop's saved contests in
the picker beside its own, and a slate of the night it does not hold is opened from the bar's slate picker (which asks the
laptop for it) rather than loaded here. Each request opens its own session on the slate and works under the board's lock,
not the desk's: a draft never waits on a refresh.
"""
from __future__ import annotations

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from ivan.sports.nba import slates as S
from ivan.sports.nba.draft import board as B
from ivan.web import drafts
from .core import CONSUMER, _render, slate


def _dg(request: Request) -> int:
    dg = getattr(request.state, "dg", None)
    if dg is None or not S.holds(int(dg)):
        raise HTTPException(404, "the Draft view belongs to a held slate")
    return int(dg)


def _night(dg: int) -> dict:
    """The night for the draft: the held slates the pool is read from, and the lobby's classic slates of the day not held yet
    (from the desk's cached lobby: no request to DraftKings on a page render)."""
    from ivan.sports.nba.draft.pool import night_slates
    from .core import LOBBY, _active
    day = S.read_meta(dg).get("day")
    miss = []
    try:
        for key, v in LOBBY.lobby_slates().items():
            lock = v.get("lock")
            if lock is not None and day and lock.date().isoformat() == str(day)[:10] and not S.holds(int(key)):
                miss.append(dict(id=int(key), lock=lock, games=v.get("games"), title=v.get("title") or ""))
    except Exception:   # noqa: BLE001 - the lobby is a hint here
        pass
    job = next((j for j in _active(dg) if (j.meta or {}).get("step") == "draft_night"), None)
    return dict(slates=night_slates(dg), missing=sorted(miss, key=lambda r: r["lock"]), loading=job is not None)


WORDS = drafts.words(
    B.ENGINE, when="tonight", drafts_title="Tonight's drafts",
    ours="our projection: the mean of the World's draws (pins and the public blend in it)", pub="the public projection (pub_fpts)",
    plays="the share of the worlds he is on the floor (the team page's play %, or the draw's own sit chance), and our mean in those worlds; blank when he plays in nearly all",
    pool_title="the pool is every held slate of tonight; the draft covers every game of the night, so a game missing here has no projection: load its slate (the bar's slate picker), then the board holds its players",
    missing_game="a game of the night not listed has no projection: load its slate", games_note="a game not listed is on no held slate: load it (Load every game tonight)",
    outside="his game is on no held slate, or he is ruled out", list_example="Victor Wembanyama  C  SAS  1.2\nNikola Jokic  C  DEN  1.9", contest_example="Battle Royale $20")


def draft_ctx(dg: int, draft_id=None, error=None, form=None, board: bool = True, fix=None) -> dict:
    """What the section renders for a slate (ivan.web.drafts.draft_ctx with the NBA's words and night)."""
    return drafts.draft_ctx(B.ENGINE, int(dg), draft_id, error, form, board, fix, w=WORDS, extra=lambda s: dict(night=_night(int(s))))


drafts.install(slate, B.ENGINE, base="/draft", slate_of=_dg, render=lambda request, template, dg, ctx: _render(request, template, **ctx), w=WORDS,
               extra=lambda dg: dict(night=_night(int(dg))))


@slate.post("/draft/night", response_class=HTMLResponse)
def draft_night(request: Request):
    """Load tonight's classic slates this machine does not hold (scripts/nba/draft.py night, a job: its log is the slate page's
    terminal, its progress the bar's strip), so the board holds every game of the night."""
    import sys
    from .core import SCRIPTS, _active, runner
    dg = _dg(request)
    if CONSUMER:
        raise HTTPException(404, "a consumer loads a slate from the bar's slate picker (it asks the laptop for it)")
    if _active(dg):
        return _render(request, drafts.SECTION, **draft_ctx(dg, None, "a job is running on this slate; load the night's slates when it is done"))
    runner.submit("draft_night", [sys.executable, str(SCRIPTS / "draft.py"), "night", "--slate", str(dg)], meta=dict(step="draft_night", slate=dg))
    return _render(request, drafts.SECTION, **draft_ctx(dg, None))
