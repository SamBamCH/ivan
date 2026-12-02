"""
The Draft view: the Battle Royale draft board of one slate (docs/nba/battle-royale.md). Every action here is
ivan.sports.nba.draft.board's, the same functions scripts/nba/draft.py calls:

    GET  /draft                  the section: tonight's drafts, the exposure in money, the new-draft form, the open draft's board
    POST /draft/new              start a draft (seat, a contest id or the contest typed by hand)       draft.py new
    POST /draft/contests         read the lobby for the slate's Battle Royale contests                 draft.py contests --fetch
    GET  /draft/{id}/board       one draft's board                                                     draft.py board ID
    POST /draft/{id}/pick        the player goes to whoever is on the clock                            draft.py pick ID NAME
    POST /draft/{id}/undo        take the last pick back                                               draft.py undo ID
    POST /draft/{id}/delete      remove a draft started by mistake                                     draft.py delete ID
    GET  /draft/exposure         the exposure table alone (it follows every pick)                      draft.py exposure

The view is the producer's (the laptop, where the projection is fresh): a consumer desk has no Draft view. Each request
opens its own session on the slate and works under the board's lock, not the desk's: a draft never waits on a refresh.
"""
from __future__ import annotations

from typing import Optional

from fastapi import Form, HTTPException, Request
from fastapi.responses import HTMLResponse

from ivan.sports.nba import slates as S
from .core import CONSUMER, _render, slate


def _dg(request: Request) -> int:
    if CONSUMER:
        raise HTTPException(404, "the Draft view runs on the laptop")
    dg = getattr(request.state, "dg", None)
    if dg is None or not S.holds(int(dg)):
        raise HTTPException(404, "the Draft view belongs to a held slate")
    return int(dg)


def draft_ctx(dg: int, draft_id: Optional[int] = None, error: Optional[str] = None, form: Optional[dict] = None, board: bool = True) -> dict:
    """What the section renders: drafts (the slate's records, newest first), ex (the exposure), listed (the Battle Royale
    contests on file), st (the open draft's board: the one asked for, else the newest still being drafted), cfg."""
    from ivan.sports.nba.draft import board as B
    from ivan.sports.nba.draft import contests as C
    from ivan.sports.nba.draft import records as R
    from ivan.sports.nba.draft.pool import settings, spec
    sp = spec()
    session = S.session(dg)
    try:
        recs = sorted(R.all_of(dg), key=lambda r: -int(r["id"]))
        if draft_id is None:
            draft_id = next((int(r["id"]) for r in recs if len(r["picks"]) < sp.n_picks), None)
        rec = next((r for r in recs if int(r["id"]) == int(draft_id)), None) if draft_id is not None else None
        st = None
        if rec is not None and board:
            try:
                st = B.state(session, dg, rec)
            except Exception as e:   # noqa: BLE001 - the page says what failed
                error = error or f"board: {type(e).__name__}: {e}"
        try:
            ex = B.exposure(session, dg)
        except Exception as e:   # noqa: BLE001
            ex = None; error = error or f"exposure: {type(e).__name__}: {e}"
        try:
            listed = C.listed(session, dg)
        except Exception:   # noqa: BLE001 - a slate file without the contest table yet
            listed = []
        return dict(draft=dict(drafts=[dict(id=int(r["id"]), seat=int(r["seat"]), picks=len(r["picks"]), over=len(r["picks"]) >= sp.n_picks, contest=r["contest"]) for r in recs],
                               ex=ex, listed=listed, st=st, open_id=int(rec["id"]) if rec is not None else None, error=error, form=form or {},
                               lobby=sp.lobby_size, n_picks=sp.n_picks, cfg=settings()))
    finally:
        session.close()


def _section(request: Request, dg: int, draft_id: Optional[int] = None, error: Optional[str] = None, form: Optional[dict] = None):
    return _render(request, "_nba_draft.html", **draft_ctx(dg, draft_id, error, form))


def _board(request: Request, dg: int, draft_id: int, error: Optional[str] = None):
    resp = _render(request, "_nba_draft_board.html", **draft_ctx(dg, draft_id, error))
    resp.headers["HX-Trigger"] = "draft-changed"                      # the exposure table and the drafts list read again
    return resp


@slate.get("/draft", response_class=HTMLResponse)
def draft_section(request: Request, draft: Optional[int] = None):
    return _section(request, _dg(request), draft)


@slate.get("/draft/exposure", response_class=HTMLResponse)
def draft_exposure(request: Request, draft: Optional[int] = None):
    dg = _dg(request)
    return _render(request, "_nba_draft_exposure.html", **draft_ctx(dg, draft, board=False))


@slate.post("/draft/contests", response_class=HTMLResponse)
def draft_contests(request: Request):
    from ivan.sports.nba.draft import contests as C
    dg = _dg(request)
    msgs: list = []
    session = S.session(dg)
    try:
        n = C.fetch(session, dg, log=msgs.append)
        err = None if n else "the lobby lists no Battle Royale contest for this slate: give the contest's id, or type its size and payouts"
    except Exception as e:   # noqa: BLE001 - DraftKings did not answer
        err = f"lobby: {type(e).__name__}: {e}"
    finally:
        session.close()
    return _section(request, dg, None, err)


@slate.post("/draft/new", response_class=HTMLResponse)
def draft_new(request: Request, seat: int = Form(...), contest_id: str = Form(""), contest_pick: str = Form(""), entries: str = Form(""),
              fee: str = Form(""), payouts: str = Form(""), name: str = Form("")):
    """Start a draft: the contest picked from the list, else the id typed, else the size, fee and payouts typed by hand."""
    from ivan.sports.nba.draft import board as B
    from ivan.sports.nba.draft import contests as C
    dg = _dg(request)
    form = dict(seat=seat, contest_id=contest_id, entries=entries, fee=fee, payouts=payouts, name=name)
    session = S.session(dg)
    try:
        cid = (contest_id or contest_pick).strip()
        try:
            if payouts.strip() and entries.strip():
                contest = C.by_hand(int(entries.replace(",", "")), float(fee or 0), payouts, name=name.strip() or (f"contest {cid}" if cid else "by hand"),
                                    contest_id=int(cid) if cid.isdigit() else 0)
            elif cid.isdigit():
                contest = C.contest(session, int(cid), log=lambda m: None)
            else:
                raise ValueError("pick the contest, give its DraftKings id, or type its size, fee and payouts")
            rec = B.new(session, dg, int(seat), contest)
        except ValueError as e:
            return _section(request, dg, None, str(e), form)
        except Exception as e:   # noqa: BLE001 - DraftKings did not answer: the by-hand fields are the way through
            return _section(request, dg, None, f"contest: {type(e).__name__}: {e}", form)
    finally:
        session.close()
    return _section(request, dg, int(rec["id"]))


@slate.get("/draft/{draft_id}/board", response_class=HTMLResponse)
def draft_board(request: Request, draft_id: int):
    return _render(request, "_nba_draft_board.html", **draft_ctx(_dg(request), draft_id))


@slate.post("/draft/{draft_id}/pick", response_class=HTMLResponse)
def draft_pick(request: Request, draft_id: int, player: str = Form(...)):
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    err = None
    session = S.session(dg)
    try:
        B.pick(session, dg, draft_id, player)
    except ValueError as e:
        err = str(e)
    finally:
        session.close()
    return _board(request, dg, draft_id, err)


@slate.post("/draft/{draft_id}/undo", response_class=HTMLResponse)
def draft_undo(request: Request, draft_id: int):
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    err = None
    try:
        B.undo(dg, draft_id)
    except ValueError as e:
        err = str(e)
    return _board(request, dg, draft_id, err)


@slate.post("/draft/{draft_id}/delete", response_class=HTMLResponse)
def draft_delete(request: Request, draft_id: int):
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    B.delete(dg, draft_id)
    return _section(request, dg, None)
