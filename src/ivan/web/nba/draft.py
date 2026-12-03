"""
The Draft view: the Battle Royale draft board of one slate (docs/nba/battle-royale.md). Every action here is
ivan.sports.nba.draft.board's, the same functions scripts/nba/draft.py calls:

    GET  /draft                  the section: tonight's drafts, the exposure in money, the new-draft form, the open draft's board
    POST /draft/new              start a draft (seat; a saved contest, a contest id, or the contest    draft.py new [--saved NAME]
                                 typed by hand, which saves it; teams: how many teams the draft has)  [--teams N]
    POST /draft/saved/forget     drop a saved contest from the picker                                  draft.py saved --forget KEY
    POST /draft/contests         read the lobby for the slate's Battle Royale contests                 draft.py contests --fetch
    POST /draft/night            load tonight's classic slates not held, so every game is on the board    draft.py night
    GET  /draft/{id}/board       one draft's board (fix=K: the next click corrects pick K)             draft.py board ID
    POST /draft/{id}/pick        the player goes to whoever is on the clock                            draft.py pick ID NAME
                                 (at=K: correct pick K in place)                                       draft.py pick ID NAME --at K
                                 (outside=1: a name no held slate knows, the not-listed box)         draft.py pick ID NAME --outside
    POST /draft/{id}/undo        take the last pick back                                               draft.py undo ID
    POST /draft/{id}/delete      remove a draft started by mistake                                     draft.py delete ID
    GET  /draft/exposure         the exposure table alone (it follows every pick)                      draft.py exposure
    POST /draft/list             the room's list (DraftKings' ADP): its csv uploaded, or pasted;      draft.py adp FILE / --clear
                                 neither clears it
    POST /draft/{id}/games       the games this draft is over (the checked ones)                       draft.py games ID KEYS
    POST /draft/{id}/news        the share of pods that drafted before the news, one list move         draft.py news ID --before S --move P=POS

The view is the producer's (the laptop, where the projection is fresh): a consumer desk has no Draft view. Each request
opens its own session on the slate and works under the board's lock, not the desk's: a draft never waits on a refresh.
"""
from __future__ import annotations

from typing import List, Optional

from fastapi import File, Form, HTTPException, Request, UploadFile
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


def draft_ctx(dg: int, draft_id: Optional[int] = None, error: Optional[str] = None, form: Optional[dict] = None, board: bool = True,
              fix: Optional[int] = None) -> dict:
    """What the section renders: drafts (the slate's records, newest first), ex (the exposure), listed (the Battle Royale
    contests on file), st (the open draft's board: the one asked for, else the newest still being drafted), cfg."""
    from ivan.sports.nba.draft import board as B
    from ivan.sports.nba.draft import contests as C
    from ivan.sports.nba.draft import lists as L
    from ivan.sports.nba.draft import records as R
    from ivan.sports.nba.draft.pool import LOBBY_MAX, settings, spec, spec_of
    sp = spec()
    lst = L.read(dg)
    session = S.session(dg)
    try:
        recs = sorted(R.all_of(dg), key=lambda r: -int(r["id"]))
        if draft_id is None:
            draft_id = next((int(r["id"]) for r in recs if len(r["picks"]) < spec_of(r["contest"]).n_picks), None)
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
        try:
            kept = C.saved()
        except Exception:   # noqa: BLE001 - the picker is a convenience
            kept = []
        return dict(draft=dict(saved=kept, drafts=[dict(id=int(r["id"]), seat=int(r["seat"]), picks=len(r["picks"]), over=len(r["picks"]) >= spec_of(r["contest"]).n_picks, contest=r["contest"]) for r in recs],
                               ex=ex, listed=listed, st=st, fix=fix, lst=dict(n=len(lst["adp"]), at=str(lst.get("at") or ""), source=str(lst.get("source") or "")) if lst else None, night=_night(dg), open_id=int(rec["id"]) if rec is not None else None, error=error, form=form or {},
                               lobby=sp.lobby_size, lobby_max=max(LOBBY_MAX, sp.lobby_size), cfg=settings()))
    finally:
        session.close()


def _section(request: Request, dg: int, draft_id: Optional[int] = None, error: Optional[str] = None, form: Optional[dict] = None):
    return _render(request, "_nba_draft.html", **draft_ctx(dg, draft_id, error, form))


def _board(request: Request, dg: int, draft_id: int, error: Optional[str] = None, fix: Optional[int] = None):
    resp = _render(request, "_nba_draft_board.html", **draft_ctx(dg, draft_id, error, fix=fix))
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
              fee: str = Form(""), payouts: str = Form(""), name: str = Form(""), saved: str = Form(""), teams: str = Form("")):
    """Start a draft: a saved contest picked, else the contest picked from the lobby's list, else the id typed, else the size,
    fee and payouts typed by hand (which saves it for next time). teams: the teams in the draft (empty: the saved contest's
    own, else config battle_royale.lobby_size); a saved contest started at another size is saved as a contest of its own."""
    from ivan.sports.nba.draft import board as B
    from ivan.sports.nba.draft import contests as C
    dg = _dg(request)
    form = dict(seat=seat, contest_id=contest_id, entries=entries, fee=fee, payouts=payouts, name=name, saved=saved, teams=teams)
    session = S.session(dg)
    try:
        cid = (contest_id or contest_pick).strip()
        try:
            if saved.strip():
                contest = C.from_saved(saved.strip(), contest_id=int(cid) if cid.isdigit() else 0)
            elif payouts.strip() and entries.strip():
                contest = C.by_hand(int(entries.replace(",", "")), float(fee or 0), payouts, name=name.strip() or (f"contest {cid}" if cid else "by hand"),
                                    contest_id=int(cid) if cid.isdigit() else 0)
            elif cid.isdigit():
                contest = C.contest(session, int(cid), log=lambda m: None)
            else:
                raise ValueError("pick a saved contest, give the contest's DraftKings id, or type its size, fee and payouts")
            rec = B.new(session, dg, int(seat), C.with_lobby(contest, teams.strip() or None))
        except ValueError as e:
            return _section(request, dg, None, str(e), form)
        except Exception as e:   # noqa: BLE001 - DraftKings did not answer: the by-hand fields are the way through
            return _section(request, dg, None, f"contest: {type(e).__name__}: {e}", form)
    finally:
        session.close()
    return _section(request, dg, int(rec["id"]))


@slate.get("/draft/{draft_id}/board", response_class=HTMLResponse)
def draft_board(request: Request, draft_id: int, fix: Optional[int] = None):
    """fix=K (a pick number, 1-based): the board in correction mode, the next click replaces that pick."""
    return _render(request, "_nba_draft_board.html", **draft_ctx(_dg(request), draft_id, fix=fix))


@slate.post("/draft/night", response_class=HTMLResponse)
def draft_night(request: Request):
    """Load tonight's classic slates this machine does not hold (scripts/nba/draft.py night, a job: its log is the slate page's
    terminal, its progress the bar's strip), so the board holds every game of the night."""
    import sys
    from .core import SCRIPTS, _active, runner
    dg = _dg(request)
    if _active(dg):
        return _section(request, dg, None, "a job is running on this slate; load the night's slates when it is done")
    runner.submit("draft_night", [sys.executable, str(SCRIPTS / "draft.py"), "night", "--slate", str(dg)], meta=dict(step="draft_night", slate=dg))
    return _section(request, dg, None)


@slate.post("/draft/{draft_id}/pick", response_class=HTMLResponse)
def draft_pick(request: Request, draft_id: int, player: str = Form(...), outside: str = Form(""), at: str = Form("")):
    """at=K (a pick number, 1-based): correct that pick in place instead of giving the player to the seat on the clock."""
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    err = None
    session = S.session(dg)
    try:
        if str(at).strip().isdigit():
            B.replace(session, dg, draft_id, int(at) - 1, player, outside=bool(outside))
        else:
            B.pick(session, dg, draft_id, player, outside=bool(outside))
    except ValueError as e:
        err = str(e)
    finally:
        session.close()
    return _board(request, dg, draft_id, err)


@slate.post("/draft/saved/forget", response_class=HTMLResponse)
def draft_saved_forget(request: Request, saved: str = Form("")):
    """Drop a saved contest from the picker (the drafts started in it keep their own copy)."""
    from ivan.sports.nba.draft import contests as C
    dg = _dg(request)
    err = None if (saved.strip() and C.forget(saved.strip())) else "pick the saved contest to forget"
    return _section(request, dg, None, err)


@slate.post("/draft/list", response_class=HTMLResponse)
async def draft_list(request: Request, text: str = Form(""), draft: str = Form(""), file: Optional[UploadFile] = File(None)):
    """The room's list: DraftKings' rankings csv uploaded, or the room's table pasted (one player a line, his name and his
    ADP); neither: the list on file is cleared."""
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    err = None
    source = "pasted"
    try:
        if file is not None and file.filename:
            raw = await file.read()
            if raw.strip():
                text = raw.decode("utf-8-sig", errors="replace")
                source = str(file.filename)
        B.set_list(dg, text, source=source)
    except ValueError as e:
        err = str(e)
    return _section(request, dg, int(draft) if str(draft).strip().isdigit() else None, err)


@slate.post("/draft/{draft_id}/games", response_class=HTMLResponse)
def draft_games(request: Request, draft_id: int, games: List[str] = Form([])):
    """The checked games are the draft's (all or none checked: every game of the night)."""
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    err = None
    session = S.session(dg)
    try:
        B.set_games(session, dg, draft_id, list(games) or None)
    except ValueError as e:
        err = str(e)
    finally:
        session.close()
    return _board(request, dg, draft_id, err)


@slate.post("/draft/{draft_id}/news", response_class=HTMLResponse)
def draft_news(request: Request, draft_id: int, before: str = Form(""), player: str = Form(""), to: str = Form(""), drop: str = Form("")):
    """before: the percent of the contest's pods that drafted before the news. player + to: his place on the list for the
    pods still to draft (a number or "out"). drop: a moved player's key, to take his move back."""
    from ivan.sports.nba.draft import board as B
    dg = _dg(request)
    err = None
    session = S.session(dg)
    try:
        share = None
        if str(before).strip():
            try:
                share = float(str(before).strip().rstrip("%")) / 100.0
            except ValueError:
                raise ValueError(f"drafted before the news: a percent between 0 and 100, not '{before}'") from None
        moves = {}
        if player.strip():
            if not to.strip():
                raise ValueError("give his place on the list now: a number, or out")
            moves[player.strip()] = to.strip()
        if drop.strip():
            moves[drop.strip()] = None
        B.set_news(session, dg, draft_id, before=share, moves=moves or None)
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
