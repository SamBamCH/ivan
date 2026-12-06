"""
The Draft view of any sport: the Battle Royale draft board of one slate over the sport's Board (ivan.core.drafts.board), in
the shared templates (_draft.html, _draft_board.html, _draft_exposure.html). install() registers the routes under `base`;
every action is the Board's, the same functions scripts/<sport>/draft.py calls (ivan.core.drafts.cli):

    GET  <base>                  the section: the slate's drafts, the exposure in money, the new-draft form, the open draft's board
    POST <base>/new              start a draft (seat; a saved contest, a contest id, or the contest    draft.py new [--saved NAME]
                                 typed by hand, which saves it; teams: how many teams the draft has)  [--teams N]
    POST <base>/saved/forget     drop a saved contest from the picker                                  draft.py saved --forget KEY
    POST <base>/contests         read the lobby for the slate's Battle Royale contests                 draft.py contests --fetch
    GET  <base>/{id}/board       one draft's board (fix=K: the next click corrects pick K)             draft.py board ID
    POST <base>/{id}/pick        the player goes to whoever is on the clock                            draft.py pick ID NAME
                                 (at=K: correct pick K in place)                                       draft.py pick ID NAME --at K
                                 (outside=1: a name the slate does not know, the not-listed box)     draft.py pick ID NAME --outside
    POST <base>/{id}/undo        take the last pick back                                               draft.py undo ID
    POST <base>/{id}/delete      remove a draft started by mistake                                     draft.py delete ID
    GET  <base>/exposure         the exposure table alone (it follows every pick)                      draft.py exposure
    POST <base>/list             the room's list (DraftKings' ADP): its csv uploaded, or pasted;      draft.py adp FILE / --clear
                                 neither clears it
    POST <base>/{id}/games       the games this draft is over (the checked ones)                       draft.py games ID KEYS
    POST <base>/{id}/news        the share of pods that drafted before the news, one list move         draft.py news ID --before S --move P=POS
    POST <base>/{id}/values      on=0: the board only records picks; on=1: the values again;           draft.py values ID off|on [--ahead N]
                                 ahead=N: off, but valued from N picks before mine
    POST <base>/{id}/sims        this draft's candidates and rollouts (both empty: the config's)       draft.py sims ID --rollouts N --candidates N

A sport gives install(): slate_of(request) (the slate the request is about, or an HTTPException), render(request, template,
slate, ctx), words (what the templates say in this sport: draft.w) and extra(slate) (more of the section's context: the
NBA's night of slates). Each request opens its own session (Room.session) and works under the Board's lock.

On a consumer (the server, Room.consumer: draft.consumer in the templates) the view asks DraftKings nothing: no lobby search
and no contest by id (a contest is a saved one, the laptop's among them, or typed by hand), and there is no book column
(Room.bankroll is None there).
"""
from __future__ import annotations

from typing import Callable, List, Optional

from fastapi import File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse

from ivan.core.drafts import contests as C
from ivan.core.drafts import lists as L
from ivan.core.drafts.board import Board

SECTION, BOARD, EXPOSURE = "_draft.html", "_draft_board.html", "_draft_exposure.html"
NO_FETCH = ("this desk does not ask DraftKings for a contest: pick a saved contest (the laptop's arrive with Refresh from laptop), "
            "or type its size, fee and payouts")


def words(board: Board, **over) -> dict:
    """What the templates say for a sport; a sport overrides what differs."""
    room = board.room
    return dict(dict(script=room.script, label=room.label, when="on this slate", drafts_title="This slate's drafts",
                     ours="our projection: the mean of the draws", pub="the public number", plays="", pool_title="the pool is the slate's projected players",
                     missing_game="", games_note="a game not listed is not on the slate", outside="", list_example="", contest_example=f"{room.label} Battle Royale $20",
                     pool_note=""), **over)


def draft_ctx(board: Board, slate, draft_id: Optional[int] = None, error: Optional[str] = None, form: Optional[dict] = None, with_board: bool = True,
              fix: Optional[int] = None, w: Optional[dict] = None, extra: Optional[Callable] = None) -> dict:
    """What the section renders: drafts (the slate's records, newest first), ex (the exposure), listed (the Battle Royale
    contests on file), st (the open draft's board: the one asked for, else the newest still being drafted), cfg, w."""
    room = board.room
    sp = room.spec()
    lst = L.read(room.list_path(slate))
    with room.session(slate) as session:
        recs = sorted(board.records(slate), key=lambda r: -int(r["id"]))
        if draft_id is None:
            draft_id = next((int(r["id"]) for r in recs if len(r["picks"]) < room.spec_of(r["contest"]).n_picks), None)
        rec = next((r for r in recs if int(r["id"]) == int(draft_id)), None) if draft_id is not None else None
        st = None
        if rec is not None and with_board:
            try:
                st = board.state_soon(session, slate, rec)
            except Exception as e:   # noqa: BLE001 - the page says what failed
                error = error or f"board: {type(e).__name__}: {e}"
        try:
            ex = board.exposure(session, slate)
        except Exception as e:   # noqa: BLE001
            ex = None; error = error or f"exposure: {type(e).__name__}: {e}"
        try:
            listed = room.listed(session, slate)
        except Exception:   # noqa: BLE001 - a database without the contest table yet
            listed = []
        try:
            kept = C.saved(room)
        except Exception:   # noqa: BLE001 - the picker is a convenience
            kept = []
    more = dict(dict(night=None), **(extra(slate) if extra else {}))
    return dict(draft=dict(saved=kept, drafts=[dict(id=int(r["id"]), seat=int(r["seat"]), picks=len(r["picks"]), over=len(r["picks"]) >= room.spec_of(r["contest"]).n_picks, contest=r["contest"]) for r in recs],
                           ex=ex, listed=listed, st=st, fix=fix, lst=dict(n=len(lst["adp"]), at=str(lst.get("at") or ""), source=str(lst.get("source") or "")) if lst else None,
                           consumer=room.consumer(), open_id=int(rec["id"]) if rec is not None else None, error=error, form=form or {}, lobby=sp.lobby_size, lobby_max=max(room.LOBBY_MAX, sp.lobby_size),
                           cfg=room.settings(), w=w or words(board), **more))


def install(router, board: Board, *, base: str = "/draft", slate_of: Callable[[Request], object], render: Callable, w: Optional[dict] = None,
            extra: Optional[Callable] = None) -> None:
    """Register the Draft view's routes on `router` (a FastAPI app or APIRouter) under `base`."""
    room = board.room
    w = w or words(board)

    def ctx(slate, draft_id=None, error=None, form=None, with_board=True, fix=None):
        return draft_ctx(board, slate, draft_id, error, form, with_board, fix, w=w, extra=extra)

    def section(request: Request, slate, draft_id=None, error=None, form=None):
        return render(request, SECTION, slate, ctx(slate, draft_id, error, form))

    def board_part(request: Request, slate, draft_id: int, error=None, fix=None):
        resp = render(request, BOARD, slate, ctx(slate, draft_id, error, fix=fix))
        resp.headers["HX-Trigger"] = "draft-changed"                  # the exposure table and the drafts list read again
        return resp

    @router.get(base, response_class=HTMLResponse)
    def draft_section(request: Request, draft: Optional[int] = None):
        return section(request, slate_of(request), draft)

    @router.get(base + "/exposure", response_class=HTMLResponse)
    def draft_exposure(request: Request, draft: Optional[int] = None):
        slate = slate_of(request)
        return render(request, EXPOSURE, slate, ctx(slate, draft, with_board=False))

    @router.post(base + "/contests", response_class=HTMLResponse)
    def draft_contests(request: Request):
        slate = slate_of(request)
        if room.consumer():
            return section(request, slate, None, NO_FETCH)
        try:
            with room.session(slate) as session:
                n = room.fetch_contests(session, slate, log=lambda m: None)
            err = None if n else "the lobby lists no Battle Royale contest for this slate: give the contest's id, or type its size and payouts"
        except Exception as e:   # noqa: BLE001 - DraftKings did not answer
            err = f"lobby: {type(e).__name__}: {e}"
        return section(request, slate, None, err)

    @router.post(base + "/new", response_class=HTMLResponse)
    def draft_new(request: Request, seat: int = Form(...), contest_id: str = Form(""), contest_pick: str = Form(""), entries: str = Form(""),
                  fee: str = Form(""), payouts: str = Form(""), name: str = Form(""), saved: str = Form(""), teams: str = Form("")):
        """Start a draft: a saved contest picked, else the contest picked from the lobby's list, else the id typed, else the
        size, fee and payouts typed by hand (which saves it for next time). teams: the teams in the draft (empty: the saved
        contest's own, else config battle_royale.lobby_size); a saved contest started at another size is saved as a contest
        of its own."""
        slate = slate_of(request)
        form = dict(seat=seat, contest_id=contest_id, entries=entries, fee=fee, payouts=payouts, name=name, saved=saved, teams=teams)
        cid = (contest_id or contest_pick).strip()
        try:
            with room.session(slate) as session:
                if saved.strip():
                    contest = C.from_saved(room, saved.strip(), contest_id=int(cid) if cid.isdigit() else 0)
                elif payouts.strip() and entries.strip():
                    contest = C.by_hand(int(entries.replace(",", "")), float(fee or 0), payouts, name=name.strip() or (f"contest {cid}" if cid else "by hand"),
                                        contest_id=int(cid) if cid.isdigit() else 0)
                elif cid.isdigit() and room.consumer():
                    raise ValueError(NO_FETCH)
                elif cid.isdigit():
                    contest = room.contest(session, int(cid), log=lambda m: None)
                else:
                    raise ValueError("pick a saved contest, give the contest's DraftKings id, or type its size, fee and payouts")
                rec = board.new(session, slate, int(seat), C.with_lobby(room, contest, teams.strip() or None))
        except ValueError as e:
            return section(request, slate, None, str(e), form)
        except Exception as e:   # noqa: BLE001 - DraftKings did not answer: the by-hand fields are the way through
            return section(request, slate, None, f"contest: {type(e).__name__}: {e}", form)
        return section(request, slate, int(rec["id"]))

    @router.get(base + "/{draft_id}/board", response_class=HTMLResponse)
    def draft_board(request: Request, draft_id: int, fix: Optional[int] = None):
        """fix=K (a pick number, 1-based): the board in correction mode, the next click replaces that pick."""
        slate = slate_of(request)
        return render(request, BOARD, slate, ctx(slate, draft_id, fix=fix))

    @router.post(base + "/{draft_id}/pick", response_class=HTMLResponse)
    def draft_pick(request: Request, draft_id: int, player: str = Form(...), outside: str = Form(""), at: str = Form("")):
        """at=K (a pick number, 1-based): correct that pick in place instead of giving the player to the seat on the clock."""
        slate = slate_of(request)
        err = None
        try:
            with room.session(slate) as session:
                if str(at).strip().isdigit():
                    board.replace(session, slate, draft_id, int(at) - 1, player, outside=bool(outside))
                else:
                    board.pick(session, slate, draft_id, player, outside=bool(outside))
        except ValueError as e:
            err = str(e)
        return board_part(request, slate, draft_id, err)

    @router.post(base + "/saved/forget", response_class=HTMLResponse)
    def draft_saved_forget(request: Request, saved: str = Form("")):
        """Drop a saved contest from the picker (the drafts started in it keep their own copy)."""
        slate = slate_of(request)
        err = None if (saved.strip() and C.forget(room, saved.strip())) else "pick the saved contest to forget"
        return section(request, slate, None, err)

    @router.post(base + "/list", response_class=HTMLResponse)
    async def draft_list(request: Request, text: str = Form(""), draft: str = Form(""), file: Optional[UploadFile] = File(None)):
        """The room's list: DraftKings' rankings csv uploaded, or the room's table pasted (one player a line, his name and his
        ADP); neither: the list on file is cleared."""
        slate = slate_of(request)
        err = None
        source = "pasted"
        try:
            if file is not None and file.filename:
                raw = await file.read()
                if raw.strip():
                    text = raw.decode("utf-8-sig", errors="replace")
                    source = str(file.filename)
            board.set_list(slate, text, source=source)
        except ValueError as e:
            err = str(e)
        return section(request, slate, int(draft) if str(draft).strip().isdigit() else None, err)

    @router.post(base + "/{draft_id}/games", response_class=HTMLResponse)
    def draft_games(request: Request, draft_id: int, games: List[str] = Form([])):
        """The checked games are the draft's (all or none checked: every game of the pool)."""
        slate = slate_of(request)
        err = None
        try:
            with room.session(slate) as session:
                board.set_games(session, slate, draft_id, list(games) or None)
        except ValueError as e:
            err = str(e)
        return board_part(request, slate, draft_id, err)

    @router.post(base + "/{draft_id}/news", response_class=HTMLResponse)
    def draft_news(request: Request, draft_id: int, before: str = Form(""), player: str = Form(""), to: str = Form(""), drop: str = Form("")):
        """before: the percent of the contest's pods that drafted before the news. player + to: his place on the list for the
        pods still to draft (a number or "out"). drop: a moved player's key, to take his move back."""
        slate = slate_of(request)
        err = None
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
            with room.session(slate) as session:
                board.set_news(session, slate, draft_id, before=share, moves=moves or None)
        except ValueError as e:
            err = str(e)
        return board_part(request, slate, draft_id, err)

    @router.post(base + "/{draft_id}/values", response_class=HTMLResponse)
    def draft_values(request: Request, draft_id: int, on: str = Form(""), ahead: str = Form("")):
        """This draft's values off (the board only records picks) or on; ahead: with them off, valued from that many picks
        before mine."""
        slate = slate_of(request)
        err = None
        try:
            board.set_values(slate, draft_id, None if on.strip() == "" else on.strip() not in ("0", "off"), ahead=ahead)
        except ValueError as e:
            err = str(e)
        return board_part(request, slate, draft_id, err)

    @router.post(base + "/{draft_id}/sims", response_class=HTMLResponse)
    def draft_sims(request: Request, draft_id: int, rollouts: str = Form(""), candidates: str = Form("")):
        """How much this draft's board computes at every pick; an empty box goes back to the config's."""
        slate = slate_of(request)
        err = None
        try:
            board.set_sims(slate, draft_id, rollouts=rollouts, candidates=candidates, reset=True)
        except ValueError as e:
            err = str(e)
        return board_part(request, slate, draft_id, err)

    @router.post(base + "/{draft_id}/undo", response_class=HTMLResponse)
    def draft_undo(request: Request, draft_id: int):
        slate = slate_of(request)
        err = None
        try:
            board.undo(slate, draft_id)
        except ValueError as e:
            err = str(e)
        return board_part(request, slate, draft_id, err)

    @router.post(base + "/{draft_id}/delete", response_class=HTMLResponse)
    def draft_delete(request: Request, draft_id: int):
        slate = slate_of(request)
        board.delete(slate, draft_id)
        return section(request, slate, None)
