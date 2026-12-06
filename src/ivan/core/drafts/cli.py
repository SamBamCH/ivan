# src/ivan/core/drafts/cli.py
"""
The draft board from a terminal, for any sport: scripts/<sport>/draft.py is main(board, ...) over the sport's Board, so a
command and the Draft view's button call the same function.

    contests [--fetch] · new · saved [--forget KEY] · pick ID NAME [--at K] [--outside] · undo ID · board ID [--rows N] ·
    list · exposure · delete ID · sim · adp FILE [--clear] · games ID [KEYS] [--show] · news ID [--before S] [--move P=POS] ·
values ID on|off [--ahead N] · sims ID [--rollouts N] [--candidates N] [--reset] · fit [--dry]

A sport adds its own commands through `extra` ({name: (add arguments, run)}): the NBA's `night`.
"""
from __future__ import annotations

import argparse
import sys
from typing import Callable, Dict, Optional, Tuple

from ivan.core.drafts import contests as C
from ivan.core.drafts import fit as F
from ivan.core.drafts.board import Board


def log(m: str) -> None:
    print(m, flush=True)


def money(v) -> str:
    return "" if v is None else f"${v:,.2f}"


def contest_of(board: Board, session, a):
    """--saved NAME (a contest kept from an earlier draft), else --contest ID (DraftKings), else --entries / --fee / --payouts typed by hand."""
    room = board.room
    if getattr(a, "saved", None):
        c = C.from_saved(room, a.saved, contest_id=a.contest or 0)
    elif a.contest:
        c = room.contest(session, a.contest, log=log)
    elif a.entries and a.payouts:
        c = C.by_hand(a.entries, a.fee or 0.0, a.payouts, name=a.name or "by hand")
    else:
        c = None
    if c is not None:
        return C.with_lobby(room, c, a.teams)                         # --teams: the teams in the draft (none: the contest's own, else the config's)
    raise SystemExit("give the contest: --saved NAME (draft.py saved lists them), --contest ID, or --entries N --fee F --payouts '1:2500, 2:1000, 3-5:300'")


def add_contest_args(p) -> None:
    p.add_argument("--seat", type=int, required=True, help="my seat in the lobby, 1 to the draft's teams (seat 1 picks first)")
    p.add_argument("--teams", type=int, default=None, help="the teams in the draft (default: the saved contest's own, else config battle_royale.lobby_size)")
    p.add_argument("--contest", type=int, default=None, help="the DraftKings contest id the draft is in")
    p.add_argument("--saved", default=None, help="a saved contest: its key, or a piece of its name (draft.py saved lists them)")
    p.add_argument("--entries", type=int, default=None, help="by hand: the contest's size")
    p.add_argument("--fee", type=float, default=None, help="by hand: the entry fee")
    p.add_argument("--payouts", default=None, help="by hand: '1:2500, 2:1000, 3-5:300'")
    p.add_argument("--name", default=None, help="by hand: a name for the contest")


def print_board(st: dict, rows: int) -> None:
    c = st["contest"]
    log(f"draft {st['draft']} · {c['name']} · {st['lobby']} teams · {c['entries']:,} entries · ${c['fee']:g} · seat {st['seat']} · pick {min(st['k'] + 1, st['n_picks'])} of {st['n_picks']}"
        + (" · over" if st["over"] else f" · on the clock: seat {st['on_clock']}{' (me)' if st['mine'] else ''}"))
    info = st["info"]
    lst = info.get("list")
    log(("list: " + (f"{lst['n']} players pasted {lst['at']}, {lst['matched']} in the pool" if lst else "none on file (the public number orders the room)"))
        + (f" · tau {info['tau']:g} · field {info['field_teams']:,} teams, {info['field_distinct']:,} different" if info.get("field_teams") else "")
        + (f" · {st['before_used']:.0%} of the pods drafted before the news" if st.get("before_used") else ""))
    for m in st.get("moves") or []:
        log(f"  news: {m['name']} -> {m['to']}")
    if st.get("book"):
        b = st["book"]
        log(f"book: {b['n']} other finished team(s), fees {money(b['fees'])}, expected {money(b['ev'])}; bankroll {money(b['bankroll'])} ({b['source']}); the board is ordered by {st.get('rank_by')}, the best row marked by {st.get('value_by')}")
    if st.get("cover"):
        c = st["cover"]
        log(f"covered already by my {c['n']} finished team(s): one is paid in {c['paid']:.0%} of the worlds, 10x this fee in {c['x10']:.1%}, 100x in {c['x100']:.1%}; the best of them averages {money(c['mean'])}")
        log("  big nights my teams win in: " + " · ".join(f"{p['name']} {p['covered']:.1f}" + (f" x{p['held']}" if p["held"] else "") for p in c["most"]))
        log("  big nights not covered:     " + " · ".join(f"{p['name']} {p['covered']:.1f}" for p in c["least"]))
    log(f"pool {info['players']} players, {info['worlds']} worlds, projected {info['projected_at']:%H:%M:%S}" if info.get("projected_at") else ("pool empty" if not info.get("players") else f"pool {info['players']} players, {info['worlds']} worlds"))
    log(f"games ({len(info['games'])}) from slate(s) {', '.join(str(x) for x in info['slates'])}: {' '.join(info['games'])}  (a game not listed has no projection)")
    if st.get("empty"):
        log(st["empty"]); return
    for w in st["warn"]:
        log(f"! {w}")
    if st["my"]:
        m = st["my"]
        log(f"my team ({m['n']}): expected {money(m['ev'])} on ${m['fee']:g} · cash {m['cash']:.0%} · mean {m['mean']:.1f}")
    log("      " + "".join(f"{'seat ' + str(i + 1) + ('*' if i + 1 == st['seat'] else ''):<20}" for i in range(len(st["teams"]))))
    for g in st["grid"]:
        log(f"  R{g['round']} {'>' if g['forward'] else '<'} " + "".join(f"{(('[' + str(c['n']) + ']') if c['current'] else (c['name'] or '.'))[:18]:<20}" for c in g["cells"]))
    if st["my_next"] is None:
        return
    log((f"values off: picks only (draft.py values {st['draft']} on)  my pick {st['my_next'] + 1}" if not st.get("valued", True) else f"valuing my pick {st['my_next'] + 1}") + ("" if st["mine"] else f" ({st['picks_until']} picks away)") + f"  [{st['seconds']}s]"
        + ("  team $: off the even prize table (the top 1% share their prizes), my later picks down this order; real $: the contest's own table" if st.get("valued", True) else ""))
    log(f"{'':>3} {'player':<26} {'pos':<6} {'team':<4} {'ours':>5} {'pub':>5} {'ADP':>5} {'own':>6} {'plays':>5} {'team $':>8} {'real $':>8} {'book':>8} {'new':>8} {'mine':>4} {'cov':>4} {'gap':>7} {'±':>5} {'w/mine':>6} {'cash':>5} {'top1%':>5} {'win':>6} {'gone@next':>9} {'gone after':>10}")
    for i, r in enumerate(st["rows"][:rows], 1):
        if r.get("turn"):
            log(f"    - - - - - {r['turn']['n']} gone by my pick {r['turn']['pick']} (straight down the ADP order) - - - - -")
        ev = money(r["ev"]); gap = "" if r["gap"] is None else f"{r['gap']:+.2f}"; se = "" if r["gap_se"] is None else f"{2 * r['gap_se']:.2f}"
        cash = "" if r["cash"] is None else f"{r['cash']:.0%}"
        pct = lambda v: "" if v is None else f"{v:.0%}"   # noqa: E731
        top = "" if r["top"] is None else f"{r['top']:.1%}"; win = "" if r.get("win") is None else f"{r['win']:.2%}"; wm = "" if r.get("with_mine") is None else f"{r['with_mine']:.2f}"
        flag = (" <best" if r.get("best") else "") + ("" if r["legal"] else " (no seat)") + (" stack" if r["stack"] else "") + (f" {r['status']}" if r["status"] and r["status"] != "None" else "")
        flag += (f" (list now: {'off' if r['now'] is None else format(r['now'], 'g')})" if r.get("moved") else "")
        plays = "" if r["p_on"] >= 0.97 else f"{r['p_on']:.0%}"
        mine = f"x{r['held']}" if r["held"] else ""; cov = "" if r["covered"] is None else f"{r['covered']:.1f}"
        log(f"{i:>3} {r['name']:<26} {r['pos']:<6} {r['team']:<4} {r['ours']:>5.1f} {r['pub']:>5.1f} {r['lst']:>5.1f} {r['own']:>6.1%} {plays:>5} {ev:>8} {money(r.get('real')):>8} {money(r['book']):>8} {money(r['new']):>8} {mine:>4} {cov:>4} {gap:>7} {se:>5} {wm:>6} {cash:>5} {top:>5} {win:>6} {pct(r['gone_next']):>9} {pct(r['gone_after']):>10}{flag}")


Extra = Dict[str, Tuple[Callable, Callable]]


def main(board: Board, *, doc: str, add_slate_arg: Callable, open_slate: Callable, extra: Optional[Extra] = None, argv=None) -> int:
    """add_slate_arg(parser): the sport's --slate on a parser. open_slate(args) -> (slate, session), the session closed by the
    caller's process end. extra: {command: (add_args(subparser), run(args, slate, session) -> exit code)}."""
    room = board.room
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_slate_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("contests"); p.add_argument("--fetch", action="store_true", help="read the DraftKings lobby first")
    add_contest_args(sub.add_parser("new"))
    p = sub.add_parser("pick"); p.add_argument("draft", type=int); p.add_argument("player")
    p.add_argument("--at", type=int, default=None, help="correct pick number K in place (1 = the first pick) instead of picking for the seat on the clock")
    p.add_argument("--outside", action="store_true", help="record a name the slate does not know (a player without a projection)")
    p = sub.add_parser("undo"); p.add_argument("draft", type=int)
    p = sub.add_parser("board"); p.add_argument("draft", type=int); p.add_argument("--rows", type=int, default=25)
    sub.add_parser("list")
    sub.add_parser("exposure")
    p = sub.add_parser("delete"); p.add_argument("draft", type=int)
    p = sub.add_parser("sim"); add_contest_args(p); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("saved"); p.add_argument("--forget", default=None, metavar="KEY", help="drop this saved contest")
    p = sub.add_parser("adp"); p.add_argument("file", nargs="?", default=None, help="DraftKings' rankings csv, or a text file: one player a line, his name and his ADP ('-': stdin)")
    p.add_argument("--clear", action="store_true", help="drop the list on file (the public number orders the room)")
    p = sub.add_parser("games"); p.add_argument("draft", type=int); p.add_argument("keys", nargs="*", help="game keys (BOS-NYK); none: every game of the pool")
    p.add_argument("--show", action="store_true", help="list the pool's games and which are in the draft; change nothing")
    p = sub.add_parser("news"); p.add_argument("draft", type=int)
    p.add_argument("--before", type=float, default=None, help="the share (0-1) of the contest's pods that drafted before the news")
    p.add_argument("--move", action="append", default=[], metavar="PLAYER=POSITION", help="his place on the list for the pods still to draft: a number, 'out', or empty to drop the move")
    p = sub.add_parser("values"); p.add_argument("draft", type=int); p.add_argument("to", choices=("on", "off"), help="off: the board only records picks; on: the values again")
    p.add_argument("--ahead", type=int, default=None, help="with the values off: value the board all the same from this many picks before mine (0: never)")
    p = sub.add_parser("sims"); p.add_argument("draft", type=int)
    p.add_argument("--rollouts", type=int, default=None, help="the finished drafts rolled for each candidate at every pick of this draft")
    p.add_argument("--candidates", type=int, default=None, help="the players valued at every pick: the next off the room's list that my roster can seat")
    p.add_argument("--reset", action="store_true", help="back to config battle_royale's")
    p = sub.add_parser("fit"); p.add_argument("--dry", action="store_true", help="print the fit, write nothing")
    for name, (add_args, _) in (extra or {}).items():
        add_args(sub.add_parser(name))
    for sp in sub.choices.values():
        add_slate_arg(sp)
    a = ap.parse_args(argv)
    try:
        slate, session = open_slate(a)
        if a.cmd in (extra or {}):
            return int(extra[a.cmd][1](a, slate, session) or 0)
        if a.cmd == "contests":
            if a.fetch:
                room.fetch_contests(session, slate, log=log)
            rows = room.listed(session, slate)
            for r in rows:
                log(f"{r['contest_id']:>11}  {r['name']:<60} ${r['fee']:g}  {r['entries']:,} entries  dg {r['draft_group']}{'' if r['paid'] else '  (payouts not on file yet)'}")
            if not rows:
                log("no Battle Royale contest on file for this slate: give `new` the contest id (--contest) or type it by hand")
        elif a.cmd == "new":
            rec = board.new(session, slate, a.seat, contest_of(board, session, a))
            log(f"draft {rec['id']} started on slate {room.key(slate)}: seat {rec['seat']} of {rec['contest']['lobby']}, {rec['contest']['name']} ({rec['contest']['entries']:,} entries, ${rec['contest']['fee']:g})")
        elif a.cmd == "pick":
            if a.at:
                rec = board.replace(session, slate, a.draft, a.at - 1, a.player, outside=a.outside)
                last = rec["picks"][a.at - 1]
            else:
                rec = board.pick(session, slate, a.draft, a.player, outside=a.outside)
                last = rec["picks"][-1]
            log(f"draft {rec['id']} pick {last['k'] + 1}: seat {last['seat']} takes {last['name']}")
        elif a.cmd == "undo":
            rec = board.undo(slate, a.draft)
            log(f"draft {rec['id']}: {len(rec['picks'])} picks stand")
        elif a.cmd == "board":
            print_board(board.state(session, slate, board.record(slate, a.draft), log=log), a.rows)
        elif a.cmd == "list":
            recs = board.records(slate)
            for rec in recs:
                c = rec["contest"]
                log(f"draft {rec['id']}: seat {rec['seat']}, {len(rec['picks'])} picks, {c['name']} ({c['entries']:,} entries, ${c['fee']:g}), started {rec['created_at']}")
            if not recs:
                log(f"no drafts on slate {room.key(slate)}")
        elif a.cmd == "exposure":
            ex = board.exposure(session, slate)
            log(f"{ex['n_drafts']} drafts · fees in {money(ex['fees'])} · expected winnings {money(ex['ev'])} on the {ex['valued']} finished team(s)")
            for d in ex["drafts"]:
                log(f"  draft {d['id']}: seat {d['seat']}, {d['n']} of mine{'' if d['over'] else ' (drafting)'}, fee {money(d['fee'])}" + (f", expected {money(d['ev'])}, cash {d['cash']:.0%}" if d["full"] and d["ev"] is not None else ""))
            log(f"{'player':<26} {'team':<4} {'drafts':>6} {'share':>6} {'fees in':>9} {'expected':>9}")
            for r in ex["players"]:
                log(f"{r['name']:<26} {r['team']:<4} {r['n']:>6} {r['share']:>6.0%} {money(r['fees']):>9} {money(r['ev']):>9}{'' if r['in_pool'] else '  (not in the pool now)'}")
        elif a.cmd == "delete":
            log(f"draft {a.draft} {'deleted' if board.delete(slate, a.draft) else 'was not on file'}")
        elif a.cmd == "saved":
            if a.forget:
                log(f"{a.forget}: {'forgotten' if C.forget(room, a.forget) else 'not a saved contest key'}")
            rows = C.saved(room)
            for r in rows:
                log(f"{r['key']}  {r['name']:<44} {r['lobby']} teams  ${r['fee']:g}  {r['entries']:,} entries  1st {money(r['first'])}  pays {r['paid']:,}  (last used {r.get('saved_at') or '?'})")
            if not rows:
                log("no saved contest: start a draft with a contest typed by hand (new --entries N --fee F --payouts ...) and it is kept")
        elif a.cmd == "adp":
            if a.clear:
                log("list cleared" if board.set_list(slate, "")["cleared"] else "no list was on file")
            else:
                if not a.file:
                    raise ValueError("give the file holding the list (or - for stdin), or --clear")
                text = sys.stdin.read() if a.file == "-" else open(a.file, encoding="utf-8-sig").read()
                out = board.set_list(slate, text, source=("stdin" if a.file == "-" else a.file))
                lst = room.pool_info(slate, room.load_pool(session, slate))["list"]
                if out.get("columns"):
                    log(f"csv columns read: player = {out['columns']['names']}, ADP = {out['columns']['adp_name'] or 'none found: the order of the rows'}"
                        f", position = {out['columns'].get('position_name') or 'none found'}")
                if out.get("positions"):
                    log(f"room positions: {out['positions']} read"
                        + ("; moved since the last list: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in sorted(out["moved"].items())) if out.get("moved") else ""))
                log(f"list: {out['n']} players read, {lst['matched']} in the pool" + (f"; on the list but not in the pool: {', '.join(lst['missing'])}" if lst["missing"] else "")
                    + (f"; in the pool but not on the list: {', '.join(lst['unlisted'])}" if lst["unlisted"] else ""))
        elif a.cmd == "games":
            if not a.show:
                board.set_games(session, slate, a.draft, a.keys or None)
            rec = board.record(slate, a.draft)
            on = set(rec.get("games") or [])
            for g in board.games(session, slate):
                log(f"  {'x' if (not on or g['key'] in on) else ' '} {g['key']:<9} {g['tip'] or ''}  {g['players']} players")
        elif a.cmd == "news":
            moves = {}
            for m in a.move:
                if "=" not in m:
                    raise ValueError(f"--move '{m}': write PLAYER=POSITION (a number, out, or nothing to drop the move)")
                name, to = m.split("=", 1)
                moves[name.strip()] = to.strip() or None
            rec = board.set_news(session, slate, a.draft, before=a.before, moves=moves or None)
            log(f"draft {rec['id']}: {float(rec.get('before') or 0):.0%} of the pods drafted before the news; moves: {rec.get('moves') or 'none'}")
        elif a.cmd == "values":
            rec = board.set_values(slate, a.draft, a.to == "on", ahead=a.ahead)
            log(f"draft {a.draft}: values {a.to}" + ("" if a.to == "on" else " (picks are recorded, nothing is valued" + (f" until my pick is {rec['ahead']} away or fewer)" if rec.get("ahead") else ")")))
        elif a.cmd == "sims":
            s = board.sims_of(board.set_sims(slate, a.draft, rollouts=a.rollouts, candidates=a.candidates, reset=a.reset))
            log(f"draft {a.draft}: {s['candidates']} candidates x {s['rollouts']} rollouts at every pick" + (f" (set on this draft: {s['own']})" if s["own"] else " (the config's)"))
        elif a.cmd == "fit":
            F.fit(room, write=not a.dry, log=log)
        elif a.cmd == "sim":
            out = board.mock(session, slate, a.seat, contest_of(board, session, a), seed=a.seed, log=log)
            m = out["my"]; secs = out["seconds"]
            log(f"my team: expected {money(m['ev'])} · cash {m['cash']:.0%} · top 1% {m['top']:.1%} · mean {m['mean']:.1f}")
            log(f"board time per pick: mean {sum(secs) / len(secs):.2f}s, max {max(secs):.2f}s")
    except ValueError as e:
        log(f"error: {e}")
        return 1
    return 0
