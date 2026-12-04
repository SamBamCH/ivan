#!/usr/bin/env python3
"""
scripts/nba/draft.py

The Battle Royale draft board from a terminal: everything the desk's Draft view does (docs/nba/battle-royale.md,
docs/web/nba-desk.md). Both call ivan.sports.nba.draft.board.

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
import argparse

from ivan.sports.nba import slates as S
from ivan.sports.nba.draft import board as B
from ivan.sports.nba.draft import contests as C
from ivan.sports.nba.draft import records as R


def log(m: str) -> None:
    print(m, flush=True)


def contest_of(session, a):
    """--saved NAME (a contest kept from an earlier draft), else --contest ID (DraftKings), else --entries / --fee / --payouts typed by hand."""
    if getattr(a, "saved", None):
        c = C.from_saved(a.saved, contest_id=a.contest or 0)
    elif a.contest:
        c = C.contest(session, a.contest, log=log)
    elif a.entries and a.payouts:
        c = C.by_hand(a.entries, a.fee or 0.0, a.payouts, name=a.name or "by hand")
    else:
        c = None
    if c is not None:
        return C.with_lobby(c, a.teams)                               # --teams: the teams in the draft (none: the contest's own, else the config's)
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


def money(v) -> str:
    return "" if v is None else f"${v:,.2f}"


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
        log(f"book: {b['n']} other finished team(s), fees {money(b['fees'])}, expected {money(b['ev'])}; bankroll {money(b['bankroll'])} ({b['source']}); the board is ordered by {st.get('rank_by')}")
    if st.get("cover"):
        c = st["cover"]
        log(f"covered already by my {c['n']} finished team(s): one is paid in {c['paid']:.0%} of the worlds, 10x this fee in {c['x10']:.1%}, 100x in {c['x100']:.1%}; the best of them averages {money(c['mean'])}")
        log("  big nights my teams win in: " + " · ".join(f"{p['name']} {p['covered']:.1f}" + (f" x{p['held']}" if p["held"] else "") for p in c["most"]))
        log("  big nights not covered:     " + " · ".join(f"{p['name']} {p['covered']:.1f}" for p in c["least"]))
    log(f"pool {info['players']} players, {info['worlds']} worlds, projected {info['projected_at']:%H:%M:%S}" if info.get("projected_at") else "pool empty")
    log(f"games ({len(info['games'])}) from slate(s) {', '.join(str(x) for x in info['slates'])}: {' '.join(info['games'])}  (a game of the night not listed has no projection: load its slate)")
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
    log(f"valuing my pick {st['my_next'] + 1}" + ("" if st["mine"] else f" ({st['picks_until']} picks away)") + f"  [{st['seconds']}s]")
    log(f"{'':>3} {'player':<26} {'pos':<6} {'team':<4} {'ours':>5} {'pub':>5} {'list':>5} {'own':>6} {'plays':>5} {'ev':>8} {'book':>8} {'new':>8} {'mine':>4} {'cov':>4} {'gap':>7} {'±':>5} {'cash':>5} {'gone@next':>9} {'gone after':>10}")
    for i, r in enumerate(st["rows"][:rows], 1):
        ev = money(r["ev"]); gap = "" if r["gap"] is None else f"{r['gap']:+.2f}"; se = "" if r["gap_se"] is None else f"{2 * r['gap_se']:.2f}"
        cash = "" if r["cash"] is None else f"{r['cash']:.0%}"
        flag = ("" if r["legal"] else " (no seat)") + (" stack" if r["stack"] else "") + (f" {r['status']}" if r["status"] and r["status"] != "None" else "")
        flag += (f" (list now: {'off' if r['now'] is None else format(r['now'], 'g')})" if r.get("moved") else "")
        plays = "" if r["p_on"] >= 0.97 else f"{r['p_on']:.0%}"
        mine = f"x{r['held']}" if r["held"] else ""; cov = "" if r["covered"] is None else f"{r['covered']:.1f}"
        log(f"{i:>3} {r['name']:<26} {r['pos']:<6} {r['team']:<4} {r['ours']:>5.1f} {r['pub']:>5.1f} {r['lst']:>5.1f} {r['own']:>6.1%} {plays:>5} {ev:>8} {money(r['book']):>8} {money(r['new']):>8} {mine:>4} {cov:>4} {gap:>7} {se:>5} {cash:>5} {r['gone_next']:>9.0%} {r['gone_after']:>10.0%}{flag}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("contests"); p.add_argument("--fetch", action="store_true", help="read the DraftKings lobby first")
    add_contest_args(sub.add_parser("new"))
    p = sub.add_parser("pick"); p.add_argument("draft", type=int); p.add_argument("player")
    p.add_argument("--at", type=int, default=None, help="correct pick number K in place (1 = the first pick) instead of picking for the seat on the clock")
    p.add_argument("--outside", action="store_true", help="record a name no held slate knows (a player of a game without a projection)")
    p = sub.add_parser("undo"); p.add_argument("draft", type=int)
    p = sub.add_parser("board"); p.add_argument("draft", type=int); p.add_argument("--rows", type=int, default=25)
    p = sub.add_parser("night"); p.add_argument("--odds", action="store_true", help="fetch the props for the slates loaded (odds-API credits); default: free, history only")
    sub.add_parser("list")
    sub.add_parser("exposure")
    p = sub.add_parser("delete"); p.add_argument("draft", type=int)
    p = sub.add_parser("sim"); add_contest_args(p); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("saved"); p.add_argument("--forget", default=None, metavar="KEY", help="drop this saved contest")
    p = sub.add_parser("adp"); p.add_argument("file", nargs="?", default=None, help="a text file: one player a line, his name and his ADP ('-': stdin)")
    p.add_argument("--clear", action="store_true", help="drop the list on file (the public number orders the room)")
    p = sub.add_parser("games"); p.add_argument("draft", type=int); p.add_argument("keys", nargs="*", help="game keys (BOS-NYK); none: every game of the night")
    p.add_argument("--show", action="store_true", help="list the night's games and which are in the draft; change nothing")
    p = sub.add_parser("news"); p.add_argument("draft", type=int)
    p.add_argument("--before", type=float, default=None, help="the share (0-1) of the contest's pods that drafted before the news")
    p.add_argument("--move", action="append", default=[], metavar="PLAYER=POSITION", help="his place on the list for the pods still to draft: a number, 'out', or empty to drop the move")
    p = sub.add_parser("fit"); p.add_argument("--dry", action="store_true", help="print the fit, write nothing")
    for sp in sub.choices.values():
        S.add_arg(sp)
    a = ap.parse_args()
    dg, session = S.open(a.slate)
    try:
        if a.cmd == "contests":
            if a.fetch:
                C.fetch(session, dg, log=log)
            rows = C.listed(session, dg)
            for r in rows:
                log(f"{r['contest_id']:>11}  {r['name']:<60} ${r['fee']:g}  {r['entries']:,} entries  dg {r['draft_group']}{'' if r['paid'] else '  (payouts not on file yet)'}")
            if not rows:
                log("no Battle Royale contest on file for this slate: give `new` the contest id (--contest) or type it by hand")
        elif a.cmd == "new":
            rec = B.new(session, dg, a.seat, contest_of(session, a))
            log(f"draft {rec['id']} started on slate {dg}: seat {rec['seat']} of {rec['contest']['lobby']}, {rec['contest']['name']} ({rec['contest']['entries']:,} entries, ${rec['contest']['fee']:g})")
        elif a.cmd == "pick":
            if a.at:
                rec = B.replace(session, dg, a.draft, a.at - 1, a.player, outside=a.outside)
                last = rec["picks"][a.at - 1]
            else:
                rec = B.pick(session, dg, a.draft, a.player, outside=a.outside)
                last = rec["picks"][-1]
            log(f"draft {rec['id']} pick {last['k'] + 1}: seat {last['seat']} takes {last['name']}")
        elif a.cmd == "night":
            from ivan.sports.nba.draft import night as N
            out = N.load_night(dg, log=log, odds=a.odds)
            log(f"tonight's held slates: {', '.join(str(x) for x in out['slates'])}" + (f"; failed: {', '.join(str(x) for x in out['failed'])}" if out["failed"] else ""))
            return 1 if out["failed"] else 0
        elif a.cmd == "undo":
            rec = B.undo(dg, a.draft)
            log(f"draft {rec['id']}: {len(rec['picks'])} picks stand")
        elif a.cmd == "board":
            rec = R.load(dg, a.draft)
            if rec is None:
                raise ValueError(f"no draft {a.draft} on slate {dg}")
            print_board(B.state(session, dg, rec, log=log), a.rows)
        elif a.cmd == "list":
            for rec in R.all_of(dg):
                c = rec["contest"]
                log(f"draft {rec['id']}: seat {rec['seat']}, {len(rec['picks'])} picks, {c['name']} ({c['entries']:,} entries, ${c['fee']:g}), started {rec['created_at']}")
            if not R.ids(dg):
                log(f"no drafts on slate {dg}")
        elif a.cmd == "exposure":
            ex = B.exposure(session, dg)
            log(f"{ex['n_drafts']} drafts · fees in {money(ex['fees'])} · expected winnings {money(ex['ev'])} on the {ex['valued']} finished team(s)")
            for d in ex["drafts"]:
                log(f"  draft {d['id']}: seat {d['seat']}, {d['n']} of mine{'' if d['over'] else ' (drafting)'}, fee {money(d['fee'])}" + (f", expected {money(d['ev'])}, cash {d['cash']:.0%}" if d["full"] else ""))
            log(f"{'player':<26} {'team':<4} {'drafts':>6} {'share':>6} {'fees in':>9} {'expected':>9}")
            for r in ex["players"]:
                log(f"{r['name']:<26} {r['team']:<4} {r['n']:>6} {r['share']:>6.0%} {money(r['fees']):>9} {money(r['ev']):>9}{'' if r['in_pool'] else '  (not in the pool now)'}")
        elif a.cmd == "delete":
            log(f"draft {a.draft} {'deleted' if B.delete(dg, a.draft) else 'was not on file'}")
        elif a.cmd == "saved":
            if a.forget:
                log(f"{a.forget}: {'forgotten' if C.forget(a.forget) else 'not a saved contest key'}")
            rows = C.saved()
            for r in rows:
                log(f"{r['key']}  {r['name']:<44} {r['lobby']} teams  ${r['fee']:g}  {r['entries']:,} entries  1st {money(r['first'])}  pays {r['paid']:,}  (last used {r.get('saved_at') or '?'})")
            if not rows:
                log("no saved contest: start a draft with a contest typed by hand (new --entries N --fee F --payouts ...) and it is kept")
        elif a.cmd == "adp":
            if a.clear:
                log("list cleared" if B.set_list(dg, "")["cleared"] else "no list was on file")
            else:
                if not a.file:
                    raise ValueError("give the file holding the list (or - for stdin), or --clear")
                import sys
                text = sys.stdin.read() if a.file == "-" else open(a.file).read()
                out = B.set_list(dg, text, source=("stdin" if a.file == "-" else a.file))
                from ivan.sports.nba.draft.pool import load_pool, pool_info
                lst = pool_info(dg, load_pool(session, dg))["list"]
                if out.get("columns"):
                    log(f"csv columns read: player = {out['columns']['names']}, ADP = {out['columns']['adp_name'] or 'none found: the order of the rows'}")
                log(f"list: {out['n']} players read, {lst['matched']} in the pool" + (f"; on the list but not in the pool: {', '.join(lst['missing'])}" if lst["missing"] else "")
                    + (f"; in the pool but not on the list: {', '.join(lst['unlisted'])}" if lst["unlisted"] else ""))
        elif a.cmd == "games":
            if not a.show:
                B.set_games(session, dg, a.draft, a.keys or None)
            rec = R.load(dg, a.draft)
            if rec is None:
                raise ValueError(f"no draft {a.draft} on slate {dg}")
            on = set(rec.get("games") or [])
            for g in B.night_games(session, dg):
                log(f"  {'x' if (not on or g['key'] in on) else ' '} {g['key']:<9} {g['tip'] or ''}  {g['players']} players")
        elif a.cmd == "news":
            moves = {}
            for m in a.move:
                if "=" not in m:
                    raise ValueError(f"--move '{m}': write PLAYER=POSITION (a number, out, or nothing to drop the move)")
                name, to = m.split("=", 1)
                moves[name.strip()] = to.strip() or None
            rec = B.set_news(session, dg, a.draft, before=a.before, moves=moves or None)
            log(f"draft {rec['id']}: {float(rec.get('before') or 0):.0%} of the pods drafted before the news; moves: {rec.get('moves') or 'none'}")
        elif a.cmd == "fit":
            from ivan.sports.nba.draft import fit as F
            F.fit(write=not a.dry, log=log)
        elif a.cmd == "sim":
            out = B.mock(session, dg, a.seat, contest_of(session, a), seed=a.seed, log=log)
            m = out["my"]; secs = out["seconds"]
            log(f"my team: expected {money(m['ev'])} · cash {m['cash']:.0%} · top 1% {m['top']:.1%} · mean {m['mean']:.1f}")
            log(f"board time per pick: mean {sum(secs) / len(secs):.2f}s, max {max(secs):.2f}s")
    except ValueError as e:
        log(f"error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
