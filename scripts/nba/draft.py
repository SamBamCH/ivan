#!/usr/bin/env python3
"""
scripts/nba/draft.py

The Battle Royale draft board from a terminal: everything the desk's Draft view does (docs/nba/battle-royale.md,
docs/web/nba-desk.md). Both call ivan.sports.nba.draft.board.

    scripts/nba/draft.py contests [--fetch]                       # the Battle Royale contests on file for the slate (--fetch: read the lobby first)
    scripts/nba/draft.py new --seat 3 --contest 187654321         # start a draft from seat 3 in that DraftKings contest
    scripts/nba/draft.py new --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300, 6-20:60"   # the contest typed by hand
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
    """--contest ID (DraftKings), else --entries / --fee / --payouts typed by hand."""
    if a.contest:
        return C.contest(session, a.contest, log=log)
    if a.entries and a.payouts:
        return C.by_hand(a.entries, a.fee or 0.0, a.payouts, name=a.name or "by hand")
    raise SystemExit("give the contest: --contest ID, or --entries N --fee F --payouts '1:2500, 2:1000, 3-5:300'")


def add_contest_args(p) -> None:
    p.add_argument("--seat", type=int, required=True, help="my seat in the lobby, 1-6 (seat 1 picks first)")
    p.add_argument("--contest", type=int, default=None, help="the DraftKings contest id the draft is in")
    p.add_argument("--entries", type=int, default=None, help="by hand: the contest's size")
    p.add_argument("--fee", type=float, default=None, help="by hand: the entry fee")
    p.add_argument("--payouts", default=None, help="by hand: '1:2500, 2:1000, 3-5:300'")
    p.add_argument("--name", default=None, help="by hand: a name for the contest")


def money(v) -> str:
    return "" if v is None else f"${v:,.2f}"


def print_board(st: dict, rows: int) -> None:
    c = st["contest"]
    log(f"draft {st['draft']} · {c['name']} · {c['entries']:,} entries · ${c['fee']:g} · seat {st['seat']} · pick {min(st['k'] + 1, st['n_picks'])} of {st['n_picks']}"
        + (" · over" if st["over"] else f" · on the clock: seat {st['on_clock']}{' (me)' if st['mine'] else ''}"))
    info = st["info"]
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
    log(f"{'':>3} {'player':<26} {'pos':<6} {'team':<4} {'ours':>5} {'pub':>5} {'adp':>5} {'ev':>8} {'gap':>7} {'±':>5} {'cash':>5} {'gone@next':>9} {'gone after':>10}")
    for i, r in enumerate(st["rows"][:rows], 1):
        ev = money(r["ev"]); gap = "" if r["gap"] is None else f"{r['gap']:+.2f}"; se = "" if r["gap_se"] is None else f"{2 * r['gap_se']:.2f}"
        cash = "" if r["cash"] is None else f"{r['cash']:.0%}"
        flag = ("" if r["legal"] else " (no seat)") + (" stack" if r["stack"] else "") + (f" {r['status']}" if r["status"] and r["status"] != "None" else "")
        log(f"{i:>3} {r['name']:<26} {r['pos']:<6} {r['team']:<4} {r['ours']:>5.1f} {r['pub']:>5.1f} {r['adp']:>5.1f} {ev:>8} {gap:>7} {se:>5} {cash:>5} {r['gone_next']:>9.0%} {r['gone_after']:>10.0%}{flag}")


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
            log(f"draft {rec['id']} started on slate {dg}: seat {rec['seat']}, {rec['contest']['name']} ({rec['contest']['entries']:,} entries, ${rec['contest']['fee']:g})")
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
