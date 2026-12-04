#!/usr/bin/env python3
"""
scripts/nba/slate.py

Which slate is a script working? Every script in scripts/nba/ takes its slate in this order (ivan.sports.nba.slates.resolved):

    1. --slate DG on the command
    2. the slate this terminal is pinned to:   export IVAN_SLATE=157741     (unset IVAN_SLATE drops the pin)
    3. today's main held slate (open, the most games)

The pin is an environment variable of one terminal, so the desk and the timers never see it. Do not put IVAN_SLATE in .env:
everything loads that file, and a pin left there has the autopilot and the archive at tip work an old slate.

    scripts/nba/slate.py                # the slate a script run here would work and why, then the held slates (the newest 15)
    scripts/nba/slate.py --lobby        # first the classic slates DraftKings lists now (one request, free): which are held here,
                                        # and the command that loads one that is not
    scripts/nba/slate.py --all          # every held slate
    scripts/nba/slate.py --days 3       # the slates of the last 3 days and later

A script that was not given --slate says which slate it took and why on its first line (on stderr).
"""
import argparse
from datetime import datetime, timedelta

from ivan.sports.nba import slates as S


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lobby", action="store_true", help="also list the classic slates DraftKings has up now and whether each is held here")
    ap.add_argument("--all", action="store_true", help="every held slate, not the newest 15")
    ap.add_argument("--days", type=int, default=None, help="only slates that lock within this many days back, and later")
    a = ap.parse_args()
    now = datetime.now()
    try:
        dg, how = S.resolved(None)
        print(f"a script run here works slate {S.describe(dg, now=now)}  [{how}]")
    except S.NoSlate as e:
        dg = None
        print(f"a script run here has no slate: {e}")
    if a.lobby:
        from ivan.sports.nba.data_fetch.slate import classic_slates
        try:
            lobby = sorted(classic_slates(), key=lambda s: (s.get("lock") or datetime.max, -(s.get("games") or 0)))
        except Exception as e:   # noqa: BLE001 - DraftKings did not answer: the held slates are still listed
            lobby = None
            print(f"\nthe DraftKings lobby did not answer: {type(e).__name__}: {e}")
        if lobby is not None:
            print(f"\nDraftKings lobby, classic slates ({len(lobby)}):")
            print(f"   {'slate':>7}  {'lock':<16} {'games':>5}  {'contests':>8}  {'':<8} {'title'}")
            for s in lobby:
                lock = s.get("lock")
                when = f"{lock:%a %m-%d %H:%M}" if lock else str(s.get("start") or "")
                have = S.holds(int(s["id"]))
                print(f"   {int(s['id']):>7}  {when:<16} {str(s.get('games') or ''):>5}  {str(s.get('contests') or ''):>8}  {'held' if have else 'not held':<8} {s.get('title') or ''}")
            miss = [int(s["id"]) for s in lobby if not S.holds(int(s["id"]))]
            if miss:
                print(f"load one (free: the pool, starters, projection; add --update-odds for the props):  python scripts/nba/ingest.py --draft-group {miss[0]} --no-odds")
                print("load every one not held, with their contests and payouts (free):                    python scripts/nba/fetch_upcoming.py")
    main_today = S.main_slate_today(now)
    try:
        pin = S.pinned()
    except S.NoSlate:
        pin = None
    rows = []
    for d, m in S.held_meta().items():
        lock = S.meta_time(m, "lock")
        if a.days is not None and lock is not None and lock < now - timedelta(days=a.days):
            continue
        rows.append((lock or datetime.max, d, m))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    shown = rows if (a.all or a.days is not None) else rows[:15]
    print(f"\nheld on this machine:\n{'':2} {'slate':>7}  {'lock':<16} {'games':>5}  {'':<6} {'title'}")
    for lock, d, m in shown:
        mark = "*" if d == dg else ""
        state = "open" if (lock is datetime.max or lock > now) else "locked"
        notes = ", ".join(n for n in ("pinned" if d == pin else "", "today's main" if d == main_today else "") if n)
        when = "no lock known" if lock is datetime.max else f"{lock:%a %m-%d %H:%M}"
        print(f"{mark:2} {d:>7}  {when:<16} {str(m.get('games') or ''):>5}  {state:<6} {str(m.get('title') or '')}{'   (' + notes + ')' if notes else ''}")
    if len(shown) < len(rows):
        print(f"   ... {len(rows) - len(shown)} older (--all)")
    if pin is not None and not S.holds(pin):
        print(f"\nthe pin {pin} is not a slate held here: scripts will refuse it (unset {S.PIN_ENV}, or scripts/nba/ingest.py --draft-group {pin})")
    print(f"\npin one for this terminal:  export {S.PIN_ENV}=DG      back to today's main:  unset {S.PIN_ENV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
