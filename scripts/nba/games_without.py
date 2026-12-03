#!/usr/bin/env python3
"""
scripts/nba/games_without.py

A team's games that none of the players named played (ivan.sports.nba.projection.rotation.games_without / find_without):
what the team page's "without" picker reads. With the picker set, every hover's history on the page is these games and
the played-game panel opens on the most recent of them; this prints the same list. When no game matches every man, it
says so and prints the nearest smaller sets (one man left out of the condition at a time).

    scripts/nba/games_without.py --team DAL --out "Anthony Davis"
    scripts/nba/games_without.py --team DAL --out "Anthony Davis" --out "Kyrie Irving" --player "Klay Thompson"

--player adds what that man did in each of the games (minutes, fantasy points).
"""
import argparse

from ivan.sports.nba import slates as S
from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.projection import rotation as ROT
from ivan.sports.nba.projection.live import LiveSlate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S.add_arg(ap)
    ap.add_argument("--team", required=True, help="DK abbreviation")
    ap.add_argument("--out", action="append", required=True, help="a player who did not play (repeatable)")
    ap.add_argument("--player", default=None, help="print this man's line in each game")
    ap.add_argument("--last", type=int, default=20, help="how many games to list (default 20)")
    a = ap.parse_args()
    dg, session = S.open(a.slate)
    box = LiveSlate(session).box
    team = a.team.upper()
    names = [normalize_name(n) for n in a.out]
    known = set(box[box.team == team].player_name)
    for n in names:
        if n not in known:
            print(f"note: {n} is in no box score of {team}: every game counts as without him")
    found = ROT.find_without(box, team, names)
    if not found["found"]:
        print(f"{team}: no game without {' and '.join(found['names'])}")
        for x in found["relax"]:
            print(f"  nearest: {x['date']} ({x['game_id']}) without {', '.join(x['names'])}; {x['drop']} played ({x['n']} such games)")
        if not found["relax"]:
            print("  leaving any one of them out matches no game either" if len(names) > 1 else "  he has played every game on file")
        return 1
    games = ROT.games_without(box, team, names)
    print(f"{team}: {len(games)} games without {', '.join(found['names'])}; the most recent {found['date']} ({found['game_id']})")
    who = normalize_name(a.player) if a.player else None
    mine = box[(box.team == team) & (box.player_name == who)] if who else None
    line = {} if mine is None else {str(g): (float(m), float(f)) for g, m, f in zip(mine.game_id, mine.minutes, mine.dk_fpts)}
    for g in games[: a.last]:
        extra = ""
        if who:
            m, f = line.get(g["game_id"], (0.0, 0.0))
            extra = f"  {who}: {m:.0f} min, {f:.1f} fpts" if m > 0 else f"  {who}: did not play"
        print(f"  {g['date']}  {g['game_id']}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
