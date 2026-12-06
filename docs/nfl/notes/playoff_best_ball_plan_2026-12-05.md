# Playoff Best Ball: the concept and the build order (2026-12-05)

A plan, written before the build. The contest is DraftKings' NFL Best Ball $5M Playoff Millionaire; the same
frame is meant to carry the season-long best ball next year (the schedule fixed instead of a bracket).

## The contest (from DraftKings' rules, last updated 08/13/2026)

- A snake draft, 6 teams a draft, 12 picks a team: QB, RB, 2 WR, TE, FLEX (RB/WR/TE) and 6 bench (any of the
  four). At most 3 QB and 3 TE. No kickers, no defenses. Scoring is DraftKings' usual offense scoring.
- Four rounds, one per playoff round: Wild Card, Divisional, Conference Championship, Super Bowl. Each round the
  team's best scorers that fit the six starting seats count.
- **Each round is its own contest, scored on that round alone.** Rounds 1 to 3 are 6-team pods and one team
  advances from each. Round 1's pod is the draft itself; rounds 2 and 3 are drawn at random from the teams still
  in. Round 4 is one contest of 1,089 teams, won on Super Bowl points alone. So 1,089 x 6 x 6 x 6 = 235,224
  entries.
- Unfilled pods are topped up with wild cards (the best scores among the teams that did not win their pod).

Not known yet: the entry fee, the last round's prize table, and whether reaching rounds 2 to 4 pays anything.

## What the rules mean for a team

- A team must **win a 6-team pod three times on three different weekends, then place in a final on the Super
  Bowl alone**. Points do not carry over.
- Round 1 needs six starters who play on Wild Card weekend. The two 1 seeds have a bye and score nothing then.
- The final needs players in the Super Bowl: a team with none scores zero there. The players that carry a team
  through round 1 and the players that win the final can be different players, which is what the 6 bench seats
  are for.
- The opponents get harder: round 2's pod is five teams that each won a pod, and they hold the players of the
  teams that won on the field.

## The worlds

One world is one run of the playoffs: the bracket played out, and every player's points in each round, zero when
his team is out or on a bye. Three layers:

1. **The bracket.** Entered once a slate: the seeds and the Wild Card games. Later rounds follow from who won in
   that world (the NFL's reseeding is a rule). For the season-long game this layer is the schedule as given.
2. **The games.** Wild Card games have a spread and a total. Later games need team ratings: fit to the Wild Card
   lines and the conference and Super Bowl futures, so the chances of advancing match the prices. The game
   environment model (`refactor/environment.py`) draws the score, plays and pass rate from a line; the winner is
   read from the same draw, so advancing and scoring move together.
3. **The players.** Wild Card weekend keeps the props. Later rounds have none: each player's share of his team is
   read from his Wild Card props and carried forward, scaled to the team's drawn game; history gives the spread
   and the teammates' covariance. An error in a player's role and an injury carry over the rounds of a world.

Layer 3 is the weak one and can be tested before the playoffs: project weeks N+1 to N+3 from week N's props and
lines over past regular seasons, against what happened. Past playoffs test the chances of advancing.

## The engine (`ivan.core.bestball`, built with this note)

Beside `ivan.core.draft`, which drafts the teams:

- `round_scores`: teams' best-ball score per round from points [worlds, game weeks, players]; several weeks can
  make one round (the season-long game).
- `survive`: for a field of drafted pods, the chance each team is still in at each round. Round 1 in its own
  pod, later rounds against five draws from the teams still in.
- `value`: a team's chance to reach each round, to win, and its expected prize.

Limits measured on synthetic draws: 12,000 field teams over 1,000 worlds and 4 rounds score in 17 s and leave
about 55 finalists a world, so the best team of a world is read as a top-1% finalist, not as the winner. Valuing
1,152 teams (24 candidates x 48 rollouts) takes 4 s: too slow for a pick clock of 30 seconds with nothing done
to it.

## Build order

1. The engine (done, on synthetic draws).
2. The bracket and the team ratings; check the advance chances against the futures.
3. Later-round player points, with the regular-season test above.
4. The room: the pool as [worlds, rounds, players], the draft board on `bestball.value`, the QB and TE limits,
   12 picks.
5. The board: per player, the chance he plays each round and his points in it.
