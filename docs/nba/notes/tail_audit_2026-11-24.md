# Tail audit: is the draw paying for nights that cannot happen (2026-11-24)

The suspicion going in: a few bench players get runaway scores in a small share of worlds, the sim pays for them at
almost no ownership, and the chooser loads up on them. Measured with `scripts/nba/tail_audit.py`
(`ivan.sports.nba.backtest.tails`, described in [../validation-and-backtests.md](../validation-and-backtests.md)):
34 slates with a tip record, 2026-10-23 to 2026-11-23, each drawn again at 1,000 worlds from its first tip, 4,563
player-games with a box score; our picks and exposure on the 17 to 18 of them with a pool and picks. Companion to
[chooser_replay_2026-11-24.md](chooser_replay_2026-11-24.md). Nothing was changed in the live path.

## The answer

The suspicion is mostly not what the numbers show. A player's drawn top is close to what players in his role do. What
is wrong is the level of the players we pick, and how the simulated ROI is earned.

## 1. Per-player tails: close, a little high for the bench

Fantasy points, drawn | real, pooled over the band. "Real over p90" is 10% and "over p99" 1% when the draw is right.

| Band | Role | n | Mean | p90 | p99 | Real over p90 | Real over p99 |
|---|---|---|---|---|---|---|---|
| deep (up to 12 min) | bench | 299 | 7.4 \| 7.7 | 19.0 \| 18.8 | 32.0 \| 31.9 | 11.7% | 3.0% |
| bench (12-22) | bench | 1,065 | 15.6 \| 14.0 | 28.8 \| 26.7 | 42.4 \| 38.5 | 6.9% | 1.1% |
| bench (12-22) | starter | 71 | 19.3 \| 18.8 | 31.9 \| 33.8 | 45.2 \| 47.1 | 12.7% | 1.4% |
| mid (22-30) | bench | 374 | 22.3 \| 20.5 | 35.8 \| 34.6 | 48.9 \| 46.1 | 6.4% | 1.6% |
| mid (22-30) | starter | 728 | 26.9 \| 26.4 | 41.5 \| 41.0 | 57.1 \| 55.6 | 10.6% | 1.2% |
| star (30+) | starter | 857 | 35.8 \| 35.9 | 52.8 \| 53.8 | 70.9 \| 71.4 | 9.9% | 1.3% |

- Starters are calibrated at the mean, the p90 and the p99.
- Players coming off the bench are drawn 1.6 to 1.8 points high at the mean (about 10%), and their p90 is too high
  (the real number beats it 6.4% to 6.9% of the time, not 10%). Their p99 is beaten about as often as it should be.
- A player's own record: the 12-22 bench beats his best game on file in 2.1% of worlds; a record should fall 2.4% of
  nights and fell 1.0%. Stars beat theirs in 4.4% of worlds against 4.3% real.
- Minutes: the star's top is too long, as already noted on 2026-11-23 (he beats his own minutes record in 8.5% of
  worlds against 3.5% real; drawn p99 45.7 against 42.1). Bench minutes are close at every quantile; long nights (8+
  over the plan) come as often as they really do (9.9% against 10.0%) at 0.94 fantasy points a minute against 0.90.

## 2. The level scaling does make impossible numbers, for players who are never in a lineup

`gamesim.draw` multiplies every sample of a player by level / the World's mean. Where the ratio is over 1.6 (81
player-games, 1.8%: planned 0.2 minutes, off the floor in 73% of worlds, level 4.6) the drawn p99 goes from 18.0 to
46.9, and one fringe player reached 160 fantasy points in a world. These players project under the generator's 15-point
floor (`generate.player_min_fpts`), so they are not in the pool's lineups. It is a real defect and worth fixing; it is
not what the chooser bought. For 60% of player-games the ratio is within 5% of 1.

## 3. What the chooser bought: players our projection has above the public's

Per slate, each player's share of the chooser's picks against the largest contest's real `%Drafted`.

| Group | n | Ours | Field | Our projection | Public | Scored |
|---|---|---|---|---|---|---|
| overweight (ours 15+ over the field) | 131 | 56.8% | 21.3% | 35.6 | 31.2 | 30.3 |
| near the field | 732 | 8.5% | 9.4% | 30.5 | 29.6 | 28.9 |
| underweight (15+ under) | 89 | 8.6% | 31.2% | 33.5 | 33.9 | 32.8 |

- The players we were overweight on were projected 4.4 above the public number and scored 0.9 under the public number.
  Only 21% of them come off the bench, their level ratio is 0.99, and their drawn p99 (57.0) is next to their own
  record (53.1). They are not tail plays; they are players we rated higher than everyone else and were wrong about.
- Every rostered player by our projection against the public's: where ours was 3+ over (145, held in 28.9% of our picks
  against 12.3% of the field) we said 28.3, the public 21.8, he scored 23.9. About a third of our gap was real.
- Across all 2,831 player-games with both numbers at the tip the two projections are equally good: MAE 7.90 ours, 7.91
  public; bias +1.0 and +0.9. Ours is not worse. But a lineup optimiser takes the players where ours is highest
  against price, which are the ones where ours is most above the public, and there it is mostly error.
- The largest overweights are the pattern: Tre Jones 11-11 (ours 29.3, public 19.6, scored 18.2, in 99% of our picks,
  3.9% of the field), Isaiah Stewart 11-14 (30.1, 15.2, 18.2), Ousmane Dieng 11-13 (27.6, 8.1, 0), Mo Bamba 11-06
  (21.4, 10.4, 0), Trayce Jackson-Davis 11-09 (22.3, 5.5, 18.5), Alijah Martin 11-09 (25.5, 11.0, 11.8).

## 4. Lineups: 25 points short of their own simulation

2,967 picked lineup-contests on 17 slates: simulated mean 278.3, scored 253.2. The real score was under the lineup's
simulated median 80% of the time, under its p10 28% of the time, and over its p90 1% of the time.

Each book of the chooser comparison against the sum of its players' projections:

| Book | Our projection | Public | Scored | Against ours | Against public |
|---|---|---|---|---|---|
| chosen | 277.8 | 255.0 | 249.8 | -27.9 | -5.2 |
| pool_random | 273.9 | 261.3 | 253.4 | -20.5 | -7.9 |
| top_proj | 289.4 | 270.5 | 260.7 | -28.7 | -9.8 |
| top_proj_tip | 288.2 | 273.2 | 265.5 | -22.7 | -7.7 |
| top_pub | 282.3 | 280.7 | 267.2 | -15.1 | -13.4 |

- Every lineup that comes out of an optimiser scores under the projection it was built on (the public's own top lineups
  land 13.4 under the public number). The sim scores our lineups as if their projection were unbiased, and it is 20 to
  28 points high for anything built on it.
- The chooser's picks sat 22.8 points over the public projection, the largest disagreement of any book, and landed 5.2
  under the public number.

## 5. The simulated ROI is ten worlds

Of a picked lineup's simulated payout, 70% (median) came from its best 1% of worlds: 10 worlds of 1,000. The lineup
cashed in 43% of worlds, so the ROI the chooser ranks on is set by a handful of first-place worlds. With lineup means
25 points too high, those worlds are common in the sim and did not happen (0.0% of real scores were over the
simulated p99).

## What follows

1. The contrarian feel is real and its cause is the level, not the ceiling: the pool and the chooser concentrate on
   players where our projection is above the public's, the field does not own them, and the sim reads the disagreement
   as an edge at low ownership.
2. `projection.public_weight` (0.6 since 2026-11-23) keeps 60% of our gap to the public number. On the players a
   lineup actually holds, about a third of the gap was real, and on the players we were overweight on, none of it.
   The weight was fitted over all players; the chooser lives on the selected ones.
3. Clipping the per-player distributions would change little: the tails are near the real ones. The level scaling for
   part-time players (section 2) and the star's minutes ceiling are worth fixing on their own account.
4. A three-state minutes model (starts / bench / does not play) addresses the bench's 10% high mean and the star's
   long minutes. It does not address sections 3 to 5, which are where the money went.
