# The props as what the game must produce (2026-11-24)

Why the draw runs short on stars and long on the bench, and the change that removes it (`gamesim.prop_targets`, built
and gated here, **off** in the config). Follows [minutes_states_2026-11-24.md](minutes_states_2026-11-24.md). All
numbers: 34 slates with a tip record, 2026-10-23 to 11-23, each drawn from its first tip record at 300 worlds, 3,508
player-games with a pin.

## 1. The market mean is not the mean of what he does

`scripts/nba/prop_targets.py`, 10,641 priced player-stats. Players who played:

| Stat | Main line | De-vigged P(over) | Went over | Market mean | Real mean |
|---|---|---|---|---|---|
| points | 13.0 | 0.50 | 46.4% | 14.2 | 13.1 |
| rebounds | 4.92 | 0.49 | 45.7% | 5.26 | 4.92 |
| assists | 3.36 | 0.49 | 47.4% | 3.70 | 3.46 |
| threes | 1.64 | 0.48 | 47.3% | 1.89 | 1.77 |
| steals | 1.08 | 0.49 | 45.6% | 1.30 | 1.14 |
| blocks | 0.92 | 0.48 | 45.4% | 1.20 | 1.05 |

The line is close to the real mean; the mean `market.market_means` solves from it is 7% to 14% over. The solve assumes
a full night. Points by the minutes really played against the pin: within 3, the line goes over 50.0% and the market
mean is 4% high; 3 to 8 under, 30.5%; 8+ under, 11.0%. Short nights (233 of 2,590 at 8+ under, against 157 at 8+ over)
pull the real mean down to the line.

By role, a man who did not play counted as 0: bench points market mean 10.35, line 9.03, real 8.65 (the mean 20% over
what he scored); starters 16.42, 15.37, 15.44 (6%). The draw then scales every scorer by one team factor to the line
(mean 0.94), which leaves the bench high and takes the stars under: priced starters pinned 30+ were drawn at 17.0
points against 17.9 scored, priced bench at 9.2 against 8.6.

The correction, `market.target_mean`: real = a + b x market mean, a line per stat and role (one line per stat still
left the bench +0.41 points and the starters -0.25). On slates the fit did not see the bias is 0.00 for both roles in
every stat (points: bench +1.71 to +0.01, starters +0.97 to 0.00) and the MAE falls (points 5.10 to 4.91).

## 2. Who is priced, and what the unpriced do

A points prop: 98% of lineup-eligible starters, 84% of the bench; 85.5% of a team's pinned minutes. The raw market means
add up to 94.6% of the team's line; the pool's players really scored 95% of it (107.9 against 113.5: the rest went to
men outside the pool).

A man without a points prop (pin 8+, n 797): did not play 19.1% of nights, played 12.6 minutes against a pin of 15.7,
and produced 0.76 of what his own rates drew in points, 0.83 rebounds, 0.78 assists, 0.81 threes, 0.86 steals, 0.91
blocks. Today's draw has the unpriced lineup-eligible players at 19.5 fantasy points against 14.6 scored.

## 3. The solve

`gamesim.world.solve_targets` ([../field-and-simulation.md](../field-and-simulation.md#the-draw-is-the-game-simulation)):
priced players solved to their targets on pilot games, the unpriced held at the levels above (in full from 80% of the
team's minutes priced, none under 50%), each team total the sum of the two, points never over the line. Two decisions
by the user: the target holds whatever the minutes pin; a prop moves with the minutes only when a priced teammate was
ruled out after the props were fetched.

A first version pushed the team's points up to the line. Corrected targets add up to less than the line, so that
handed the difference to the unpriced bench (on the 11-23 slate Joan Beringer 12.6 to 15.2); the line is a ceiling.

## 4. The gate

Fantasy points, the World's own mean, lineup-eligible players (drawn 15+ either way):

| Group | n | Now | New | Public | Real | Bias now / new | MAE now / new / public | 10+ too high now / new |
|---|---|---|---|---|---|---|---|---|
| all | 2,700 | 26.7 | 25.8 | 27.2 | 26.0 | +0.76 / -0.14 | 8.37 / 8.19 / 8.49 | 19% / 16% |
| starters pinned 33+ | 539 | 37.3 | 37.5 | 38.5 | 38.5 | -1.15 / -1.03 | 9.16 / 9.16 / 9.11 | 15% / 16% |
| starters pinned 27-33 | 814 | 29.3 | 29.3 | 30.9 | 29.2 | +0.06 / +0.11 | 8.22 / 8.16 / 8.51 | 17% / 17% |
| starters under 27 | 292 | 23.2 | 23.0 | 23.9 | 22.6 | +0.58 / +0.36 | 8.04 / 7.92 / 8.25 | 18% / 17% |
| bench, priced | 883 | 20.7 | 18.5 | 20.4 | 18.9 | +1.80 / -0.36 | 7.84 / 7.63 / 8.05 | 20% / 13% |
| bench, unpriced | 172 | 18.7 | 15.5 | 15.9 | 13.7 | +5.00 / +1.73 | 9.90 / 8.59 / 9.32 | 38% / 24% |
| the 5 largest gaps over the public a slate (today's draw's own) | 145 | 21.5 | 19.2 | 14.2 | 18.3 | +3.26 / +0.87 | 8.91 / 8.31 / 9.02 | 27% / 21% |
| the 5 largest gaps a slate (the new draw's own) | 145 | 23.4 | 22.6 | 16.9 | 20.1 | +3.38 / +2.58 | 9.09 / 8.83 / 9.37 | 27% / 28% |

Priced players per stat, target | now | new | real: points 12.81 | 12.62 | 12.71 | 12.81 (starters 30+: 17.86 | 17.00 |
17.65 | 17.87; bench 8.56 | 9.19 | 8.53 | 8.56); rebounds 4.80 | 4.95 | 4.76 | 4.80; assists 3.30 | 3.41 | 3.31 | 3.30;
steals 0.97 | 1.11 | 0.97 | 0.97; blocks 0.87 | 0.91 | 0.86 | 0.87. The solve lands within 0.5 of a points target on
average. Unpriced players (pin 8+), now | new | real: points 5.93 | 4.65 | 4.71, rebounds 2.60 | 2.21 | 2.15, assists
1.47 | 1.19 | 1.05.

The correction and the unpriced levels were fitted on these same 34 slates (12 and 6 numbers; the correction's
held-out check is in section 1). The solve itself has no fitted number.

## What is left

1. The stars pinned 33+ are still 1.0 fantasy point short with their points on target: not located (bonuses and the
   stats without a prop are the candidates).
2. Unpriced bench players are still +1.7: the level is one number per stat for all of them, and their trouble is the
   night they do not play, which belongs to the minutes model (a short-night state).
3. With the solve on, the 0.6 public blend no longer buys accuracy (MAE 8.19 with it and without it; bias +0.37 with,
   -0.14 without): `projection.public_weight` can be revisited.
4. Whatever we rate over the public is still high after selection (+2.6 on the new draw's own five largest gaps a
   slate, +3.4 before).
5. The split among the five on the floor keeps the minute's volume fixed, so a unit of starters cannot outscore a unit
   of the bench per minute. The solve reaches the targets on real rotations by weighting the mixed lineups; a volume
   that depends on who is on the floor would be the direct way.
6. The opponent's defence moves a team's totals a little (rebounds 2.9 a team-game between a tough and an easy one,
   assists 2.4; 1% in MAE). Priced players have it in their props; not used for the unpriced.
7. The draw costs about 2.5 times as long with the solve on.
