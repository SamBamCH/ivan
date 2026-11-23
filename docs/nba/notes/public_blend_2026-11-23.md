# Where the "random" players come from, and the pull toward the public number (2026-11-23)

**The question.** The lineups kept carrying players nobody else plays (11-21: Strus 30%, Risacher 23%, Queen 19%,
Stewart 17%, each 2% owned or less in the field). Two theories from the TODO list: the stint draw gives outlandish minutes
ceilings, and the generator plays too close to the projection. A third came up on the day: the minutes are balanced to
240 although a pin is the minutes a man plays *when* he plays.

**The data.** 20 slates with a tip record, 2026-11-04 to 11-21, each drawn 300 worlds from its first tip record by the
as-of rerun (`backtest.rerun`, the code as of this commit, no blend): 2,177 player-games with planned minutes, a box score
and a public projection. Reproduce: `venv/bin/python scripts/nba/public_blend.py`.

## Finding 1: we are too high exactly where we disagree with the public, and the lineups are built from those players

Fantasy points projected minus scored, by how far our mean sat from the public projection (`pub_fpts`):

| ours minus public | players | field owned | ours | the public number | weight 0.6 |
|---|---|---|---|---|---|
| under -3 | 388 | 9.8% | -1.89 | +2.36 | -0.19 |
| -3 to -1 | 641 | 7.3% | +0.05 | +2.00 | +0.83 |
| -1 to 1 | 527 | 6.5% | +1.21 | +1.31 | +1.25 |
| 1 to 3 | 292 | 2.0% | +1.16 | -0.70 | +0.42 |
| over 3 | 329 | 0.8% | **+3.06** | -2.56 | +0.82 |

The players we like 3+ points more than the public are owned 0.8% in the field we simulate against, two thirds of them
are unpriced or priced on one to three stats only, and they score 3.1 fewer than we draw. The public number is as wrong
the other way. Least squares over all 2,177: `scored - pub = 0.56 x (ours - pub) - 0.70`. The slope is under 1.0 on
every one of the 20 slates (median 0.58, lowest -0.02, highest 0.89); 0.48 for priced players, 0.57 for unpriced; 0.75 under
20 planned minutes, 0.52 at 20 to 28, 0.46 at 28+. The 212 partly priced players are the exception: slope 1.00 with a level 2.5 too
high, which a pull toward the public number does not address. Held out by slate (the weight fitted on the other 19): MAE 7.810 against 7.910
ours alone; the public number alone is 7.912. MAE is flat from weight 0.4 to 0.6.

What a lineup builder sees, the 15 best players by projected value on each slate:

| weight on ours | projected | scored | field owned | scored per $1,000 |
|---|---|---|---|---|
| 1.0 (before) | 29.14 | 27.72 | 16.9% | 5.17 |
| 0.75 | 30.17 | 29.94 | 19.2% | 5.39 |
| 0.6 | 30.46 | 29.84 | 20.2% | 5.32 |
| 0.5 | 30.45 | 29.82 | 20.4% | 5.34 |
| 0.0 (the public's) | 31.02 | 29.23 | 21.4% | 5.28 |

The players our own number put on top scored 2.1 fewer points than the ones the blended number puts there.

Where the excess comes from (the same rerun, by whether the books priced the player; fantasy points per minute over the
nights of 8+ minutes): unpriced players are drawn at 0.88 a minute against 0.82 played, partly priced ones 0.94 against
0.88, and their planned minutes run long (partly priced 17.6 drawn against 16.3 played; unpriced at 20 to 28 planned,
21.7 against 18.5). Priced players at 12 to 20 planned minutes: 1.06 against 0.87. The history rates are shrunk toward the
league rate (`rates.shrunk_rates`, 60 minutes of prior), which is a starter's rate. None of these is fixed here: the
blend treats the symptom on every player at once, the rates and the bench minutes are the causes to gate next.

**What changed.** `projection.public_weight` 0.6 (config/nba.json; 1.0 = off). A player without a hand fpts pin is drawn
at `pub + 0.6 x (World - pub)`, his samples scaled by the same ratio (`projection.worlds.blended`, `level_of`): on the
desk (`ingest._draw_games`) and in the one draw the generator, the contest sim and the late swap read
(`gamesim.draw.generate_player_samples`). 0.6 and not the fitted 0.56 or 0.5: the error is flat there and the larger
weight keeps more of ours.

**Fixed with it.** A hand fpts pin (the team page's sim box) moved the number on the desk and the stored samples the
optimal share is solved on, and nothing else: `generate_player_samples` drew its own World from the pool's rates and never
read the pin, so the generator, the contest sim and the late swap played the unpinned number. They now read the same
levels as the desk. A hand pin is used as typed, never blended.

**What it costs.** A cheap player who starts tonight on news the public replica has not seen is pulled down with the
rest (11-21: Mashack, $3,000, 19.3 to 13.6 against a public 5.0). On the 147 unpriced players 3+ above the public the
slope was 0.44, so on average that is right, but for a man you know something about, type the number: an fpts pin is
used as is, a pub pin moves the field with it.

**Not shown.** This is a projection gate (points, per player). No contest-level backtest of the lineups chosen under the
blend has been run.

## Finding 2: the minutes ceiling is too high for the 34+ minute players only

| planned minutes | players | drawn / played | 40+ minutes, drawn / real | 42+, drawn / real | 6+ over the plan, drawn / real | played over his drawn p90 |
|---|---|---|---|---|---|---|
| up to 12 | 182 | 8.3 / 9.6 | 0% / 0% | 0% / 0% | 18% / 26% | 13% |
| 12-20 | 589 | 15.7 / 15.7 | 0% / 0% | 0% / 0% | 17% / 17% | 11% |
| 20-28 | 670 | 23.6 / 23.6 | 0.3% / 0.4% | 0.1% / 0.3% | 11% / 12% | 12% |
| 28-34 | 581 | 30.5 / 30.9 | 4.7% / 2.9% | 2.1% / 1.0% | 9% / 9% | 10% |
| 34+ | 155 | 34.9 / 33.2 | **19% / 3%** | **11% / 2%** | **8% / 0.6%** | 2% |

The bench's ceiling is right (if anything short). The stars' is not: a man planned at 34+ is drawn past 40 minutes in a
fifth of the worlds and played that in 3% of his games, and he is drawn 1.7 minutes above what he plays (planned 36.2,
drawn 34.9, played 33.2). The steer puts
his median on the plan and the stint tables' spread is symmetric around it; a coach is not. This favours the stars in
the sim, it is not where the random players come from, and it is not changed here: it needs a ceiling inside
`stints.Stepper` (a man over his limit comes out and stays out) and its own gate.

## Finding 3: the 240

The pins are rescaled, on every team, and by more than it looks. Each team's planned minutes added to 240.0 on 11-21, but
`stints.calibrate` scales the targets of everyone it draws to 240, and that includes the zero-minute men the plan left
off (the fringe: each at his play chance x his few minutes). One team taken apart (BKN, slate 156723, 11-14): the rows
added to 240, six fringe men added 22 expected minutes, the targets summed to 262 and every pin was scaled by 0.914
before the draw: a 37 became 33.8 and was drawn at 34.8. (An earlier version of this note said the scale was 1.0; it had
summed the planned rows only.)

Across the 20 slates:

| planned minutes | planned | drawn | played |
|---|---|---|---|
| 12-20 (priced) | 18.0 | 17.2 | 18.8 |
| 20-28 (priced) | 24.9 | 23.9 | 24.5 |
| 28-34 (priced) | 31.6 | 30.5 | 30.9 |
| 34+ | 36.2 | 34.9 | 33.2 |

So the draw sits about a minute under the plan at every level, which is the fringe's share coming out of everyone in
proportion; the planned men's drawn minutes added to 227 to 237 a team on 11-21. For the 34+ men the scale-down moves
the draw toward what they play (planned 36.2, played 33.2), so the rescale is doing useful work by accident. What is
wrong is that the page shows 240 and calls it balanced while the World works from 262. Shown and made editable on the
branch `nba-play-chance` (the minutes total includes the fringe's expected minutes, and a play% box sets any man's
chance): [play_chance_2026-11-23.md](play_chance_2026-11-23.md).

## The generator's width

Not tested. The pool is drawn at randomness 0.25 around our means, so a mean that is 3 points high is in most of the
candidates; with the level corrected the same generator builds from different players. A sweep of randomness widens what
the chooser can select from, and the chooser's selection on simulation noise grows with the pool, so it wants a
contest-level backtest before it goes live.
