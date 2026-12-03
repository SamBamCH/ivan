# NBA: how a projection is built

Code: `src/ivan/sports/nba/projection/`. The projection has **two layers**. Layer 1 is the **mapping**: each
player's minutes (a team hands out 241, so an absence moves minutes around the roster instead of being guessed
per player: the solve, then the rotation grid, whose row is his minutes) and his per-minute rates (the books'
means over his minutes where he is priced, box-score history elsewhere), his scratch probability. Layer 2 is the
**World**: the game simulation ([field-and-simulation.md](field-and-simulation.md#the-draw-is-the-game-simulation))
drawn on that mapping, both teams of a game at once, `n_worlds` times; every player's fantasy points, minutes and
stats on the pool are the means over those worlds, his sd and 101 quantiles their spread. The grid and the stat
cells on the desk are layer 1, what you tell the simulation; the fpts, sd, drawn stats and the optimal share are
layer 2, what came out. One projection: the number the desk shows is the number the field, the sim and the
lineups are built on. Every switch below is in `config/nba.json → projection` with a `_note` beside it.

## One edit, traced through the code

A minutes pin from the box on the team page to the drawn fantasy points: every function that touches the number,
in the order it runs, one lane per part of the system. The amber boxes are things the code computes or keeps
that today's settings (`alloc = solve`, `gamesim.rotation = stints`) do not use; why each is amber, and what was
checked, is in [notes/process_map_2026-11-20.md](notes/process_map_2026-11-20.md). The plain-words version is on
the desk's page ([../web/nba-desk.md](../web/nba-desk.md)).

![A minutes pin, from the box to the drawn fantasy points](figures/minutes_pin_trace.drawio.svg)

## The steps

```
props (odds)            ──► market means per stat (market.py) ──► book-implied minutes (book_minutes.py) ─┐
box scores (nba_stats)  ──► trailing minutes, rates, starter share, play rate (history.py) ───────────────┤
DK statuses, Rotowire   ──► availability, named starters                                                 ├─► anchors
desk pins               ──► held exactly                                                                 ┘
                                                                                                          ▼
                              per-team minutes solve within position groups (solve.py, groups.py)
                                                                                                          ▼
                              the rotation skeleton: a 48-minute grid, five on the floor (skeleton.py, rotation.py, team_profile.py)
                                                                                                          ▼
          LAYER 1 written     minutes_proj, rates (rates.py: the books' or history's, the pins), rotation_cells, boundary_sd, p_out on nba_player
                                                                                                          ▼
          LAYER 2             the World drawn on the mapping, one game at a time, n_worlds worlds (worlds.py -> gamesim.world: the script's
                              possessions, the rotation under fouls and scratches, the pie shared by the five on the floor, the makes)
                                                                                                          ▼
                              fpts_mean, fpts_std, 101 quantiles, minutes_p10/p90 on nba_player; per team the store record's sim frame
                              (drawn minutes, each stat's mean) and samples (the per-world draws the optimal share is solved on)
```

`engine.project_team()` is the one call from roster + availability + history to the mapping; `live.py`
(`LiveSlate`) feeds it the live pool, the starters, the market rates, the override files and the grids, and
writes layer 1 back (`write_plan`); `worlds.simulate_game` draws the game on what was written and `write_sim`
lays the World's numbers over it. `ingest.project_team` runs the two in order for one team (the desk's edits:
the team's mapping, then its game, so the opponent's rebounds, steals and blocks move too) and `project_slate`
for the whole slate (every team mapped, then every game drawn once). The draw is seeded by the pair of teams,
so a game's numbers depend only on the two mappings: an edit on the desk and a publish agree. The backtest of
a past slate re-runs the same code from the slate's tip record
([validation-and-backtests.md](validation-and-backtests.md#the-as-of-rerun-of-a-past-slate-ivansportsnbagamesimrerun-scriptsnbarerun_slatepy-the-backtest-view)).

### 1. Props to market means (`market.py`)

For each (book, line) pair of points, rebounds, assists, threes, steals, blocks (and alternates): the
over/under prices are de-vigged into P(stat > line) (a one-sided quote gets a 0.955 haircut), and a
negative binomial with the stat's calibrated dispersion is solved for the mean that reproduces it.
The player's market mean is the median over pairs once at least two exist. Turnovers are never
priced and stay on history. The solve is one vectorised bisection over every pair's distinct
(line, probability, dispersion) triple (`market.means_from_tails`), a slate's props in well under a
second.

**The market mean is not the mean of what he does.** The solve assumes a full night; real nights include
short ones (with the minutes within 3 of the pin a points line goes over 50% of the time, over every night
46%). On 34 slates a points line averaged 13.0, the players 13.1 and the market mean 14.2; the mean runs 6%
over a starter's points and 20% over a bench player's, and so in every stat. `market.target_mean(stat, mean,
starter)` is the line that corrects it, per stat and role (`scripts/nba/prop_targets.py`). The rates of step
2 are still built on the market mean; the target is what the game simulation solves a priced player to when
`gamesim.prop_targets` is on ([field-and-simulation.md](field-and-simulation.md#the-draw-is-the-game-simulation)); with
`gamesim.level_basis` = `played` the line is the one fitted on the nights he played (`target_mean(..., basis="played")`).

### 2. Market means to per-minute rates (`market.py`, `live.py`)

A market mean is divided by the player's *basis minutes*, the minutes the model projected for him
with that day's availability and history-only rates at the moment the props were fetched
(`live.basis_minutes_for_market`). Stored in `nba_market_rate` (rate, basis minutes, books, line).
When his minutes move later (news, a pin), the rate rides along and the points move linearly.

### 3. Book-implied minutes (`book_minutes.py`)

A minutes market is used as is when a book offers one. Otherwise each priced counting stat's market
mean divided by the player's history rate gives an implied minutes figure; they are averaged with the
rates as weights and scaled by 0.924 (market means over history rates land about two minutes high).
Needs two of points, rebounds, assists. Measured 2026-10-23: mean miss 4.06 minutes against 4.92 for
the minutes model and 5.42 for history alone.

### 4. History (`history.py`)

Everything is "as of" a date, from `nba_stats`: exponentially weighted minutes (half-life 3 games),
minute-weighted per-minute rates (half-life 10), starter share (half-life 3), how often he plays
when dressed (half-life 5). A break discounts what came before it: at a player's first game for a
different team his minutes history keeps 10% of its weight and his rate history 25%; at his first
game of a new season on the same team his minutes history keeps 25% (the rates carry over). So a
30-minute starter who moved into a 10-minute bench role reads as the bench player within a few
games (`MIN_TEAM_KEEP`, `MIN_SEASON_KEEP`, `RATE_TEAM_KEEP`; measured by
`scripts/nba/history_weights.py`, see validation-and-backtests.md). Per team, trailing fantasy production. Players with no history get a
salary prior (`minutes.SALARY_CURVE`; `projection.salary_blend`).

### 5. The minutes solve (`solve.py`, `groups.py`; config `alloc = solve`)

Per team, a small convex quadratic program: every available player brings an anchor (mean, sd):
the books' implied minutes for priced players (sd 4), history for the rest (sd 5, deep bench 6, no
history 8), a desk edit (sd 0.05, held almost exactly). Each position group (big / guard / wing from DK
eligibility) brings a soft target: the team's trailing minutes in that group (half-life 10 games,
spread floor 8, active after 8 games). Minimise the squared standardised misses subject to the sum
being 241 and 0 ≤ x ≤ 42. An absent player has no row, so his minutes flow to his group first (bigs'
minutes go to bigs; measured 2026-10-23) and then to everyone. Deep-bench players enter with their
expected minutes and a wide sd and are never removed by the solve.

The older allocator (`minutes.py`, config `alloc = headroom`) is kept: baseline = play rate × trailing
minutes ± 6 for a starter change, shortfall handed out with weight μ(38 − μ), surplus cut from the
bottom with weight μ·exp(−μ/8). The baseline and `START_SHIFT`/`STARTER_PRIOR_W` (a named starter who
rarely started is pulled 0.6 of the way toward the team's starter minutes) still feed the solve's
history anchors.

### 6. The pool: who is in tonight's rotation (config `depth_cut`, `depth_extra`, `pool`)

`depth_cut = true`: the grid plays the team's measured rotation depth (players with 5+ minutes over
the last 10 games, recency weighted, 8 to 12) plus `depth_extra`; the rest get no minutes and leave the
pool. `pool = last_game` instead takes the rotation of the last ordinary game this group played
together, minus tonight's outs, plus the returners; the depth cut stands when there is no such game.
A player the cut dropped can be
added back on the desk (Map), starting at his history or 6 minutes.

**The pool is soft** (`cuts.py`, `data/nba/models/cuts.json`, `scripts/nba/gamesim.py fit-cuts`; config `gamesim.cuts`).
The depth cut and your drops name the rotation; the World does not take it as certain. Every row but a named starter's carries `p_cut`, his own chance that the rotation does not hold for him tonight (under 8 minutes), read
off his role and how often he was cut in his last 10 roster games (bench players cut 0 of 10 are cut again 10% of the
time, 1-2 → 19%, 3-4 → 39%, 5+ → 53%; starters 4%); every available player the plan left at zero or you dropped carries `fringe_p`
and `fringe_minutes`, the chance he plays anyway and the minutes he takes when he does (39% and 8.4 on the zero-minute
players of every tip record). A named starter is certain; a typed minutes pin (Map pins every row) says how long he plays when he plays, not whether the coach uses him (config `gamesim.cuts`: `unpinned` makes a typed pin certain too, `off` restores the hard pool). The card's min
hover and the play% box say how often he sits, the blank rows under the grid say `plays 39% · 8 min`
([notes/minutes_distribution_2026-11-10.md](notes/minutes_distribution_2026-11-10.md)).

**A man's own rate of sitting the whole night** (`cuts.sit_state`; shown on the team page, and the draw's chance under config `gamesim.sit = own`, which is **off**: the config has `table`). Of the
games he was available for with his present team, the share he played no minutes in: a night the league's feed lists him
out (`nba_sat`: inactive, hurt, resting, not with the team, suspended) is not a night the coach sat him and is left out
of the count, and a night it lists him available and unused counts even when the box score has no row for him
(`cuts.available_games`). The recent games count most (the weight halves every 5 of his available games) and the rate is
held to his role's by two games of it (the table's `p_cut` x the DNP share for his minutes), so a man who has never sat
is not certain to play and a man with one game on file is not judged by it; a man with none gets his role's. A named
starter's is 0 (`cuts.sit_probability`). The history state carries `sit_ewm`, `sit_w`, `sit_games` (`cuts.join_sit`) and the team
page's minutes hover and play% box show them. Under `gamesim.sit = own` the mapping writes the chance to `nba_player.p_sit`, the
tip record keeps it and the draw uses it; under `table` none is written and the draw uses `rotation_pool_scale` x `p_cut` x the
DNP share. It is on `table` because the rerun gate did not favour it: the rate calls the next game better over every bench
player-game, but drawn on the mapped pools of 33 slates the bench's minutes were no closer
([notes/sit_rate_2026-11-27.md](notes/sit_rate_2026-11-27.md)).

**The books and the injury report override the table** (`gamesim.world.priced_play`, `status_scratch`; config
`gamesim.priced_play`, `gamesim.status_scratch`). A man off the bench with a points prop and no status plays in 98.7%
of the worlds whatever his cut history and his salary say (the 35% bench scratch chance for $3,500 or less is right for
the unpriced, 25% of whom sat, and wrong for the priced, 1.3%). A man carrying Q or GTD is scratched 45% of the worlds
off the bench and 15% in the five, pinned or not. Both are applied where the World reads the pool, so `p_out` on the
row is still the mapping's; the page's play% (grey) and the fpts cell show what the draw did
([notes/played_levels_2026-12-03.md](notes/played_levels_2026-12-03.md)).

**A hand ceiling of minutes** (the team page's **max** box; `cap` in `minutes_overrides.csv`, minutes; `RosterPlayer.cap_override` →
the frame's `min_cap` → `nba_player.min_cap`, the hand value only) is the most regulation minutes the stint draw lets him play: for a
man on a restriction. The mapping does not read it (his min is still the middle of his night; lower it with the max), the World does:
[field-and-simulation.md](field-and-simulation.md).

**A hand play chance overrides all of it for one man** (the team page's **play%** box; `play` in `minutes_overrides.csv`, in percent;
`RosterPlayer.play_override` → the frame's `p_play` → `nba_player.p_play`, the hand value only). It is the share of the worlds
he gets on the floor, whatever his cut history and his status say: 100 for a man who has been cut lately and plays tonight,
40 for a toss-up. On a zero-minute man it is the chance he gets his few minutes (it also becomes his `fringe_p`; 0 takes
him out of the draw). How the World honours it is in
[field-and-simulation.md](field-and-simulation.md#the-draw-is-the-game-simulation); why, and what the minutes total now
shows, in [notes/play_chance_2026-11-23.md](notes/play_chance_2026-11-23.md).

### 7. The rotation skeleton (`skeleton.py`, `rotation.py`, `team_profile.py`; config `minutes_model = rotation`)

`rotation.curves` gives, per player, the recency-weighted share of recent games he was on the floor
in each of the 48 minutes (from the stint table, `data_clean/pbp.py`). Each regular's curve is a slot.
Tonight the slots are filled from the solve and the injury report: an available player keeps his own
slot; an absent owner's slot is inherited by the players the solve says are owed minutes beyond their
own, same position group first; a player with no history takes what he inherits or a flat prior.
`build_grid()` then schedules the game minute by minute, five on the floor, stints kept whole by
hysteresis, the named starters at the tip, breathers after long stretches, and a
balance pass moves boundary minutes until each row is within tolerance of the solve's target. **The
grid's minutes are the solve's minutes**; what the desk shows is what the pipeline uses.

`team_profile = true` gives the scheduler the coach's own pattern from his ordinary games this season
(final margin under 15, five named starters), shrunk toward the league by n/(n+6): how long the
starters hold the tip and the Q3 tip before the first sub, how many starters close the half, starter
and bench minutes. Measured 2026-10-26 on 898 team-games: a team's opening span and starter minutes
repeat across its games (r 0.72 and 0.68); who closes does not (r −0.03), so the closers stay a league
rule (the most-played five).

### 8. The minutes band (`worlds.py`: the World's drawn minutes)

`minutes_proj` is the plan: the grid row's minutes. The band around it (`minutes_p10` / `minutes_p90`, the drawn
mean in the card's hover) is the World's: the grid drawn under each player's scratch probability, his cut chance (a cut
night hands his row to his heirs, or keeps a token first stint of about four minutes), the fringe's play-nights (their
minutes come off the five on the floor at the end of a half, the bench first), his foul rate and the coach's measured
reaction to fouls, the substitution times jittered by **his own** spread (scaled so his drawn sd matches the sd of his
last 20 games played, `history.min_sd20`: Pritchard 7.4, a metronome starter 4), overtime for the five at the buzzer.
The pool's drawn minutes then sum to what real pools play, about 223 of 240, not 240. Garbage time is **off** (`config/nba.json → gamesim.garbage`): the grid's minutes are the books' implied
minutes, which already discount the nights a favourite's starters sit the fourth quarter, so a pull on top of them
would count those nights twice ([notes/garbage_time_2026-11-09.md](notes/garbage_time_2026-11-09.md): 57% of worlds
on a slate of big spreads, every star four minutes short). `team_minutes.py` keeps the scratch probabilities by DK
status and salary and the roles; `rotation.sample_worlds`, the old minutes sampler, stays for the game simulation's
own check (`gamesim.py check-rotation`) and is not on the live path.

### 9. Rates and the usage bump (`rates.py`)

History rate per stat = minute-weighted trailing rate shrunk to the league with 60 pseudo-minutes
(600 trailing minutes is 91% himself). Where the player is priced, the market rate replaces it
(`market_weight`, default 1.0). Then one factor per team scales the **unpriced** players' rates so
that half the gap between the team's trailing fantasy production and the present roster's projection
closes (clipped 0.7 to 1.4). Priced players are never scaled: the books already priced their role, so
with nothing changed since the fetch a priced player projects to exactly the market mean.

### 10. Fantasy points (`worlds.py`: the World)

Each game is drawn `n_worlds` times (config `projection.n_worlds`, 1000: about 0.7 s a game) on the mapping as
written to the pool: the script's possessions around the two teams' paces and the books' total and spread, the five
on the floor from the grid, each minute's possessions ending as attempts, trips and turnovers at the roster's pie and
split among the five by their per-minute rates, the makes by each player's shooting profile with the attempts scaled
by **one team factor** so the expected points are what the line says (the card's World line shows it: `attempts ×
0.95` means the plan's rates added up to more points than the books allow and every scorer came down), the misses
rebounded (the offence's share first; of the rest a defender is credited with the defence's share, `p_dreb`: the five
defenders' own rebound rates over the misses the opponent is expected to leave, held between 0.6 and 0.97, league 0.84;
the remainder are team and dead-ball rebounds nobody is credited with), the turnovers the other side's steals, the
makes carrying assists. DraftKings' weights and bonuses are
scored on the joint draw (`scoring.py`, the one copy the live feed and the box scores use too). `fpts_mean` is the
mean over the worlds, `fpts_std` the sd, the 101 quantiles the marginal (`nba_player.fpts_quantiles`); the store
record keeps each stat's drawn mean (`sim_<stat>`: the **drawn** column of the stat cell's hover against the **plan**)
and the per-world samples (`field/optimal.py` solves the optimal lineup in each). A hand **fpts** pin moves the mean
to the pin and scales the sd, the quantiles and the samples with it (`worlds.apply_fpts_pin`); the World's own number
stays beside it (`fpts_model`). A player without a pin is not left at the World's mean either: he is drawn at
`pub + public_weight x (World - pub)` (`worlds.blended`, config `projection.public_weight` 0.6; 1.0 = the World's number
alone), scaled the same way; an unpriced starter, whose public number is our own (`pub_source` `starter`, below), has
nothing to be pulled toward and stays at the World's mean. **The level is what he scores when he plays** (config
`gamesim.level_basis` = `played`, `worlds.level_ratio`): the pin and the blend are set against his mean over the worlds
he gets on the floor and every sample of his is scaled by the one factor, so the worlds he sits stay 0 and take their
share off his mean (a man at 20 who sits 40% of the worlds averages 12; under `all` his mean was held at 20 and he
scored 33 in the worlds he played). One exception: a public number built from his history (`pub_source` `history`) is
itself a mean over every night, the ones he sat included, and is pulled on the every-world mean (`worlds.all_nights_pubs`).
The record keeps `fpts_played` and `p_zero` beside the mean and the team page shows both.
`worlds.level_of` is the one rule (a pin as typed, else the blend) and both readers apply
it through `level_ratio`: the desk's draw (`ingest._draw_games`) and the draw the generator, the contest sim and the late swap read
(`gamesim.draw.generate_player_samples`). Why 0.6: over 20 slates what was scored sat 0.56 of the way from the public
number to ours, and where ours was 3+ above the public we ran 3.1 high
([notes/public_blend_2026-11-23.md](notes/public_blend_2026-11-23.md); the gate is `scripts/nba/public_blend.py`). The mechanism and its calibration are in
[field-and-simulation.md](field-and-simulation.md#the-draw-is-the-game-simulation).

### 11. Same-game correlation (the measurement; the sampler is the game simulation)

Measured 2026-10 on 2025-26 walk-forward residuals (`data/nba/models/correlation.json`) the structure is small: two starters 0.00, starter with
bench −0.05, bench with bench −0.03, opponents 0.00, and a pair's own history predicts its future at
r 0.08. The sampler no longer imposes these: the game simulation
([field-and-simulation.md](field-and-simulation.md#simulate-contestsimulatepy)) produces them from the mechanism
(the same possessions, the same five, the same misses on both sides) and the table is what it is checked against
(2026-11-07 on a four-game slate: starters +0.02, starter with bench −0.10, bench with bench −0.03, opponents +0.01).
The correlation that matters (a star out raises teammates' minutes) is in the means via the allocation and, inside a
world, in the pie the five on the floor share.

## The public side (`field/public_projection.py`, `field/public_field.py`)

Kept apart from ours, with one exception below (the other way round it does reach ours: every player's fantasy
level is pulled toward it by `projection.public_weight`, step 10). `pub_fpts` on `nba_player` is a replica of the
projection the field plays to (Stokastic, the provider the field model was fitted on), and `pub_source` says where
each number came from:

| `pub_source` | Who | The number |
|---|---|---|
| `props` | points, rebounds and assists all priced | a fitted scale and shift on the DK points implied by the consensus prop means (within 1.13 points of Stokastic held out) |
| `partial` | points priced, rebounds or assists not (a fill-in starter an hour before lock: the books post a big's points and rebounds and no assists) | the missing one is his history's rate of it per point × the prop points (`fill_core`), then the same scale and shift |
| `starter` | no points prop, in Rotowire's five tonight (expected or confirmed) | **our own projection of him**: the World's mean × 0.9 (`worlds.OURS_AS_PUBLIC_SCALE`: at 1.0 the field over-owned these starters), written by the projection (`worlds.write_ours_as_public` in `ingest._draw_games`), carried across a pool refresh (`ingest.ours_as_public_by_id`); the ridge until the first projection. He is not pulled toward it (`worlds.fpts_levels` leaves him out), so his level is the World's own |
| `history` | everyone else unpriced | a ridge on history fantasy points, salary, starts and recent minutes (within 3.05) |
| `hand` | a number typed in the desk's pub column | as typed |

The `starter` row is the one place our numbers move the public side, and so the field: the ridge knows a man's past
role alone, and a bench player starting for a man ruled out an hour before lock stayed at his bench number, out of the
field's lineups, and dragged our own projection of him down with it. A change to his minutes on the desk therefore
changes his public number at the next projection and the field at the next build
([notes/public_starters_2026-12-01.md](notes/public_starters_2026-12-01.md)). The two-group field and the ownership
column are built on `pub_fpts` (`refresh_public`, called by the pool refresh, not by Publish). The desk shows **proj**
(ours) next to **pub**.

## Late news and overrides (`live.py`, `scenarios.py`)

Under the day's directory (`data/nba/days/<day>/`, reached through the slate's `day` in `slate.json`,
`ivan.sports.nba.slates`): `edits/minutes_overrides.csv` holds the pins (minutes, fppm, band, fpts, pub, starter calls, and a
total per stat: points, rebounds, assists, fg3m, steals, blocks, turnovers, each making that stat's rate total / minutes;
0 minutes is a scratch); `edits/rotations/<TEAM>.json` the team's mapping record (Map: who was held and the pool it was
mapped against; the projection reads the pins, not this file). A game is mapped once:
the slates of one evening share these files and the next day starts clean. Both are read by every projection of a
slate of that day, by any entry point (the slate is the current one in context: a script's `--slate`, the web's
address). On a consumer the laptop's copies sit under the day's `published/` as the base layer and the consumer's own
files on top (`override_layers`). Scenarios (`edits/scenarios/<TEAM>/`) are named copies of a team's two files plus
the assumptions read off them; a scenario belongs to the day it was saved on and picks itself for that day's slates only
(2026-11-04: scenarios were a global per-team library and a Nov 2 scenario re-applied its grid to Nov 4's game).

Every projection runs through `ingest.project_team`: one team's mapping (the frame), the history-only comparison
frame (no market) and the rotation grid behind it, written to the team's `nba_player` rows and to the slate's
projection store (`data/nba/slates/<dg>/projection/<TEAM>.pkl`, `projection.store`), then its game drawn again on
the pool and the World's columns (the `sim` frame, the samples) written for both teams. The draw is seeded by the
pair of teams, so a game's numbers depend only on the two mappings: an edit on the desk and a full `project_slate`
give the same projection. The worlds count is one number, `config/nba.json → projection.n_worlds` (1000, about
0.7 s a game; the mapping itself is 0.15 s a team).

## The optimal share (`field/optimal.py`, `scripts/nba/optimal.py`)

The store's samples are every player's fantasy points in every world; world *i* of every game together is one
night. `scripts/nba/optimal.py` (run from a terminal; the desk has no button for it) solves the salary-capped optimal lineup in each of 100 of them (the generator's solver, four worker
processes, about a second) and writes each player's share of those optimals to `slates/<dg>/projection/optimal.json`:
the **opt** column on the card and the players table, read beside the field's ownership and the exposure. It is what the
generator's exposures tend to before a generate runs, so the loop is map, look at opt against own, tweak the map. A
team projected after the solve marks it stale (grey) until the next solve.

## Where to look first when a projection is off

1. `scripts/nba/validate.py review --team XXX`: every player's minutes with where they came from
   (history team and games, trailing minutes, last five games, play rate, market-implied minutes) and
   the flags (new team, no history, DNP-prone, above recent maximum, deep bench projected like a
   rotation player, market minutes far from ours). The desk shows the same flags on the card.
2. The minutes: a pin from a previous slate that was not filed away, or a row the depth cut dropped.
3. The props: a stale fetch (the market rate is forward-looking only from its basis minutes) or a
   player the books have not priced yet (he is on history plus the usage bump).
4. The card's World line: the factor on the team's attempts says how far the plan's rates added up from the
   points the line allows (0.95 = every scorer came down 5%); a drawn total far from the line means the
   pace or the lines on file are off. The stat hover's **drawn** column against **plan** says which stat
   the simulation moved; the rerun's makes-and-outcomes layer is where that is measured (rebounds ran 0.43 a
   player high until the defence's share went in on 2026-11-13: [notes/rebounds_2026-11-13.md](notes/rebounds_2026-11-13.md); the same check on the stint rotation: [notes/rebounds_gate_2026-11-20.md](notes/rebounds_gate_2026-11-20.md)).
5. Known gaps, in the order they matter: a priced bench player promoted to 34 minutes keeps the per-minute
   rate the books priced at 18 (the usage bump touches unpriced players only); trailing production lags
   trades early in the season. The 2026-10-22 explainer with the older allocator is in
   [notes/projection_explainer_2026-10-22.md](notes/projection_explainer_2026-10-22.md); the
   measurements behind the solve, the skeleton and the depth cut in
   [notes/minutes_model_plan.md](notes/minutes_model_plan.md).

## Market rates

**Only this slate's games' props count.** Every prop row carries the game it prices (the odds API event: `game_id`,
`commence_time`, the two teams; `parse_odds(games=True)` at the fetch), and the odds table holds other games and other
days beside it (a back-to-back's two games, a player the books did not price tonight). So every reader of the table (the
market rates at refresh, the public projection, the desk's consensus prices, the archive at tip, the restore) goes through
`projection.market.fresh_odds` / `fresh_rows`: a row counts when its game tips within 2 hours of the player's own DK tip on
this slate (`GAME_TOLERANCE_HOURS`; a team never plays twice in two hours, so this is the game itself, whenever the line
was posted). A row without a game (stored before 2026-11-07, or in an archive capture from then) counts only when the book
posted it within 12 hours before the tip and not after it (`FALLBACK_HOURS`; the 36-hour window this replaced let the first
game of a back-to-back price the second). A player with no row for his game gets no market rate and projects from his
history alone (2026-11-04: IND's Toppin, Huff and Nance carried Nov 2 and Oct 30 props into Nov 4, 33 projected points each
on prices for another game; 2026-10-28: O'Neale on week-old props). `scripts/nba/odds_games.py` shows a slate's props by
game and, with `--player`, why each of a player's rows is kept or ignored; `--backfill --apply` gives the rows stored
before the game columns their game from the raw payloads.

**The rates follow the odds table.** `nba_market_rate` is built from the table at the slate's refresh, and the table is shared
by the day's slates and moves with every props fetch, so `ingest.ensure_market_rates` rebuilds the rates whenever the table is
not the one they were built from (`market_rates_current`: the rates carry the table's row count and max id at their build,
`odds_rows` / `odds_max_id`; a fetch replaces rows, so the stamp moves; the books' own `last_update` cannot tell, a fetch stores
the books' timestamps, which predate it): the desk checks on each request (`Desk.follow_odds`, every 20 s at most, then
re-projects the teams whose means moved) and `project_slate` checks before a publish. Without it a slate's rates said Traore 12.2 points from an
earlier fetch while the table, replaced by a later one, held his 18.5 lines (2026-11-07).

**A line priced the role the player had when the book posted it.** Once he is downgraded (his DK status goes to an out
status, or he leaves the starting five: Rotowire's at a refresh, or the desk's hand call over it), the lines posted before that
moment are set aside: `ivan.sports.nba.slate.changes` stamps `nba_player.status_changed_at` at the store (`mark_status_changes`: the
state before the pool was replaced against the state after, the earlier stamp carried when nothing moved; `touch_status` for a
hand call that benches him) and `fresh_rows` takes the stamps as `cutoffs` (`status_cutoffs`), dropping a row the book posted
before the player's stamp. An upgrade is never a reason to drop his lines (questionable to active, into the five: the books priced
him playing), and an upgrade back out of a downgrade (ruled in after all, back in the five, a hand call cleared) lifts the stamp. The market rates are rebuilt past
the cutoffs at every refresh and after every hand starter call (`ingest.refresh_market_rates`), so a player demoted at 17:30
projects from his history over the solve's minutes until the books post him again, when the next props fetch replaces his
game's rows (`store_props` replaces every row of the games a fetch priced, so a market the books withdrew is gone at that
fetch too). The desk's hover keeps the set-aside lines in sight, struck through, with when his status moved. The minutes
side needs no rule: a priced player's rate is the books' mean over the minutes he was priced at, so a smaller role lowers
his total through the grid at once; the rule is for the rate itself. A lineup that flips a player out and back in before
confirmation sets his early lines aside and then counts them again.
