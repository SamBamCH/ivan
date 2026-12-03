# NBA: the field, the simulation and the chooser

Three stage modules with the same shapes as the NFL ones, each wrapped by one script:

| Stage | Module | Script |
|---|---|---|
| Generate the candidate pool | `ivan.sports.nba.field.generate.generate_field` | `scripts/nba/generate_lineups.py N JOBS` |
| The field (who else is in the contest) | `ivan.sports.nba.field.model`, `public_field` | (inside the sim) |
| Simulate each contest | `ivan.sports.nba.contest.simulate.simulate_entries` | `scripts/nba/sim.py` |
| Choose | `ivan.sports.nba.contest.choose` + `contest.export.run_choose` (numerics in `ivan.core.chooser`, `ivan.core.portfolio`, `ivan.core.slate_book`) | `scripts/nba/choose.py` |

## Generate (`field/generate.py`, `field/solver.py`)

```bash
venv/bin/python scripts/nba/generate_lineups.py 10000 8 [--fresh] [--randomness 0.25] [--min-fpts 260] [--sweep | --no-sweep] [--no-progress]
```

The count is split over worker processes. Each worker opens its own session, draws the slate's games
(`gamesim.draw.generate_player_samples`: the game simulation, `ivan.sports.nba.gamesim.world.World`, up to 2,000
worlds per call and resampled beyond that, every player's points in a world coming from the same simulated game; each
player's samples are then scaled to his level, `projection.worlds.level_of`: a hand fpts pin as typed, else the World's mean
pulled toward the public projection by `projection.public_weight`, the level read over the worlds he plays
(`gamesim.level_basis`), the same numbers the desk shows) and
solves one classic lineup per jittered sample
(`field.solver.generate_single_classic_lineup`, an ILP under DK's roster PG/SG/SF/PF/C/G/F/UTIL,
salary cap, min salary, max salary per team). Duplicate compositions are removed at the end. Draws are
seeded from `IVAN_SEED` when set.

**Worlds drawn.** A worker draws no more worlds than the lineups it is asked for (`generate.worker_samples`: at least
20, at most `generate.n_samples`; the draw itself simulates 2,000 at most), since each solve reads one world: 500
lineups over 8 workers is 63 worlds a worker, 25,000 over 8 is 3,125 (2,000 simulated, resampled). A worker that runs
past its worlds (duplicates cost solves) starts over on them, every solve jittered. Drawing the slate costs about the
same whatever the count (the prop targets are solved and the rotations calibrated either way: 36 s for 63 worlds against
45 s for 2,000 on a nine-game slate, measured 2026-12-03), so when the whole request needs no more worlds than one draw
simulates (2,000 or fewer lineups) **the slate is drawn once** in the parent and every worker reads its own stretch of
those worlds (`generate.shared_draw`); a larger request keeps one draw per worker.

**The sweep** (off unless asked for: `--sweep`, the desk's **sweep** box in Generate's knobs, or `generate.sweep` true;
unbacktested, see below). One randomness puts the whole pool the same distance from the projection (at 0.25 the median
lineup sits about 20 points under the mean-optimal). With the sweep the request is spread over several levels, each with
its own floor (`generate.SWEEP_STEPS`: 40% of the lineups at randomness 0.25 with a floor of 90% of the optimal, 30% at
0.5 / 87%, 20% at 0.75 / 84%, 10% at 1.0 / 80%; a list of `[randomness, min_fpts_frac, share]` in `generate.sweep`
replaces them), so the pool reaches from the projection's optimal out to lineups that are optimal in the game as drawn.
Every worker works through every step: its worlds are drawn once at the game's own spread and narrowed for each step
(`mean + randomness x (world - mean)`), a step that stalls (the slate has no more new lineups there) hands over to the
next, and an absolute `--min-fpts` floors every step. The `randomness` and `min_fpts_frac` settings are not read while it
is on. The pool report after the build says where the pool sits: the median, the best tenth and the lowest tenth against
the mean-optimal. It is a wider candidate set for the sim and the chooser to pick from, not a tested improvement: no
replay of the chooser has been run on a swept pool.

Config (`config/nba.json → generate`): `n_samples` 5000 (the most worlds a worker draws), `randomness` 0.25 (spread of
the worlds around the mean), `jitter` 0.05, `min_fpts` or `min_fpts_frac` 0.9 of the optimal,
`player_min_fpts` 15, `sweep` (absent = off). The solver reads `max_salary` 50000, `min_salary` 49000, `max_salary_per_team` 30000.

`--fresh` (the desk's "fresh pool" box, on by default) empties the slate's lineups and their sims first
(each slate's live in its own database, `data/nba/slates/<dg>/slate.sqlite`, so no other slate's are touched);
without it a second run adds to the pool, which is how two scenarios' lineups sit side by side
before lock. The generate step writes nothing else (no field, no ownership, since 2026-10-28).

## The field (`field/model.py`, `field/public_field.py`)

The field is **its own lineups** (since 2026-10-23), simulated from the fitted two-group model
(`data/nba/models/field_two_group.json`) on the **public projection** (`pub_fpts`, the Stokastic replica),
cached by a key made from the public projection alone so an edit to our numbers cannot move it, except through an
unpriced starter, whose public number is our projection of him ([projections.md](projections.md#the-public-side-fieldpublic_projectionpy-fieldpublic_fieldpy)). Every
candidate in our pool is scored against it (`contest.simulate.simulate_vs_field`). `field.cap` 10000 is
the largest field size simulated; bigger contests are sampled down and the payout table scaled.

The two-group field is cached on disk by its key (`data/nba/derived/field_cache/<key>.json`) and any
smaller size is served from a bigger cached field. Only two things build it: the sim, once per run at
the largest size any contest needs (`contest.simulate.prebuild_field`, every contest slicing it; the
largest contest's field is written as `nba_player.ownership`), and
`scripts/nba/field_ownership.py` (no button on the desk; `ingest.refresh_field`, `field.ownership_entries` =
3,000 by default), on demand, and every refresh before the slate's lock (`ingest.run_ingest`, the desk's and the autopilot's; a
slate of a day ahead loaded by `fetch_upcoming.py` waits for its day's first refresh), so ownership follows the props as
they arrive: the field is cached by the public numbers, a rebuild (about 45 s) happens only when one moved. A generate
and a pub edit never build it. A
build is an ILP per lineup: about 45 seconds for 3,000 entries, 160 for 10,000, on eight workers.

The Battle Royale draft board does not use this field: its other drafters pick off the draft room's list
([battle-royale.md](battle-royale.md)).

`field/model.py` is the ownership model fitted on real contests only (`scripts/nba/field_model.py
validate | fit | check`): a softmax inside each contest scaled to 800% (eight slots) over public
features (salary, position, DK FPPG, status, Rotowire starters, the props-based public projection,
the game lines, plain box-score history), with a temperature that depends on entries, fee and games.
It sees only what the public saw at lock (the archive capture the contest was matched to), never our
projections. Fitting needs derived contests from the standings scrape ([overnight.md](overnight.md)).
The DK lobby's %Drafted is **not** lineup ownership; the field's shape is per slate
(finding 2026-10-23). How far the field and its ownership are from the real fields of the season, contest by contest,
is `scripts/nba/backtest_field.py` ([validation-and-backtests.md](validation-and-backtests.md#the-field-backtest-ivansportsnbabacktestfield-scriptsnbabacktest_fieldpy)).

## Simulate (`contest/simulate.py`)

```bash
venv/bin/python scripts/nba/sim.py [--entries data/nba/input/entries.csv] [-n 1000] [-c 10000]
```

For every contest in the entries file (fetching contest and payout rows it lacks through
`contests.ensure_contest`): the field is drawn at `field_cap` entries (the two-group field: a slice of the
one field built up front for the run), the payout table scaled to it
(`ivan.sports.common.payouts.scale_payouts_correctly`), then the run's `n_sims` correlated draws score every
player on the field, lineups are ranked, ties share the pooled payout. **Every candidate's results are kept**
(`contest.results`): its points in every world once per run (`output/sim/<stamp>/scores.npz`) and its payout in every
world per contest (`results_<contest id>.npz`), about 110 MB for 23,000 candidates in four contests at 1,000 worlds;
the contest's sim report says where they are, and a new run removes the arrays of the slate's earlier runs. Nothing is
cut before the chooser. (A run from before these arrays kept the best 6,000 candidates by mean ROI as
`lineup_simulation_results` rows; such a run is still read, from the table, by the same call. A call with no artifact
directory, as in a test, still writes those rows.) Each contest also leaves a sim artifact (`data/nba/output/sim/<stamp>/contest_<id>.npz`
+ `.json`: what the field and the players looked like, for validation) and a report (`contest_sim_report`
row + `data/nba/diagnostics/<contest name>_<id>/report.json`) with the field's shape, the payout scaling,
the score distribution and the conservation checks (the field should collect the whole prize pool).

**One draw per run.** The players' points are drawn once per sim run (`contest.simulate.slate_draw`, seed
`sim/slate` under `IVAN_SEED`) and every contest scores its field and candidates in those same worlds, so world
*w* is the same games in every contest and the slate chooser can add the contests' results world by world. The
report records it as `contest.draw = "slate"` (a contest simulated on its own would say `"contest"`, and the slate
chooser refuses it). The draw itself is kept beside the run's contest artifacts as `draw.npz`
(`contest.simulate.save_draw` / `load_draw`: `player_id`, `fpts` worlds × players, `seed`), so a lineup's payout
in world *w* can be traced to the players who scored in it; nothing reads it back into a sim. The simulation is plain Monte Carlo (each candidate scored in each world against a sampled
field); the NFL's conditioned closed-form sim has no NBA counterpart yet.

**Twin contests are simulated once.** Contests of a run with the same entries, entry fee, simulated field size and
payout table (`contest.simulate.sim_key`: the five identical single-entry contests of an evening) are scored against
the same slice of the same field in the same worlds and paid from the same table, so every candidate's results are the
same in each. The first is simulated; each of the others gets its results linked (`contest.simulate.copy_sim`:
`results_<id>.npz` and `contest_<id>.npz` are hard links, the report and the artifact's json carry the twin's own id
and name and `same_as`, the contest whose results they are), which takes under a second. The log says so per contest
and in its last line. Checked on a slate's copy by cloning a contest under a second id: the copied payouts equal the
computed ones in every world for every candidate. The chooser reads a twin like any contest; that the twins then get
different lineups is the chooser's work (the slate book counts every contest's entries), not the sim's.

**The draw is the game simulation** (`ivan.sports.nba.gamesim.world.World`, plan and findings in
[notes/game_sim_plan_2026-11-07.md](notes/game_sim_plan_2026-11-07.md) and [notes/game_sim_fit_2026-11-07.md](notes/game_sim_fit_2026-11-07.md)).
Every game of the slate is simulated minute by minute, n worlds at once: the script (`gamesim.script`) draws the night's
pace and each six-minute segment's possessions around the two teams' trailing paces (`data/nba/models/gamesim/teams.json`)
and the books' total and spread; the rotation (`gamesim.rotation`) turns each team's skeleton grid into every player's
coverage of every minute, with the soft pool (a player's own chance of being cut tonight, a zero-minute player's chance of
playing a few minutes: `projection.cuts`, [projections.md](projections.md#6-the-pool-who-is-in-tonights-rotation-config-depth_cut-depth_extra-pool)),
scratches and foul-outs handed to heirs by the measured flow across position groups,
fouls at each player's own rate and the coach's measured reaction, garbage time off the emergent score (closers out
while the lead holds) and overtime for the five at the buzzer; each minute the team's possessions end once each as
two-point attempts, three-point attempts, free-throw trips and turnovers at the roster's pie, split among the five on
the floor by the pool's per-minute rates times coverage (so a priced player's props drive his share), makes by each
player's trailing shooting percentages (`gamesim.profiles`) with the attempts scaled by one team factor so the expected
points are what the lines say; the misses are rebounded at the team's share and, at the defence's share of the rest (`p_dreb`, about 0.84: the others are team rebounds), by the other five, the turnovers become
the other team's steals, the missed shots its blocks, the makes carry assists. Garbage time (the closers out while the
lead holds) is **off** by default (`config/nba.json → gamesim.garbage`): the grid's minutes already discount the blowout
nights ([notes/garbage_time_2026-11-09.md](notes/garbage_time_2026-11-09.md)). **The props as what the game must
produce** (`config/nba.json → gamesim.prop_targets`, on since 2026-11-24; `gamesim.world.solve_targets`): without it a priced
player's prop sets his per-minute rate and the split, the team factor and the minutes then move him off it (on 34
slates the priced are drawn 1.5 points under their market mean and the unpriced take the difference). With it on, each
priced player has a **target** per priced stat (points, rebounds, assists, threes, steals, blocks): what his prop says
he will do, which is not the market mean but `projection.market.target_mean` of it, a line per stat and role fitted on
what priced players really did (the market mean is solved as if he plays a full night and runs 6% over a starter's
points and 20% over a bench player's; `scripts/nba/prop_targets.py` refits it). Before the draw the game is played five
times on 300 pilot worlds and each priced player's weight in the split of his team's shots, rebounds, assists, steals
and blocks moves until his drawn mean is the target. The players without a prop of a stat are held, as a group, at
what unpriced players really produce against their own rates and minutes (`PROP_REST_LEVEL`: points 0.76, rebounds
0.83, assists 0.78, threes 0.81, steals 0.86, blocks 0.91; a man without a points prop sits out 19% of nights), among
themselves in proportion to their own rates; the discount applies in full once 80% of the team's planned minutes carry
a points prop and fades to nothing at 50% (a team whose props are half posted is not a team of fringe men). The team's
own total of each stat (its attempts for points; its rebound, assist, steal and block shares) moves so it is the sum of
the two. **The line is a ceiling on the team's points, not a target**: the targets are what priced players really do,
short nights included, so with the rest they add up to less than the line (the points a short night loses go to men
outside the pool; real pools score about 5% under the line), and pushing the team up to it would hand those points to
the unpriced. When they add up to more than the line the team is the line, the rest give way down to half their own,
and past that the priced land under their targets in proportion. A team with no priced player is drawn as without the
solve. The target holds whatever the minutes pin: a pin changes when he scores, not how much.
**A target is what he does when he plays** (`config/nba.json → gamesim.level_basis`, `played`): `target_mean` reads the
line fitted on the nights he played, and the solve wants his mean over every world at the target × the share of the
worlds he gets on the floor, so the worlds he sits take their part off his mean and the worlds he plays hold the prop.
Under `all` the target is his mean over every world whatever that share, and a priced man the draw sits often scores
more than his prop in the rest (2026-12-02: a 19-minute bench man out of 41% of the worlds at 31 fantasy points in the
others). **Who sits**: a man off the bench with a points prop and no injury status is on the floor in
`gamesim.priced_play` of the worlds (0.987: 1,245 of 1,261 such players played; it works as a typed play% does and a
typed one wins), and a man carrying Q or GTD at the tip is scratched with `gamesim.status_scratch` (45% off the bench,
15% in the five: what questionable men did; the mapping gives a pinned row no scratch chance, so before this he was
drawn as certain). `gamesim.world.priced_play`, `status_scratch`; the gate and the three measurements are in
[notes/played_levels_2026-12-03.md](notes/played_levels_2026-12-03.md).
The one exception is news (`gamesim.world.live_targets`): when a priced teammate the rates were fetched with at 15+
minutes is now at zero, the team's props are stale until the books repost, and each target moves with the man's
minutes against those at the fetch (held to 0.6 .. 1.6). The solve costs about 1.5 more draws a game.
Gate on 34 slates: lineup-eligible bias +0.76 to -0.14 and MAE 8.37 to 8.19 (the public projection 8.49), priced bench
+1.80 to -0.36, unpriced bench +5.00 to +1.73, stars pinned 33+ still 1.0 short
([notes/prop_targets_2026-11-24.md](notes/prop_targets_2026-11-24.md)). **The rotation draw is a switch**
(`config/nba.json → gamesim.rotation`). `plan` is the mapped grid with its substitution times jittered.
`stints` (the setting since 2026-11-16) draws the rotation stint by stint inside the minute loop (`gamesim.stints`): each team's players are steered
to the pool's minutes (one tilt per player, solved once per team and kept for the process), the mapped grid only names
the starters, and every 20 seconds each man on the floor may come out and is replaced by a draw from the bench that is
in uniform in that world (pair history, position flow, rest). The chances read the World's own score and fouls, so
starters sit a blowout and a man in foul trouble sits; there is no separate garbage-time pull on this path. A scratched
player (`p_out`) is out of uniform in that world and his minutes land on whoever is drawn; a cut night (`p_cut`) would be a
DNP or a night he is barely used, and is off on this path unless the World's parameters set `stint_cuts` (on top of
the stint draw it puts the bench low). **Who the coach uses tonight is drawn per team, per world** when
`gamesim.rotation_pool` is on (`gamesim.stints.sit_draw`; on since 2026-11-19): each man who is not one of the five at the tip sits the whole
night with his own chance (`gamesim.rotation_pool_scale` x `p_cut` x the DNP share of his cut nights; a fringe man `1 -
fringe_p`; a row that carries `p_sit`, which the mapping writes only under `gamesim.sit = own`, off, [projections.md](projections.md), sits with that
instead, the worlds the stint draw leaves him off by itself counting toward it), the number sitting held within one of its expectation so the end of the bench trades places from world to
world; a man who plays is steered to his minutes, which are therefore his minutes when he plays, and a sitter's minutes
go to the others. **The minutes by the state of a man's night** (`config/nba.json → gamesim.minutes_states`, **off**;
`projection/minutes_states.py`, table `data/nba/models/minutes_states.json` from `scripts/nba/fit_minutes_states.py`)
replace the pin as what the draw steers to: a man who starts, a man who comes off the bench and a man who does not play
are three different nights, and one pinned number is wrong in a way that depends on which (off the bench pinned at 25, he
plays 22.6; starting pinned at 27.5, 28.0; starting pinned at 34, 32.2). With it on, each man with a pin is steered to
his **centre**: the pin shrunk toward his own recent minutes in tonight's state (games started, or games off the bench;
the pin alone on a fitted line when he has under three such games), a man off the bench does not get on the floor with a
chance fitted on his pin (in place of `rotation_pool_scale` x `p_cut` x the DNP share, and counting the worlds the stint
draw leaves him off by itself), and a man who takes a scratched starter's place at the tip is steered to his centre as a
starter in that world. Who starts is the mapping's five; the spread around the centre is the stint draw's own. Without the
table on file the draw steers to the pins. The gate and what it showed:
[notes/minutes_states_2026-11-24.md](notes/minutes_states_2026-11-24.md). **A hand play chance** (`nba_player.p_play`, the desk's play% box) replaces that reading for the man, and his
status's scratch chance with it: he gets on the floor in exactly that share of the worlds (`stints.Context.side`). The stint
draw by itself can leave a man off in a share of the worlds even in uniform (`calibrate`'s `zero`: small for a rotation
man); under what the draw gives, he sits the rest of the nights whole, over it he is put on at a
period break in as many worlds as it takes (`Stepper(must=)`: unused at a break, he is one of the five that start the next
period). Every reader of the World gets it, since they all draw from the pool: the desk's projection, the generator, the
contest sim, the late swap. **The minutes are scaled to 240 over everyone drawn**: `calibrate` scales the targets of
the rows *and* of the zero-minute men (each at `fringe_p x fringe_minutes`) to 240, so six fringe men worth 22 expected
minutes turn a 37 into 33.8 before the draw; the team page's minutes total shows the same sum. Gate on 13 slates: the 12-20 minute bench sits out 10% of worlds against 10% of real nights (3% without
it) and scores under its own drawn 10th percentile 11% of the time instead of 19%, minutes MAE 5.46 against 5.49
([notes/rotation_pool_2026-11-19.md](notes/rotation_pool_2026-11-19.md)). Rerun of 25 slates, 2026-11-16: minutes MAE 4.97 against 5.31 published and
fantasy points 7.60 against 7.92 ([notes/stint_model_2026-11-16.md](notes/stint_model_2026-11-16.md)). **A ceiling on a
man's regulation minutes** (`config/nba.json → gamesim.minute_cap`, on; `gamesim.stints.minute_caps`): the minutes he is
steered to plus the headroom of his band (24 / 20 / 15 / 10.5 / 9 minutes for a man steered to under 16 / 16-24 / 24-30 /
30-34 / 34+: how far over his last-ten mean players went at the 99.9th percentile of regulation games), 44 at most and
never less than 3 over his pin. At his ceiling he comes off and stays off, his place drawn from the bench as for a man
fouled out; overtime is played on top. Without it the draw had a 33-minute man at 58.7. **A hand ceiling** (the team page's max box: override `cap` → `RosterPlayer.cap_override` → `nba_player.min_cap` → `PlayerIn.min_cap`) replaces the table's for that man and holds with the config off (`Context.side`); the tip record keeps it and the reruns read it. `scripts/nba/minute_cap.py`
prints the box-score table the headroom is from, and with `--draw --slate DG` the slate's draw without and with the
ceiling; the gate is `scripts/nba/tail_audit.py --minute-cap off | on`. It trims the nights that do not happen and
leaves the rest of the draw where it was: a 30+ starter's drawn 90th percentile of minutes is still 1.7 over the real one
([notes/minute_cap_2026-12-03.md](notes/minute_cap_2026-12-03.md)). The tables are `data/nba/models/gamesim/stints.json` (`gamesim.py fit-stints`).
Four game-level knobs (a team's pull toward
its own expected scoring, the lead's pull-back, the pace-efficiency coupling, the endgame tie bump) are calibrated on the
World against the real spread of totals, margins, team points and the overtime rate (`scripts/nba/gamesim.py
calibrate-world --slate DG`, stored as `world_*` in `data/nba/models/gamesim/script.json`). `scripts/nba/gamesim.py
draw-world --slate DG` draws a slate and prints the moments, the reconciliation factors and every player's line against
the pool. A thousand worlds of a four-game slate take about six seconds.

**The World is also the projection.** The desk projects a team by writing its mapping (minutes, grid row, rates) to the
pool and drawing its game again (`projection.worlds.simulate_game`, 1000 worlds, under a second a game); every player's
`fpts_mean` / `fpts_std` on the pool are those worlds' means and sds, so the number on the card is the number the field,
the sim and the chooser play against ([projections.md](projections.md)). The generator draws its own World on the same
inputs (same distribution, another seed).

## Solve (`field/optimal.py`, `scripts/nba/optimal.py`)

```bash
venv/bin/python scripts/nba/optimal.py --slate DG [-n 100] [-j 4]
```

The optimal lineup in each of the World's worlds: the per-world fantasy points every team's projection store record
holds (written when the team was projected), world *i* of every game taken together as one night, the salary-capped
optimal solved in each with the generator's solver in `-j` worker processes (100 worlds in about a second), written to
`slates/<dg>/projection/optimal.json`: per player his share of the optimals and whether the mean-projection optimal
holds him. It is run from a terminal (the desk has no button for it) and the **opt** column shows it at the next
page load; a team projected since marks it stale. It is the generator's exposure at
randomness 1 and no jitter, read before the generate runs.

## Choose (`contest/choose.py`, `contest/export.py`)

```bash
venv/bin/python scripts/nba/choose.py                                   # prompts for weights per contest
venv/bin/python scripts/nba/choose.py --no-prompt                       # config choose.* for everything: the slate book on the bankroll from our results
venv/bin/python scripts/nba/choose.py --method greedy
venv/bin/python scripts/nba/choose.py --method portfolio --bankroll 3
venv/bin/python scripts/nba/choose.py --method slate --bankroll-dollars 1000    # the slate book on a given bankroll
venv/bin/python scripts/bankroll.py                                     # the bankroll a run would read
venv/bin/python scripts/nba/choose.py --roi-estimate swing --swing 0.25   # rank on each lineup's ROI with a quarter of its own swing believed
venv/bin/python scripts/nba/choose.py --weights-json '{"default": {"cash_pct": 0.3}, "123456": {"method": "portfolio"}}'
```

The candidates are every lineup the sim scored. **The ROI the chooser ranks on** is the run's estimate of each
candidate's per-world ROI row (`ivan.core.chooser.estimate_rows`, config `choose.roi_estimate`, flag `--roi-estimate`):

| `roi_estimate` | The rows |
|---|---|
| `shrunk` (the config's) | each row pulled toward the pool's by its own standard error (`chooser.shrink_rows`, empirical Bayes). When the candidates' mean ROIs are spread less than their noise it makes every lineup the pool's row: that happened in every contest while only the best 6,000 by ROI were kept |
| `scaled` | the same trust in each row's mean, applied to the mean alone (`chooser.scale_rows`): the row's payouts are multiplied by one factor so its mean lands at centre + trust × (its mean − centre), the centre the median candidate's mean ROI. The row keeps its shape: it loses the fee in the worlds it lost, so the book's log utility sees its real swing, where `shrunk` blends every cell with the pool's and a noisy lineup comes out paid a little in every world. Built on the NFL rows of 2026-11-27 ([../nfl/notes/roi_estimate_2026-11-29.md](../nfl/notes/roi_estimate_2026-11-29.md)); not scored on NBA results on a full pool |
| `raw` | the sim's own rows |
| `swing` | only a share `choose.swing` (`--swing`, 0 to 1; 0.25) of each lineup's simulated swing around its median is believed (`chooser.swing_rows`): in each world the lineup is paid as if it had scored median + swing × (its score − median), against the same field, the world's pay for a score read off the candidates themselves. At 1 it is the sim's own row; at 0 a contest is ranked by median score, each lineup still carrying what that median is worth in dollars, world by world, in that contest's field and payouts. In between, a first place counts for less the more it hangs on the lineup's own best night |

Every pick's claim carries both numbers: `avg_roi` (the rows the chooser ranked on) and `avg_roi_raw` (the sim's own),
in the choose json, the lineups file and the choose log; the desk's picks table shows the sim's own in grey beside the
estimate. `scripts/nba/roi_estimates.py` scores these readings on past slates' real results
([validation-and-backtests.md](validation-and-backtests.md#which-roi-estimate-picks-the-lineups-that-really-did-well-ivansportsnbabacktestroi_estimates-scriptsnbaroi_estimatespy));
first read: [notes/roi_estimate_2026-11-28.md](notes/roi_estimate_2026-11-28.md). Then:

- **greedy** (per contest): quality = `cash_pct` × cash rate + `avg_roi_win` × average ROI, minus
  `diversity_lambda` × distance between the lineups' simulated point traces, picked one at a time.
- **portfolio** (per contest): judge the book, not the lineup; each step adds the lineup that most raises the book's
  log utility summed over worlds, with the bankroll as `bankroll` × the entries' fees (default 3).
- **slate** (the default; every contest at once; `choose.choose_slate` on `ivan.core.slate_book`, shared with NFL): the whole slate
  as one book in dollars from one bankroll (`bankroll_dollars`). The candidates are (contest, lineup) pairs carrying
  fee × ROI in every world of the run's shared draw; the greedy adds the pair that most raises the mean over worlds of
  log(1 + book / bankroll), each contest filling the entries file's count, a lineup at most once per contest, then an
  exchange pass swaps picks one for one wherever that raises the utility. A lineup's vector differs per contest (its
  payout table), so a steady casher lands in the flat or single-entry contests and a tail lineup in the top-heavy ones,
  and the log spreads the book across worlds instead of stacking one script. It needs every contest's sim report to
  say `contest.draw = "slate"` (one sim run over the entries file) and refuses otherwise. Its only inputs are the
  entries file and the bankroll. With no `bankroll_dollars` given, the bankroll is read from our results: `config/bankroll.json`'s `start` plus what our entries made (won − fees on the scored contests of every sport's results ledger, on the days from `since` on; `ivan.core.bankroll`, `scripts/bankroll.py` prints it): it
  grows and shrinks with the results of every sport, a contest not yet scored moves nothing, and the choose log says
  what the figure is made of ([../nfl/chooser.md](../nfl/chooser.md#the-bankroll)). A contest's own knobs are ignored
  when the desk's **Slate book** runs it; under plain **Choose** every contest without a method of its own joins the
  book (a `bankroll_dollars` given on any of them is used, the largest when they differ). Unbacktested: see
  [../nfl/notes/slate_book_2026-11-05.md](../nfl/notes/slate_book_2026-11-05.md).

Config `choose`: `cash_pct` 0.5, `avg_roi_win` 0.5, `diversity_lambda` 0.1, `method` slate, `bankroll` 3,
`bankroll_dollars` null (read from our results; a figure pins it), `roi_estimate` shrunk, `swing` 0.25 (read only by
the swing estimate). `config/bankroll.json`: `start` 1000, `since` null,
`sports` null.

Outputs under `data/nba/output/`, stamped:

| File | Content |
|---|---|
| `chosen_entries.classic.<stamp>.csv` | the DK upload file: your entry rows with PG..UTIL filled as "Name (id)" |
| `chosen_entries.exposures.<stamp>.csv` | player exposure across the chosen entries |
| `chosen_entries.lineups.<stamp>.csv` | one row per player per chosen entry with the lineup's sim cash %, the ROI the chooser ranked on (`avg_roi`) and the sim's own (`avg_roi_raw`) |
| `chosen_entries.choose.<stamp>.json` | what the chooser saw per contest: counts, the book, the greedy trace, cross-fit honest expectation; for the slate method the slate book under each contest it chose (`slate`: dollar distribution, exchange pass, per-contest split, placements) |
| `chosen_entries.simroi.<stamp>.npz` | each pick's per-simulation ROI, for the luck and calibration tests |

The desk's **exposures** view reads the newest choose run that covered the loaded slate's contests
and joins every chosen player to the pool as it stands now (entries, exposure, field ownership and
leverage, projection at pick vs now, status with OUT struck in red, value, team totals). The desk's
Downloads list serves the CSVs; `/export/lineups.csv` streams the whole generated pool.

## Late swap

After lock the swap plays against the **real** field: the contest's standings export (fetched as a step of
its own, reused until the next tip), its open slots completed by the optimiser; by default one export,
the biggest contest's, completed once and sampled at every contest's size. Each entry gets N distinct
candidates and the contest's entries are assigned one lineup each, none twice (`assign_unique`). See
[game-day.md](game-day.md) step 7 and `src/ivan/sports/nba/lateswap/swap.py`.

## Reading a sim report

`data/nba/diagnostics/<contest>/report.json`: `field` (size, sampler, how many unique lineups,
duplication), `payouts` (table, scaling), `scores` (percentiles of the field, the cash line), `checks`
(prize pool conserved, every entry paid at most once). The NFL web app's Contests page renders the
NFL equivalent; the NBA desk does not render these yet, so read the JSON or the sim job log.
