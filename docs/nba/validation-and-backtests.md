# NBA: validation, backtests and refits

Projected against actual is the bread and butter: every claim the model made before lock is lined
up with the box score after it. This page lists what exists, what each one measures and how to
run it. Findings with dates are in [notes/](notes/).

## The scorecard (`ivan.sports.nba.backtest.validation`, `scripts/nba/validate.py`)

```bash
venv/bin/python scripts/nba/validate.py scorecard                          # every slate with box scores and no scorecard yet (what nightly runs)
venv/bin/python scripts/nba/validate.py scorecard --draft-group 155647 --force
venv/bin/python scripts/nba/validate.py scorecard --date 2026-10-25
venv/bin/python scripts/nba/validate.py history                            # the headline numbers per scored slate, as a trend
venv/bin/python scripts/nba/validate.py review [--team BOS] [--all] [--min-score 4]   # the current pool: minutes provenance + flags per team
venv/bin/python scripts/nba/validate.py replay --draft-group 155647 [--no-compare]    # re-project a past slate with the salary blend and history only
```

The scorecard takes the last projection capture before the slate's lock (`nba_projection_capture`,
source `ours`, with the history context each row carries: baseline minutes, history team and games,
play rate, fppm, usage multiplier, market fpts, minutes model) and joins the box scores. Every
fantasy-point miss is split into the part the minutes explain and the part the rate explains:

```
fpts_proj − fpts_act = (min_proj − min_act) · fpm_proj + min_act · (fpm_proj − fpm_act)
```

Players are classed by where their minutes came from (same team as history, new team, no history, a
pin); summaries by starter label, priced or not, salary tier and history class; DK's own average and
the books' implied points stand beside as yardsticks; plain-language findings. One CSV + JSON per slate
under `data/nba/diagnostics/scorecard/`, read back by `history`. The desk's player notes that stood at lock
(`ivan.sports.nba.slate.notes.at`: written before it, not cleared by then) are in the JSON as `notes`, in the CSV as a `note`
column, and in the printed report with each player's minutes and points projected against actual; a scorecard
built before a note existed gets it with `--force`. The desk's cards carry the same flags
as `review`.

## Is a day ready to backtest? (`ivan.sports.nba.backtest.readiness`, `scripts/nba/readiness.py`)

```bash
venv/bin/python scripts/nba/readiness.py                 # every day with a held past slate: ready / pending / failed, why
venv/bin/python scripts/nba/readiness.py --slate 156176  # one slate: the box scores, the money, the scrape record
```

Per held past slate: **ready** when the box scores of every team of the slate are on file (`nba_stats` on the slate's day)
and, where we played, the results ledger is complete (a final standings export of every contest of ours); **failed** when
a fetch failed and nothing can be backtested until it is fixed (a standings scrape recorded failures or a needed login,
`slates/<dg>/results/scrape.json`; box scores still missing 36 hours after lock; a ledger that cannot be read);
**pending** otherwise. A day is failed when any of its slates is, ready when all are. The calendar in the bar and the
picker's day list colour the day by it (green, red, none); the status is cached two minutes per process.

## One slate's results (`ivan.sports.nba.backtest.slate`, `scripts/nba/backtest_slate.py`, the desk's backtest view)

Per past slate: our entries' results from DraftKings' **final** standings exports (a contest with only a mid-slate
export or none is listed unscored, never given a number) against the chooser's claim, each contest (drilled into on the
desk: our entries there with their field copies, the field's ownership against ours, the payout curve), and every player's
projection at lock against the box score, with each team's game as played over our grid. Read only. How the numbers are
made is on [../web/nba-desk.md](../web/nba-desk.md#backtest-view-backtest-dgdraft-group-_nba_backtesthtml); what a past
slate is missing (box scores, final exports) is fetched from the same page.
On the desk these sit folded under the slate's games (the money, the player table). `--date` lists every held slate whose `slate.json` day is that date. The redesign this is the first step of (one lock
snapshot per slate, each date's data on its own, the pre-lock models re-run on it against the actuals) is
[notes/backtest_redesign_2026-11-05.md](notes/backtest_redesign_2026-11-05.md).

## One game of a past slate (`ivan.sports.nba.backtest.game`, `scripts/nba/backtest_game.py`, the backtest view's games)

```bash
venv/bin/python scripts/nba/backtest_game.py --slate 156831                          # the games: line vs final, the published numbers' errors
venv/bin/python scripts/nba/backtest_game.py --slate 156831 --game MIL-MIA            # the game (drawn first when no draw is on file)
venv/bin/python scripts/nba/backtest_game.py --slate 156831 --game MIA --set "bam adebayo=36, nikola jovic=0" [--start NAME] [--bench NAME] [--spread -4.5] [--total 231] [--worlds 2000]
venv/bin/python scripts/nba/backtest_game.py --slate 156831 --game MIA --actual       # every player at the minutes he played, the five who started
venv/bin/python scripts/nba/backtest_game.py --slate 156831 --game MIA --reset
venv/bin/python scripts/nba/backtest_game.py --slate 156831 --game MIA --player "bam adebayo"
```

The backtest view's drill-down ([../web/nba-desk.md](../web/nba-desk.md), Backtest):
the slate's games, one game, one player. A game is judged on **its own tip record** (the newest at or before its tip) and
drawn from it by the game simulation on this checkout with the same as-of inputs as the rerun below (`rerun.history_as_of`,
`rates_as_of`, `soft_pool`, `lines_from_record`; `WorldContext.build(as_of=day)`), one game at a time, so it answers in
seconds and can be asked again with different inputs: a player's minutes, who starts, the line. The answers are kept
under `data/nba/slates/<dg>/backtest/<AWAY-HOME>/` (`base.json` the tip record as it was, `edits.json`, `what_if.json`);
each record holds per player the drawn means, the 101 quantiles of his fantasy points, the share of worlds at each whole
value of his minutes and of every stat, and the share of worlds he is on the floor each minute. What the edits mean is on
the desk's page. It is a looking glass, not a gate: a change to the sim still passes the rerun's scorecard over many
slates before it goes live.

## The money (`ivan.sports.nba.backtest.results`, `scripts/nba/results.py`)

```bash
venv/bin/python scripts/nba/results.py                       # every held past slate summed per day and overall
venv/bin/python scripts/nba/results.py --slate 156078        # one slate, per contest
venv/bin/python scripts/nba/results.py --slate 156078 --force
```

What our entries made, from DraftKings' word only: each contest's **final** standings export and the payout table (ties
share the places they cover). Our entries are the ones DraftKings lists under our user name (`config/nba.json`
`backtest.dk_user`, "SamBamCH (3/10)") plus any Entry ID the desk's upload files name; the contests are those the slate's
entries file names (unscored, with their fees, until scraped final) plus any final export where our name appears. Per
slate the result is cached in `data/nba/slates/<dg>/results/ledger.json`: a slate whose every contest has a final export
is **complete** and never recomputed (past results do not change); an incomplete one is re-checked at most every ten
minutes and recomputed when the exports on disk of any of the slate's contests are not the ones it saw (an export of a
contest the entries file does not name may carry our user name). The nightly warms the ledgers after the standings
derive, so the first page after a scrape does not pay the parse (about 2 s a slate). Each contest also carries the
tax's two sums (`gross_win`, `gross_loss`: per entry, the payout over the fee and what was lost of the fee). Where
DraftKings' entry history is imported (`scripts/dk_history.py import`, [../web/README.md](../web/README.md#the-money)),
`ledger_days` takes the money of the contests it lists from it; the slate's own backtest view keeps the exports' numbers.

Where it shows, **on this machine only** (a consumer desk, the server, gets none of it: `Sport.ledger` is None there and
the backtest view keeps only the model's columns): the Ivan home tile (the season), the home page's strip over every
sport with the tax on the total ([../web/README.md](../web/README.md#the-money), `scripts/pnl.py`), the NBA picker's
strip under its heading (the season) and each day's row and heading (that day), and the slate's backtest view (that slate). The model's
checks below are separate from this: the money is the actual, they are the claims.

## The record at each game's tip (`ivan.sports.nba.backtest.tips`, `scripts/nba/tips.py`)

```bash
venv/bin/python scripts/nba/tips.py list --slate 156078
venv/bin/python scripts/nba/tips.py backfill --slate 156078 | --all      # from the archive's at_tip captures (slates before 2026-11-05)
venv/bin/python scripts/nba/tips.py show --slate 156078 --tip 2026-11-04T18:00
```

The source of truth for a backtest of a game: what the system knew when that game tipped, written once by the archive
timer to `data/nba/slates/<dg>/tips/<YYYYMMDD-HHMM>/` (the pool with its projections, ownership and grid rows; the props
as stored; the game lines; the slate's news seen by then; a copy of the day's edits). A model re-run for a game may read
that tip's record, the box scores and stints dated before the slate's day, and the slate's contests, payouts and
entries: nothing dated after the tip. From 2026-11-19 the record also carries each player's soft-pool fields (`p_cut`,
`fringe_p`, `fringe_minutes`, `minutes_sd`; `p_sit` and the hand `p_play` from 2026-11-27, the hand `min_cap` from 2026-12-03), his `p_out`, `boundary_sd` and stored per-minute `rates`; a record written
before that has them empty and the rerun fills the soft pool from the history as of the day (`rerun.soft_pool`). Tips backfilled from the archive captures carry players, props and lines only (no
edits or news were kept then) and say so in `meta.json`. The layout and what is deliberately not stored are in the
module's docstring and [data.md](data.md).

## The field backtest (`ivan.sports.nba.backtest.field`, `scripts/nba/backtest_field.py`)

```bash
venv/bin/python scripts/nba/backtest_field.py                                   # every final derived contest, model field of 3,000 entries
venv/bin/python scripts/nba/backtest_field.py --since 2026-10-25 --field-size 10000 --workers 8
venv/bin/python scripts/nba/backtest_field.py --contest-ids 197118943 --no-model   # lock and softmax ownership only, seconds
```

The real fields of the season (every derived contest from a **final** standings export, [overnight.md](overnight.md))
against what the field model says they should have been, rebuilt from the slate's last archive capture before lock
exactly as the live path builds it: the public projection (`public_projection.project_detail` on the capture's pool
with its starter labels, the props posted for that night, the box scores before that day; an unpriced starter takes
our own number from the slate's first tip record, `backtest.field.ours_at_tip`, the pull toward the public undone on
records since 2026-11-23), then the two-group field
(`field.model.simulate_field` with `data/nba/models/field_two_group.json`) at `--field-size` entries, one per slate,
every contest of the slate compared to it the way the sim slices one field per run. Two more columns stand beside
it: **lock**, the ownership the desk showed when the slate locked (the `at_tip` capture's ownership column, archived
since 2026-10-23), and **softmax**, the ownership model fitted on real contests (`field.model.predict`).

Per contest: ownership MAE over the players the public could roster, MAE over the real top 20, Spearman, how many
of the real top 10 the model also ranks there, and the chalk's concentration (the eight most-owned players' summed
ownership) real against model; then the shape, real subsampled to the model's size against the model's field:
lineup strength under the public projection relative to its optimal (p10/p50/p90, within 5 %/10 %), duplicate
share, max copies, salary left. Across contests: calibration (players binned by predicted ownership against the
real mean), bias by salary tier, by where the public number came from (`pub_source`), by starter and by real ownership, the largest misses. Output under
`data/nba/diagnostics/field_backtest/<stamp>/` (`report.txt`, `contests.csv`, `players.csv`, `summary.json`); the
model field per slate is cached under `data/nba/derived/field_backtest/` by capture, public projection, parameters
and seed, so a second run costs seconds. Findings: [notes/field_backtest_2026-11-05.md](notes/field_backtest_2026-11-05.md);
the sampler's knobs against simpler variants by slate size (one noise knob scaled by the game count matches the real
fields better than the five-knob two-group model; not applied): [notes/field_sampler_ablation_2026-11-05.md](notes/field_sampler_ablation_2026-11-05.md).

## One contest's field against the sim's (`ivan.sports.nba.backtest.field_dist`, `scripts/nba/backtest_field_dist.py`)

```bash
venv/bin/python scripts/nba/backtest_field_dist.py --slate 157439                       # every contest of the slate the sim kept a field for
venv/bin/python scripts/nba/backtest_field_dist.py --slate 157439 --contest 198327587
```

Where the field backtest above rebuilds the model's field from the archive, this compares a contest's real field (its
derived field, final exports only) with **the field the sim actually scored our candidates against** that night: the
newest sim run's artifact for the contest (`data/nba/slates/<dg>/output/sim/<stamp>/contest_<id>.npz`, written by
`scripts/nba/sim.py` only, so before lock). Both are measured with the same per-player numbers and every entry counts
once (copies included), as histograms on shared bins whose end bins collect what lies beyond them: salary used, projected
points (our last projection before lock, `standings.projection_at_lock`), summed ownership (each player's ownership in
the **real** field, summed over the eight), points scored (the real field's are DraftKings'; the predicted lineups are
scored with DraftKings' points for anyone the real field rostered and the box score for the rest; the real field
late-swaps a player ruled out after lock and the predicted one cannot), copies of the lineup (both fields drawn down to
the same number of entries, since duplication grows with size) and the most players from one team. Per measure: the mean
and 10-50-90 of each field and **gap**, the share of entries that would have to move to another bin for the two to match;
then the players whose ownership in the predicted field was furthest from the real one. The script prints it; the
backtest's contest panel draws it ([../web/nba-desk.md](../web/nba-desk.md), Backtest).
Read only, nothing is written.

## The field's parameters (`scripts/nba/field_model.py`)

```bash
venv/bin/python scripts/nba/field_model.py validate | fit | check
```

Needs derived real contests from the standings scrape ([overnight.md](overnight.md)). `validate` is
leave-one-slate-out on every derived contest against baselines, `fit` writes
`data/nba/models/field_ownership.json`, `check` scores the saved model on slates it was not fitted on (the honest
test; run after every scrape). The two-group field's own parameters (`field_two_group.json`: optimizer share,
provider and personal noise) were fitted 2026-10-24 on the first 29 contests by a one-off that was not kept; the
field backtest above is how they are checked, and a refit is a grid over those knobs scored by it. The generator's
`randomness` 0.25 and floor were set the same way against real fields in 2026-10.

## Historical market data (the-odds-api, billed)

```bash
venv/bin/python scripts/nba/fetch_historical_lines.py --start 2025-10-21 --end 2026-01-31 --dry-run     # game lines, one snapshot per day
venv/bin/python scripts/nba/fetch_historical_props.py --stokastic-days --dry-run                        # props for the days projection_snapshot has Stokastic
venv/bin/python scripts/nba/fetch_historical_props.py --field-days --before 60 --max-credits 3000 --reserve 3000
venv/bin/python scripts/nba/fetch_historical_props.py --rebuild                                         # re-derive the parquet files from stored raw, no requests
```

Historical requests cost about ten times a live one per market (about 60 credits a game for the six
main markets, 120 with alternates); both scripts print the cost first, `--dry-run` only lists days,
`--max-credits` and `--reserve` stop a run. Raw under `data/nba/raw/odds/{events,lines,props}_hist/`,
derived parquet under `data/nba/derived/props_hist/`, lines CSV at `data/nba/input/historical_lines.csv`.
Eleven days of last season's props are stored; they are what the public projection replica and the
book-implied minutes were fitted on.

## Play-by-play checks (`scripts/nba/pbp.py`)

```bash
venv/bin/python scripts/nba/pbp.py check --game-ids 0022600002            # stint minutes vs the box score, per player
venv/bin/python scripts/nba/pbp.py rotation --team NYK --games 10 [--before 2026-10-20]
venv/bin/python scripts/nba/pbp.py rebuild [--since 2026-10-01]           # re-reconstruct stints, fouls, pairs from stored raw (no fetch)
```

## The game simulation's data (`ivan.sports.nba.gamesim`, `scripts/nba/gamesim.py`)

```bash
venv/bin/python scripts/nba/gamesim.py events [--since 2026-10-01] [--rebuild]     # the events store from the stored feeds (incremental)
venv/bin/python scripts/nba/gamesim.py check [--game-ids 0022500001]              # the parse against the box score
venv/bin/python scripts/nba/gamesim.py exits [--team BOS]                         # who inherits a mid-game exit: the heir rules scored
venv/bin/python scripts/nba/gamesim.py fit-script [--no-write]                     # layer A: the game script's parameters from the lined games
venv/bin/python scripts/nba/gamesim.py check-script [-n 2000]                      # layer A: PIT coverage of totals and margins, pace, overtime, garbage time
venv/bin/python scripts/nba/gamesim.py check-usage [--start --end]                 # layer C: shares over the real fives vs per-minute rates, true minutes plugged in
venv/bin/python scripts/nba/gamesim.py check-rotation [--start --end] [-n 300]     # layer B: the rotation draw vs the current sampler, the real margin path plugged in
venv/bin/python scripts/nba/gamesim.py stints-study [--only decay,replace,context,teams,star]   # substitutions measured: when a player comes out and returns, who comes in, which games count, a regular sitting
venv/bin/python scripts/nba/gamesim.py fit-stints [--before 2026-11-01] [--no-write]        # the stint model's tables -> data/nba/models/gamesim/stints.json
venv/bin/python scripts/nba/gamesim.py check-stints [--start --end] [-n 200] [--targets actual|usual]   # the stint draw on played games, the truth plugged in
venv/bin/python scripts/nba/gamesim.py draw-world --slate DG [-n 1000]             # the World on a slate: moments vs the lines, every player's line vs the pool
venv/bin/python scripts/nba/gamesim.py calibrate-world --slate DG [-n 400]         # the World's four game-level knobs against the real spread of totals, margins, team points, overtime
```

`events` turns every game with stints into one row per event (shot, free throw, rebound, turnover, steal, block, foul,
substitution) with the possession it ends and the five on the floor for both teams
(`data/nba/derived/gamesim/events.parquet`, 763 games in under a minute). `check` reconciles it with `nba_stats`:
shots, makes and free throws match exactly, points and rebounds on 99.6-99.8% of player-games (the rest are feed gaps),
counted possessions sit 0.3 per game below the classic estimate FGA - OREB + TOV + 0.44 FTA and the two teams' counts
differ by 0.9 on average (2026-11-07, 763 games). The layers of the game sim fit on this store
([notes/game_sim_plan_2026-11-07.md](notes/game_sim_plan_2026-11-07.md)).

`exits` measures who inherits the minutes of a player who leaves for good mid-game (`gamesim.fouls`): every exit with
four or more minutes left outside garbage time and blowouts, each teammate's gain over his own trailing curve, and six
heir rules scored on a held-out half (pairs, group, the sampler's best-substitute slot, proportional, the fitted flow
matrix, nobody). Finding 2026-11-07: single exits are noise, the aggregate flow is by position group (a big's minutes
40% to bigs, the backup big 22% himself, a fifth lost), and the sampler's slot rule is the worst
([notes/midgame_exits_2026-11-07.md](notes/midgame_exits_2026-11-07.md)). `--team` adds the team's own exits and who
gained; `--csv` writes `data/nba/diagnostics/gamesim/exits.csv` (+ `_heirs.csv`).

`stints-study` measures substitutions as events (`gamesim.stints`), the ground for a rotation the sim draws stint by
stint: one row per player per 20 seconds on the floor and on the bench, the held-out log loss of the out-chance and
the return as terms are added, the raw rates by game state and fouls, who comes in for whom scored on the bench that
was there (recorded pairs, EM over the multi-player swap sets, position flow, rest), minutes from context-matched
games, the two teams at the same dead balls, and the nights a regular sat. It reads every raw feed once into
`data/nba/derived/gamesim/timeline_stops.parquet` and `timeline_scores.parquet` (`--rebuild-timeline`). It changes
nothing in the sim. Findings 2026-11-16: the period clock predicts a substitution as well as time on the floor, the
best replacement rule names the man 47% of the time, and a sitting regular's minutes are spread over several
teammates with the new starter the top gainer on 28% of nights
([notes/stint_model_2026-11-16.md](notes/stint_model_2026-11-16.md)).

`fit-stints` and `check-stints` are the model built on those measurements (`gamesim.stints`; **not on the live path**:
the World still draws the mapped grid). `fit` makes four tables from every regular-season game before a date: the
chance a man on the floor comes out in a 20-second step (time on, period clock, role, stint number, phase x margin,
foul trouble), the chance a bench man comes in (rest, clock, role, the same state), the five who open the next period
at a break, and the position flow. `Stepper` draws a team one step at a time: each man on the floor may come out, and
each man out is replaced by a draw from the bench weighted by pair history (EM over the team's swap sets) plus position
flow, times the bench man's return chance; a sixth foul forces a man off. `calibrate` solves one tilt per player so
his median minutes land on a target (targets are scaled to 240 first). `check-stints` runs it on played games with
who played, who started, the real margin path and the real minutes plugged in, fitting as of `--start`: 2026-11-01
to 11-15, steering error 0.4 minutes, first stints calibrated, on-the-floor by minute better than the player's own
trailing curve (Brier 0.138 against 0.162).

`fit-script` / `check-script` are layer A, the game script (`gamesim.script`): each team's trailing pace and the books'
total and spread give the game's expected possessions and each team's points per possession; a world draws the pace,
the possessions per six-minute segment, the points per segment with the lead pulling the efficiencies back (the
leader eases off), garbage time off the margin path and overtime from a tie (close games tie more than possession
noise says). `fit-script` takes every parameter from a moment of the lined games (the historical lines CSV and this
season's `game_odds`, matched to the stored feeds by date and teams; 221 games on 2026-11-07) and writes
`data/nba/models/gamesim/script.json` with the window and the commit. `check-script` draws every lined game with its own
line: the real total and margin should sit inside the drawn 10-90 band 80% of the time with flat PIT fifths, the drawn
overtime and garbage-time rates should match the stints'. Result 2026-11-07 in
[notes/game_sim_fit_2026-11-07.md](notes/game_sim_fit_2026-11-07.md).

`check-usage` is layer C (`gamesim.usage`): each player's share of the possessions he is on the floor for (attempts,
threes, trips, turnovers per own possession; assists per teammate make; rebounds per miss; steals per opponent
possession; blocks per opponent attempt), trailing and shrunk toward his position group, and the team's pie (its own
endings per possession, its shares of misses and makes) that the five on the floor split. The check replays every game
of the window possession by possession with the real fives and scores the shares' expected counts against the real
ones, next to the current model's way (the trailing stat per minute times the true minutes). Result 2026-11-07 in the
same note: level on attempts when the minutes are known (7 of 9 stats a hair better), and the pie removes the bias on
nights a 25-minute teammate sat.

`check-rotation` is layer B (`gamesim.rotation`): the skeleton grid's substitutions jittered once per world and rasterised
to each player's coverage of every minute (five on the floor in every minute of every world, by construction), then the
game happening to the plan: scratches and foul-outs handed to heirs by the measured flow matrix and the room inside a
group, fouls as a process along each player's floor time at his own trailing rate with the coach's measured reaction
after the fourth and fifth, garbage time off the margin path (closers out only while the lead holds, the end of the
bench in), overtime for the five at the buzzer. The check proposes each team-game's grid from the stints before that
date, plugs in the real margin path and overtime, and scores the draw against the box score next to the current sampler
on the same grid: minutes MAE, bias and 10-90 coverage by role, by final margin and for the players who really reached
five fouls. Result 2026-11-07 in the same note.

`draw-world` / `calibrate-world` are the World itself (`gamesim.world`, the sampler the field, the sim and the chooser
read; [field-and-simulation.md](field-and-simulation.md#simulate-contestsimulatepy)). `calibrate-world` sets its four
game-level knobs on a slate's games so the drawn totals, margins, team points and overtime rate have the real spread
(the script's fit holds the real numbers); `draw-world` prints a slate's moments, the per-team reconciliation factor
(how far the pool's points sit from the lines) and every player's simulated line next to the pool's mean.

## The as-of rerun of a past slate (`ivan.sports.nba.backtest.rerun`, `scripts/nba/rerun_slate.py`, the backtest view)

```bash
venv/bin/python scripts/nba/rerun_slate.py --slate 156184 [-n 1000] [--seed 0]                   # every game from its own tip record (the backtest page's button)
venv/bin/python scripts/nba/rerun_slate.py --slate 156184 --tip 1800                             # the whole slate from one tip record instead (a diagnosis)
venv/bin/python scripts/nba/rerun_slate.py --slate 156184 --list
venv/bin/python scripts/nba/rerun_slate.py --slate 156184 --rotation stints --no-write          # the slate under the other rotation draw, nothing left on file
venv/bin/python scripts/nba/rerun_slate.py --compare plan,stints [--since 2026-11-01] [-n 400]  # every slate with a tip record under each rotation, scorecards pooled
venv/bin/python scripts/nba/rerun_slate.py --compare stints,states --since 2026-11-09 --states-model FILE   # states = the stint draw steered by the state of each man's night
venv/bin/python scripts/nba/fit_minutes_states.py [--until 2026-11-08 --out FILE] [--write]     # the minutes-by-state table (projection.minutes_states) and its leave-one-slate-out card
venv/bin/python scripts/nba/rerun_slate.py --compare stints,props [--since ...]                 # props = every priced player solved to his prop's target (gamesim.prop_targets)
venv/bin/python scripts/nba/rerun_slate.py --compare sit-table,sit-own [--since ...]            # who sits the night: the table's rate against each man's own (projection.cuts.sit_probability)
venv/bin/python scripts/nba/prop_targets.py [--since ...] [--csv FILE] [--write]                # the props against what happened, and the line that takes a market mean to the real mean
```

`prop_targets.py` (`ivan.sports.nba.backtest.props`) reads every slate's first tip record: each priced player's market
mean per stat beside the main line it came from, that line's de-vigged P(over), and the real number (0 when he did not
play). It prints how often the lines went over, the market mean against the real mean by stat and role and by the minutes
really played against the pin, the fit `real = a + b x market mean` per stat and role, and on slates the fit did not see
the bias and MAE of the market mean, one line per stat, a line per role and the main line itself. `--write` keeps the
fit as `target` in `data/nba/models/projection_calibration.json`; `projection.market.target_mean` reads it (the code's
own numbers when the file has none), and the rerun's targets come from the record's props through it
(`rerun.targets_from_record`).

`fit_minutes_states.py` fits what `gamesim.minutes_states` steers to (the centres per state and the bench's DNP chance,
[field-and-simulation.md](field-and-simulation.md)) from every slate's first tip record against the box scores, prints the
pin against the fitted centre on slates the fit did not see, and writes `data/nba/models/minutes_states.json` only with
`--write`. For a gate, fit up to a day into a file (`--until`, `--out`) and compare on the later slates with
`--states-model`.

The World drawn from the slate's **tip records**, every game from its own ([data.md](data.md): the pool with its minutes,
grid rows and scratch probabilities as the desk had them, the props and the game lines just before that game tipped;
`rerun.record_by_game` lays each team's rows, props and line from the newest record at or before its game's tip; the
gates that pool many slates, `--compare` and `--tip`, read one record for the whole slate, the first unless said)
with the history cut at that day (the
per-minute rates rebuilt the way the live projection built them: history before the day, the books' means over the
projected minutes where priced; shooting profiles and foul rates before the day; each team's pace from the events before
the day), then scored against the actuals **one layer at a time**: possessions and the finals per game from the events
store, every player's minutes, attempts, makes and outcomes and fantasy points from `nba_stats`, each as the drawn mean's
MAE and bias, the share of actuals inside the drawn 10-90 band and the mean percentile of the actual, with the error of
what was published at the tip (the projection, the line) beside it; since 2026-11-09 the published projection is itself the
World's mean (the desk draws each game when it projects), so the two fantasy-point columns differ by the inputs' drift
between the tip record's mapping and the rerun's history cut, not by model. The record (`slates/<dg>/rerun/<stamp>-<commit>/`)
adds a **minutes by role** block (planned ≤12 / 12-22 / 22-30 / 30+: bias, MAE, in-band, the actuals below the drawn p10
and above the p90, the share under 8 minutes, the drawn sd against the error's; DNPs counted), a **who sits** row per
role (the share of the worlds each man never gets on the floor against whether he played: the Brier score in the mae
column, drawn share less real share in the bias column) and a **pool minutes a
team** row (the World's drawn minutes against what the pool's players really played, and the minutes that went to players
outside the World), the gate for anything that touches who plays; it
keeps every stat of every player in every world, so the backtest view draws each player's distribution with his actual
inside it ([../web/nba-desk.md](../web/nba-desk.md), Backtest).
A slate archived before 2026-10-23 has no tip record and cannot be rerun. First result (slate 156184, 2026-11-06, 500
worlds): [notes/game_sim_fit_2026-11-07.md](notes/game_sim_fit_2026-11-07.md).

## How much of our number to keep against the public's (`ivan.sports.nba.backtest.blend`, `scripts/nba/public_blend.py`)

```bash
venv/bin/python scripts/nba/public_blend.py [--since 2026-10-28] [--min-games 3] [-n 300] [--seed 0]
```

```bash
venv/bin/python scripts/nba/played_levels.py --sits                                             # who really sat, by priced / role / status / salary (no draw)
venv/bin/python scripts/nba/played_levels.py [--since ...] [-n 300] [--csv rows.csv] [--variants now,played]   # the gate; --read rows.csv reports kept rows
venv/bin/python scripts/nba/draw_check.py [--slate DG] [--team XXX] [--warn]                    # the loaded slate's draw against its desk values
```

`played_levels.py` (`ivan.sports.nba.backtest.levels`) is the gate behind `gamesim.level_basis`, `gamesim.priced_play`
and `gamesim.status_scratch`. Every slate with a tip record is rerun from its first tip once per variant (`now`: the
level as the mean over every world; `played`; `played+priced`; `played+priced+status`), the level applied the way the
live draw applies it, and each player pinned at 8+ minutes gives a row. Printed by group (starters, priced bench,
unpriced bench, players with a status): the share of worlds he sat against the share of nights he sat, the mean's bias
and MAE, his mean over the worlds he plays against what he scored when he played, how often he scored over the drawn
p90 and p99; then the selected tail (per slate the 5 largest gaps of ours over the public and the 5 cheap players with
the highest p90 for the price) and, one by one, the players the present draw sits most whose played-worlds mean is
furthest over the public number. `draw_check.py` (`ivan.sports.nba.projection.checks`) reads a slate's projection
store and lists every player whose worlds say something the team page does not (the team card shows the same list:
[../web/nba-desk.md](../web/nba-desk.md)). Results: [notes/played_levels_2026-12-03.md](notes/played_levels_2026-12-03.md).

The gate behind `projection.public_weight`. Every held slate with a tip record is rerun from its first tip (the World's
own mean: the rerun never applies the blend) and each player with a box score gives one row: ours, the tip record's
`pub_fpts`, what he scored. Printed: the least-squares slope of `scored - pub` on `ours - pub`, pooled and per slate; the
MAE with the weight fitted on the other slates; MAE and bias at weights 1, 0.75, 0.6, 0.5, 0; the bias by how far ours
sat from the public number; and the 15 best players by projected value per slate under each weight (projected, scored,
owned). Nothing is written. Read 2026-11-23 (20 slates, 2,177 player-games): slope 0.56, under 1.0 on every slate;
[notes/public_blend_2026-11-23.md](notes/public_blend_2026-11-23.md).

## How the trailing history is weighted (`ivan.sports.nba.backtest.history_weights`, `scripts/nba/history_weights.py`)

```
venv/bin/python scripts/nba/history_weights.py [--start 2025-11-15] [--player "nikola vucevic"]
```

Walk-forward on the box scores alone, for the half-lives and the team / season discounts of
`projection.history`. For every game a player played, the state strictly before it predicts his
minutes (the trailing mean) and his fantasy points at the minutes he really played (the shrunk
per-minute rates alone). Printed as MAE / bias for the live weighting beside the alternatives
(`history_weights.SETTINGS`), over every player-game, over a player's first 15 games for a new team
and over his first 15 games of a season; `--player` prints one player's state today under each.
Run it before changing a constant in `history.py`; the rerun gate below covers the rates' effect on
the World, not the minutes (a tip record already holds the minutes). Measured 2026-11-16:
`notes/history_weights_2026-11-16.md`.

## Ways of choosing, scored in the real contests (`ivan.sports.nba.backtest.choosers`, `scripts/nba/compare_choosers.py`)

```bash
venv/bin/python scripts/nba/compare_choosers.py [--since 2026-11-02] [--until DAY] [--slate DG ...] [--csv rows.csv]
```

For every held slate with a stored candidate pool, and every contest of it with a final standings export and entries of
ours (N of them), six ways of filling those N entries from the same pool are scored in the real contest: our entries
are taken out of the export, the book put in, and everyone ranked and paid again (`results.ranked_payouts`, ties sharing
the places they cover).

| Book | What it is |
|---|---|
| `entered` | our entries as DraftKings scored them, late swaps included: the ledger's number |
| `chosen` | the chooser's lineups before lock (the newest `chosen_entries.lineups.*.csv` before lock), not late-swapped; its `claimed` column is the chooser's own ROI claim |
| `top_proj` | the N of the pool with the highest summed projection, ours as it stood when the chooser ran (the newest `output/projections/projections.*.csv` at or before the choose stamp) |
| `top_proj_cap` | the same with no player in more than 60% of the N (it comes back short when the pool is too narrow) |
| `top_proj_tip` | the N highest on our projection at the first tip (the tip record): it knows the late news |
| `top_pub` | the N highest on the public projection at the first tip; read it against `top_proj_tip` |
| `pool_random` | N of the pool at random, the mean of 20 draws: the pool's floor |

Only `entered` is late-swapped, so `chosen` is what the other books are read against. A book lineup's points are its
players' in the export's player table (the box score for a player nobody drafted); the log line per contest says for what
share of the field's entries the same table gives back DraftKings' points. Printed: each book's entries, fees, won, net,
ROI, cash rate, real points per lineup, projection, real ownership (summed `%Drafted`), and the share of its lineups in
the field's top 1% and 10%; then book against book with the slates resampled (the gap in dollars and in points per
lineup, with the 5th and 95th percentile); then slate by slate. Slates without a pool are listed as skipped (the
`lineup` table is kept from 2026-11-02). Nothing is written to a slate: the databases are opened read-only. The
points gap is the number to read on a few weeks of slates; the dollars turn on two or three nights.
First read: [notes/chooser_replay_2026-11-24.md](notes/chooser_replay_2026-11-24.md).

## Which ROI estimate picks the lineups that really did well (`ivan.sports.nba.backtest.roi_estimates`, `scripts/nba/roi_estimates.py`)

```bash
venv/bin/python scripts/nba/roi_estimates.py [--since 2026-11-02] [--until DAY] [--slate DG ...] [--k 0 --k 0.25 ...] [--csv rows.csv]
```

For every contest of a past slate with a final standings export, entries of ours (N) and stored sim results, every stored
candidate is given what it would really have been paid: its players' real points, ranked alone against the real field
with our entries taken out, ties sharing their places. The top N candidates by each reading of the sim are then a book:

| Book | Ranked by |
|---|---|
| `raw` | the sim's own mean ROI |
| `shrunk` | mean ROI after `chooser.shrink_rows` (where that makes every lineup the same, N at random) |
| `scaled` | mean ROI after `chooser.scale_rows` (random in the same case) |
| `swing_k` | mean ROI with a share k of each lineup's swing believed (`chooser.swing_rows`), one book per `--k` (0, 0.25, 0.5, 0.75) |
| `sim_median` | the lineup's median simulated score |
| `our_proj`, `pub_proj` | the summed projection: ours when the chooser ran, the public's at the first tip |
| `random` | N candidates at random |

Printed per book: real net and ROI, real points per lineup, real cash rate, the share in the field's top 10% and 1%, and
its gap to `raw` in points and dollars with the share of slate resamples in which it is ahead. It is what
`choose.swing` is set from. Two limits: the candidates of a run from before the result arrays are the best 6,000 by raw
ROI (a pool already picked on the number under test; the header says how many contests come from which store), and a
top-N rule is not the slate book, so it says which reading carries the signal, not what the chooser would have entered.
The points gap is the number to read; the dollars turn on a few nights. Read only.
First read: [notes/roi_estimate_2026-11-28.md](notes/roi_estimate_2026-11-28.md).

## The tail audit (`ivan.sports.nba.backtest.tails`, `scripts/nba/tail_audit.py`)

```bash
venv/bin/python scripts/nba/tail_audit.py [--since 2026-11-02] [--slate DG ...] [--worlds 1000] [--out DIR]
venv/bin/python scripts/nba/tail_audit.py --since 2026-11-09 --states [--states-model FILE]     # the redraw with the minutes steered by state
venv/bin/python scripts/nba/tail_audit.py --since 2026-11-01 --minute-cap off|on [--minute-cap-set JSON]   # without / with the ceiling of regulation minutes (gamesim.minute_cap), or with a table of its own
venv/bin/python scripts/nba/minute_cap.py [--since 2025-10-01]                                  # the box scores the ceiling's headroom is read from
venv/bin/python scripts/nba/minute_cap.py --draw --slate DG                                     # one slate drawn without and with the ceiling
```

A slate whose database cannot be read is skipped and listed with the ones that have no tip record.

Whether the top of the draw is nights that happen. Each held slate with a tip record is drawn again from its first tip
(`backtest.rerun` with nothing written) and every player's fantasy points are scaled to his level as the live draw scales
them (`gamesim.draw`: every sample times level / the World's mean, the level pulled toward the public projection by
`projection.public_weight`). Printed, by planned-minutes band and starter / bench:

- minutes and fantasy points, pooled drawn against pooled real, at the median, p90, p99 and maximum; how often the real
  number was over the player's drawn p90 and p99 (10% and 1% when the draw is right) and the share of worlds over the
  band's real maximum;
- a player's own record: the share of worlds in which he beats the most minutes / fantasy points he has on file, against
  the once in games + 1 nights a record falls and against how often one really fell;
- the level scaling: player-games by level / mean, with how often they sit and the drawn p99 with and without it;
- long nights (8+ minutes over the plan): how often, and fantasy points a minute on them against ordinary nights;
- our exposure against the real field (the largest contest's `%Drafted`): the players the chooser's picks held 15+
  points over the field, what they were projected and scored, and their flags above;
- our picked lineups against their own simulated scores (`contest.results`: the run's arrays, or the rows of an older run): where the real score fell, and
  the share of a lineup's simulated payout that came from its best 1% of worlds.

`--out` also writes `players.csv`, `exposure.csv` and `lineups.csv`. About 30 s a slate at 1,000 worlds.
First read: [notes/tail_audit_2026-11-24.md](notes/tail_audit_2026-11-24.md).

## What does not exist yet

- A replay adapter for NBA (`ivan.core.replay` runs archived slates with today's code; only NFL plugs in),
  so there is no end-to-end "replay a month with the current pipeline" and no settle/tax report. The chooser
  comparison above scores books built from the stored pool; it does not draw, simulate or choose again.
- A refit of the two-group field's parameters from the field backtest (the one-off fit of 2026-10-24 was not kept).
- Lineup and pool validation (did sim ROI rank lineups the way the real field did) from the sim
  artifacts, which `ivan.core.validation.lineup_report` / `pool_report` are built for; the NBA adapter is
  not written.
- Foul-trouble and blowout sampler models beyond the team minutes draw (deferred 2026-10-24); the game simulation
  that would carry them, with a check per layer, is planned in [notes/game_sim_plan_2026-11-07.md](notes/game_sim_plan_2026-11-07.md).

The decision rule for paying for Stokastic (phase 5 of [notes/plan_2026-27.md](notes/plan_2026-27.md))
waits on a season of `--compare` numbers: the market consensus and Stokastic correlate at 0.994, so
the real test of the odds layer is the slates captured through the season.
