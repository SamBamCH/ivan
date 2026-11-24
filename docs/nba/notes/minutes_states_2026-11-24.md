# Bench players, the simulated field, and minutes by state (2026-11-24)

Follow-up to [chooser_replay_2026-11-24.md](chooser_replay_2026-11-24.md) and
[tail_audit_2026-11-24.md](tail_audit_2026-11-24.md), on two claims the tail audit's pooled tables had passed over: that
we overproject bench players and think they pay more than they do, and that the sim under-represents them. Both hold on
a sharper cut. A minutes-by-state model was built and gated; it is on file and **off**.

A correction to the tail audit's "what follows" 2: "about a third of our gap to the public was real" argues for a public
weight near 0.67, which is where `projection.public_weight` (0.6, since 2026-11-23) already is. Nearly all of the 19 replay
slates were played before the blend.

## 1. The bench players in our lineups (17 slates with picks, 11-04 to 11-23)

Weighted by our exposure, at the projection the chooser saw (before the blend on all but the last slate):

| Role | Our projection | Public | Scored | Roster slots: ours / real field / simulated field |
|---|---|---|---|---|
| bench | 23.6 | 18.3 | 18.7 | 19.1% / 15.7% / 13.2% |
| starter | 37.1 | 35.4 | 34.7 | 80.9% / 84.3% / 86.8% |

Bench players we rostered were 26% over what they scored, starters 7%.

## 2. The simulated field does not hold the players we like (128 contests, 18 slates)

Each contest's simulated field (`output/sim/<stamp>/contest_<id>.npz`, `player_exposure_pct`) against the real
`%Drafted` of the same contest, lineup-eligible players (projection 15+):

| Role | Our projection against the public's | n | Simulated field | Real field | Ours | Ours | Public | Scored |
|---|---|---|---|---|---|---|---|---|
| bench | 3+ under | 322 | 4.4% | 2.2% | 0.0% | 17.6 | 22.1 | 18.6 |
| bench | within 3 | 2,632 | 3.9% | 3.0% | 2.4% | 20.9 | 21.0 | 17.5 |
| bench | 3+ over | 935 | **0.5%** | **4.5%** | 13.7% | 20.0 | 13.2 | 16.1 |
| starter | 3+ under | 274 | 14.7% | 11.3% | 1.1% | 30.9 | 35.2 | 36.8 |
| starter | within 3 | 6,904 | 11.4% | 10.5% | 9.0% | 32.6 | 32.4 | 30.7 |
| starter | 3+ over | 708 | 8.6% | 13.1% | 27.4% | 34.3 | 28.7 | 30.5 |

The simulated field is built on the public projection alone, near its optimum, so a player the public number has low is
almost never in it. The real field held those bench players nine times as often (and more than it held the bench players
both numbers agree on). The sim therefore pays us for being alone on players the real field also had.

Every lineup the sim scored (3.95 million lineup-contests), by bench players held:

| Bench players | Share of scored | Share of picked | Simulated ROI | Our projection | Public | Real points | Ownership sum: simulated / real |
|---|---|---|---|---|---|---|---|
| 0 | 27.2% | 18.0% | 103% | 275.8 | 263.5 | 259.3 | 188 / 188 |
| 1 | 41.0% | 37.5% | 92% | 270.6 | 258.4 | 252.4 | 177 / 180 |
| 2 | 23.7% | 27.4% | 113% | 267.3 | 254.7 | 250.0 | 163 / 172 |
| 3 | 7.1% | 12.7% | 168% | 266.0 | 250.4 | 246.1 | 145 / 159 |
| 4 | 0.9% | 3.6% | 219% | 263.8 | 245.5 | 241.9 | 125 / 139 |

Simulated ROI rises with every bench player past the first while real points fall 17, and the simulated field's
ownership of the lineup falls further below the real field's. The picks hold 1.49 bench players a lineup against 1.14 in
what was scored.

## 3. Minutes by state (34 slates of tip records, 3,508 player-games)

The plan's state against the real one: a planned starter started 95% of the time; a man planned off the bench started
8.5% (17.6% of those pinned 22 to 30). When the state held, minutes of the men who played:

| State | Pin band | n | Pin | Own minutes in the state | Real |
|---|---|---|---|---|---|
| bench | up to 12 | 209 | 9.6 | 12.1 | 12.5 |
| bench | 12-22 | 958 | 17.7 | 17.1 | 17.0 |
| bench | 22-30 | 302 | 24.9 | 21.7 | 22.6 |
| start | 12-22 | 58 | 20.3 | 22.2 | 22.3 |
| start | 22-30 | 681 | 27.5 | 28.3 | 28.0 |
| start | 30+ | 838 | 33.6 | 32.3 | 32.2 |

A bench man who started played 26.3 against a pin of 24.1; a starter who came off the bench 21.7 against 26.5. A man
planned off the bench did not play 27.8% of nights pinned up to 12, 5.1% at 12 to 22, 1.6% at 22 to 30; the draw had him
off 32.4%, 9.6% and 3.2%.

The fit (`scripts/nba/fit_minutes_states.py`): start = 1.41 + 0.393 x pin + 0.544 x own minutes when starting; bench =
3.36 + 0.437 x pin + 0.379 x own minutes off the bench. Leave one slate out, players who played: bench MAE 5.22 (pin) to
4.93, bias +0.27 to -0.03; starters 4.30 to 4.05, +0.63 to +0.06; bench pinned 22 to 30 bias +1.95 to -0.59; starters
pinned 30+ +1.56 to +0.10; bench pinned up to 12 -3.23 to -0.76.

## 4. The gate (table fitted on the 14 slates to 11-08, drawn on the 20 since 11-09, 400 worlds)

`scripts/nba/rerun_slate.py --compare stints,states --since 2026-11-09 --states-model FILE`:

| Row | stints (live) | states |
|---|---|---|
| minutes MAE / bias / in the 10-90 band | 4.86 / -1.36 / 80.7% | 4.72 / -1.45 / 83.4% |
| fantasy points MAE / bias | 7.365 / -0.66 | 7.331 / -0.75 |
| minutes, planned up to 12: MAE / bias | 6.68 / -1.30 | 6.73 / +1.08 |
| planned 12-22 | 5.69 / -0.19 | 5.50 / +0.14 |
| planned 22-30 | 4.68 / -0.45 | 4.65 / -0.75 |
| planned 30+ | 4.13 / +0.10 | 4.02 / -0.67 |

Players and not averages (`scripts/nba/tail_audit.py --since 2026-11-09 --states`, 1,000 worlds, lineup-eligible, "ours"
after the public blend):

| Group | n | Ours, stints | Ours, states | Public | Scored | 10+ too high: stints / states / public |
|---|---|---|---|---|---|---|
| bench | 495 | 20.5 | 20.1 | 20.4 | 19.4 | 16% / 15% / 16% |
| bench, ours 3+ over the public | 33 | 19.0 | 18.2 | 15.1 | 17.6 | 15% / 12% / 0% |
| the 5 largest gaps over the public a slate | 100 | 21.3 | 20.9 | 18.1 | 20.1 | 16% / 15% / 9% |
| bench pinned 22+ | 231 | 22.9 | 22.2 | 22.9 | 22.8 | 13% / 11% / 14% |
| starters pinned 33+ | 286 | 37.7 | 37.0 | 38.8 | 38.7 | 15% / 14% / 19% |

- The model moves the bench the right way by a little (bias +1.2 to +0.8; the bench players we have over the public
  +1.5 to +0.6) and overshoots where the pins of this window were already right: bench pinned 22+ is drawn at 23.1
  minutes against 24.4 played (pin 25.1), and the stars lose 0.7 points they were already short of.
- The large misses on the players we had over the public are not errors of the centre. One by one: Malik Monk 11-10
  (pinned 20, played 2.5), GG Jackson 11-14 (25, 2.9), Tre Johnson 11-20 (19, 4.4), TJ McConnell 11-09 (20, 8.1), Ousmane
  Dieng 11-13 (30, 4.8), Luka Garza 11-11 (22, 10.9), and three scratched after the record (Zion Williamson, Zach Edey,
  Jase Richardson). They are nights a man barely plays. The fitted chance a bench man pinned at 20 does not play at all is
  5%, and a night of a few minutes is not a state in this model.
- With the blend, where ours is 3+ over the public we are nearer than the public on average (19.0, 15.1, scored 17.6
  for the bench), and wrong by 10+ more often (15% against 0%).

## What follows

1. `gamesim.minutes_states` stays off. The gate shows a small gain in minutes and no gain in the players that matter
   most; the stars' shrink costs points. Turning it on is a decision for after the next two items.
2. The simulated field is the larger defect: it is built on one projection and so cannot hold the players that
   projection has low. It needs the real field's spread of opinion (section 2 is the measure: 0.5% against 4.5%), gated
   by `scripts/nba/backtest_field.py`.
3. The third state is a short night, not only a DNP: the chance a bench man gets under eight minutes, by pin and by
   his own record, drawn per world, is what the one-by-one list asks for.
