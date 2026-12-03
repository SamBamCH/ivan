# A level is what he scores when he plays (2026-12-03)

Why Santi Aldama was in 62% of the entries on 2026-12-02 at 3% ownership, the three assumptions behind it that the
tip records do not support, and the change (`gamesim.level_basis`, `gamesim.priced_play`, `gamesim.status_scratch`,
all on). Gate: `scripts/nba/played_levels.py`, 40 slates with a tip record and props, 2026-11-04 to 12-02, each
drawn from its first tip record at 300 worlds, 3,778 player-games pinned at 8+ minutes. The sit rates and the played
target line were measured on 47 slates (10-23 to 12-02), which include those 40: in-sample.

## 1. What happened

Slate 157582. The mapping had Aldama ($3,400, a points prop, no status) at 19 minutes and 20.7 fantasy points; the
public number was 20.5. In the draw:

| | mapping | draw |
|---|---|---|
| share of worlds out | | 41% |
| minutes when he plays | 19 | 21.5 |
| fantasy points when he plays | 20.7 | 31.0 (his season high is 26.0) |
| mean over every world | 20.7 | 18.2 |

The contest sim paid for the tail: in the $30K mini-MAX candidates with him averaged +154% against +52% without
(+285% in the worlds he played, -58% in the worlds he sat), and the chooser took him in 59 of 95 entries. He played
1.6 minutes and scored 0.

Two things combined. The mapping gave him the 35% bench scratch chance for a salary of $3,500 or less
(`team_minutes.scratch_bench`) on top of his cut history. And his level was a mean over **every** world: the prop
solve moved him until his mean over all worlds was the target, and the pull toward the public number scaled his
samples until his mean over all worlds was the blend. Zeros stay zero under a scale, so the worlds he played carried
the points of the worlds he sat.

## 2. The assumptions against the records

`scripts/nba/played_levels.py --sits`, 4,614 pinned players on 47 slates:

| | n | drawn / mapped out | really sat |
|---|---|---|---|
| bench, points prop, no status | 1,261 | 7.6% of worlds | **1.3%** |
| of those, the 17 given the 35% salary scratch | 17 | 42% | 0 of 17 |
| bench, no points prop, no status | 1,037 | 21% | 19% |
| questionable, off the bench | 59 | 4% | **46%** |
| questionable, in the five | 65 | 0% | **15%** |

- **A posted points prop means he plays.** The books do not price a man who may not be used. The salary scratch is
  right for the unpriced ($3,500 or less: 25% sat) and wrong for the priced.
- **A questionable man was drawn as certain.** The mapping gives a pinned row or a named starter no scratch chance,
  and every rotation row is pinned, so the status table's 35% was never applied.
- **A public number built from history is a mean over every night.** 854 unpriced no-status bench players: public
  9.9, scored 10.1 over every night and 12.5 on the nights they played. A number built from tonight's props is what
  he scores when he plays.

## 3. The change

- `gamesim.level_basis = played`. The prop targets are `market.target_mean` on the line fitted on the nights he
  played (`DEFAULT_TARGET_PLAYED`; bench points -1.04 + 0.968 x market mean against -0.68 + 0.899 with the nights he
  sat counted as 0), the solve wants each priced man's all-world mean at target x the share of worlds he plays, and
  `worlds.level_ratio` pulls his mean over the worlds he plays toward the public number. A hand fpts pin is the same
  kind of number: what he scores when he plays. A history-built public number is pulled on the every-world mean as
  before.
- `gamesim.priced_play = 0.987`. A man off the bench with a points prop and no status is on the floor in that share of
  the worlds (the play% mechanism), in place of his cut history's sits and the salary scratch. A typed play% wins.
- `gamesim.status_scratch`. Q and GTD: scratched 45% off the bench, 15% in the five. A typed play% wins.
- The desk: the team page's fpts cell says what he scores when he plays and how often he sits, and the special
  considerations list every player whose draw says something the page does not (`projection.checks`,
  `scripts/nba/draw_check.py`). On the 12-02 slate as stored the check gives 58 warnings.

## 4. The gate

Fantasy points. sat = share of worlds / nights without minutes; when he plays = mean over those worlds / nights.

| Group | n | Sat drawn now / new | Sat real | When he plays now / new | Real | Mean bias now / new | MAE now / new |
|---|---|---|---|---|---|---|---|
| starters, no status | 1,768 | 0.0% / 0.0% | 0.6% | 30.8 / 30.9 | 30.9 | +0.02 / +0.14 | 8.34 / 8.36 |
| bench, priced | 1,045 | 7.6% / 1.1% | 1.5% | 19.65 / 18.67 | 18.46 | +0.02 / +0.30 | 7.10 / 7.13 |
| bench, unpriced | 854 | 21.4% / 21.5% | 19.1% | 12.1 / 12.0 | 12.5 | -0.47 / -0.54 | 6.78 / 6.78 |
| has a status | 111 | 5.6% / 31.4% | 30.6% | 26.0 / 27.3 | 24.3 | +8.18 / +2.79 | 13.39 / 11.59 |
| all | 3,778 | 7.1% / 6.1% | 5.9% | 23.3 / 23.2 | 23.6 | +0.15 / +0.11 | 7.79 / 7.76 |

The priced bench's mean was unbiased before only because two errors cancelled: out of too many worlds, too high in
the rest. `played` alone, without `priced_play`, leaves it 0.79 low.

The selected tail:

| | n | Sat drawn now / new | Sat real | When he plays now / new | Drawn p90 now / new | Scored | Scored over p90 now / new |
|---|---|---|---|---|---|---|---|
| the 5 largest gaps of ours over the public a slate | 200 | 13% / 8% | 23% | 17.5 / 17.0 | 26.2 / 25.8 | 15.8 | 16% / 17% |
| the 5 cheap players a slate with the highest p90 for the price | 200 | 11% / 6% | 4% | 20.7 / 20.4 | 32.0 / 31.6 | 18.6 / 19.5 | 10% / 13% |
| priced bench with the 35% salary scratch | 17 | 42% / 1% | 0% | 21.0 / 12.8 | | 14.0 | |

One by one, 12-02 (slate 157582), now / new:

| Player | Salary | Sat | When he plays | p90 | p99 | Scored |
|---|---|---|---|---|---|---|
| Santi Aldama | 3,400 | 44% / 0% | 28.8 / 17.1 | 42.5 / 29.2 | 54.7 / 39.8 | 0.0 (1.6 minutes) |
| Sam Hauser | 3,500 | 38% / 0% | 25.9 / 15.9 | 36.5 / 26.6 | 56.2 / 33.8 | 21.2 |
| Keon Ellis | 3,300 | 40% / 0% | 20.8 / 13.6 | 31.5 / 23.3 | 43.4 / 29.6 | 16.5 |

## 5. Still open

- The top of the draw is thin for the bench under both: priced bench players scored over the drawn p99 2.1% of the
  time (1.7% before), unpriced 3.2%.
- Players with a status are still 2.8 high and 1.3 high when they play (27.3 against 24.3): a questionable man who
  plays is often limited, and his prop was posted before the status.
- The largest gaps over the public sit out 23% of nights against 8% drawn: they are mostly unpriced men whose minutes
  the plan has and the coach does not.
- A man can carry a prop-built public number (`pub_source` props) and no market rate in the slate's table (4 on
  slate 157582 as stored at 18:48, Max Christie among them): the draw treats him as unpriced, so he keeps the salary
  scratch and is pulled toward a when-he-plays number. Not looked into.
- Checked on a copy of slate 157582 re-projected with the three settings: the draw check goes from 58 warnings to 7,
  Aldama is 18.6 ± 8.3 (18.8 when he plays, out of 1% of the worlds) against 18.2 ± 17.6. The team card's new line and
  list were read from the served HTML, not seen in a browser.
- No contest-level replay of the chooser on the new draw was run.
- `data/nba/models/projection_calibration.json` has no `target_played`; the code's fit is used.
  `scripts/nba/prop_targets.py --write` keeps both lines.
