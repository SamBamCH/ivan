# The ROI the chooser ranks on: every candidate kept, and how much of a lineup's swing to believe (2026-11-28)

Branch `nba-chooser-pool`. Nothing here changes what the live chooser picks until `config/nba.json` `choose.roi_estimate`
is moved off `shrunk`; what does change on merge is that the sim keeps every candidate (below).

## What was wrong

On 2026-11-28 (slate 157365) the desk showed the same claimed ROI for every pick of a contest. Two things made it:

1. **The sim kept the best 6,000 candidates by mean ROI** of 23,048 (`KEEP_RESULTS`), because the per-world results were
   JSON rows (about 1 GB a slate). The cut is made on the noisiest number the sim has; between 2,550 and 7,643 of the
   dropped lineups per contest had a higher cash rate than the median kept one.
2. **The shrinkage then saw only that slice.** `chooser.shrink_rows` compares the spread of the candidates' mean ROIs
   with the noise in each: in the kept slice the spread (sd 0.11 to 0.69 by contest) was under the noise (se 0.17 to
   1.53), so it put the true spread at zero and gave every lineup the pool's row. The picks then had nothing to be
   chosen on, and the claim was the mean of a slice already picked for high ROI (+35% to +135%).

## What was built

- **Every candidate's results are kept** as arrays beside the run (`contest.results`: `scores.npz` once per run,
  `results_<contest>.npz` per contest). On slate 157365: 23,255 candidates x 4 contests x 1,000 worlds in about 110 MB,
  the sim in 51 s. The chooser reads them all: 93,020 (contest, lineup) pairs, 53 to 100 s and 3.5 GB of memory for the
  slate book on the laptop (not timed on the server).
- **`choose.roi_estimate`**: `shrunk` (as before), `raw`, or `swing` with `choose.swing` (`chooser.estimate_rows`,
  shared with NFL). Each pick's claim now carries the sim's own ROI beside the estimate.
- **`scripts/nba/roi_estimates.py`**: the comparison below, from the repository.

With every candidate kept the shrinkage no longer collapses on slate 157365 (picks at +18% to +44% by contest, each
lineup its own number), so part of today's symptom goes with the cut alone.

## The swing estimate

The observation behind it: sorting lineups by the sum of their players' median projections has done well, and the sim
chases ceilings. Rather than add a median score beside the ROI, the sim's own rows are re-read: in each world a lineup is
paid as if it had scored `median + k x (its score - median)`, against the same field and payouts. `k` is the share of a
lineup's own swing that is believed. At 1 it is the sim's ROI; at 0 a contest is ranked by median score, but every lineup
still carries dollars per world, so the slate book can weigh contests against each other and spread across worlds.

## What past slates say

142 contests of 21 slates (2026-11-02 to 2026-11-27) with a final export, entries of ours and stored results. Each
stored candidate was scored on its real points against the real field; a book is the top N (our entry count) by the
ranking. The candidates are the stored 6,000 per contest, so every book is drawn from a pool already picked on raw ROI.

| Book | Real ROI | Points per lineup | vs raw (share of slate resamples ahead) | Cash | Top 10% | Top 1% |
|---|---|---|---|---|---|---|
| `pub_proj` | -12% | 272.7 | +10.6 (99%) | 42% | 19.5% | 1.6% |
| `our_proj` | -34% | 269.2 | +6.6 (92%) | 29% | 15.3% | 3.7% |
| `sim_median` | -31% | 268.3 | +6.1 (95%) | 33% | 18.7% | 2.5% |
| `swing_0` | -31% | 268.1 | +5.9 (94%) | 32% | 18.4% | 2.4% |
| `swing_0.25` | -30% | 267.7 | +5.6 (96%) | 32% | 16.5% | 2.5% |
| `swing_0.5` | -43% | 263.0 | +2.2 (81%) | 25% | 12.1% | 2.3% |
| `raw` (the sim's ROI) | -49% | 259.8 | | 23% | 9.9% | 1.8% |
| `swing_0.75` | -54% | 259.5 | -1.3 (16%) | 23% | 8.5% | 1.6% |
| `random` | -31% | 257.8 | -2.1 (14%) | 21% | 10.6% | 2.8% |

- The sim's raw ROI picks lineups that score 2 points more than random ones and lose more money than random ones.
- Believing a quarter of the swing or none adds about 6 real points a lineup over raw and nearly doubles the top-10%
  finishes (17 to 18% against 10%); the two cannot be told apart on these slates. Half the swing gives most of it back.
- The lineup's simulated upside alone (p90 minus median) is the worst ranking tried: 255.5 points, below random.
- In fields of 10,000 or more (60 contests) `swing_0.25` is 5.5 points over raw (94%), -37% against -58%; in smaller
  fields (82 contests) 9.6 points over raw (97%).
- The dollars are a few nights: no book's dollar gap is settled by 21 slates. The points and the finish rates are the read.
- The public's projection beats ours as a ranking (272.7 against 269.2 points), as the chooser replay of 2026-11-24
  found; that is the projection, not the chooser, and is not touched here.

A shrinkage toward what lineups of the same traits make in the sim (a regression of sim ROI on median, upside, cash rate
and the rate of 5x finishes) was tried first and dropped: the sim's own blend puts nearly all its weight on the rate of
big finishes, which is the ceiling chase itself (263.1 points with it, 266.0 without).

## Not done

- The slate book itself on past slates under each estimate, scored on real results (the table above is a top-N rule).
- Any of this on candidates that were not first cut to the best 6,000 by raw ROI: past slates hold nothing else. Slates
  simulated from 2026-11-28 on keep every candidate, so `roi_estimates.py` can be re-read on them in a few weeks.
- `shrunk` on a full pool against real results, for the same reason.
- NFL: the estimate is wired into its chooser (`--roi-estimate`), default unchanged, and not scored on NFL results. Its
  shrinkage does not collapse (tau 0.09 to 0.17 in the runs of 2026-11-26 and 11-27) but takes the top 20 candidates'
  mean ROI from +165% to +3,281% down to -6% to +43%.
- The sim's claim is still far above what happened under every estimate except `swing` near 0, which claims a loss.
