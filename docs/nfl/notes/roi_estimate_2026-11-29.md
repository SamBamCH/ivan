# What the shrinkage does to a lineup's row, and an estimate that keeps the row's shape (2026-11-29)

Branch `roi-keep-shape`. Read on the sim of 2026-11-27 (DEN @ PIT showdown, 6 contests, 6,182 to 6,745 candidates x
2,000 worlds, Monte Carlo on the slate's shared draw), the only NFL slate whose sim rows are still on disk.

## What `shrunk` does

`chooser.shrink_rows` gives each lineup a trust, tau^2 / (tau^2 + se^2), from its row's own standard error, and blends
the whole row with the pool's row by it, cell by cell.

| Contest | Pool mean ROI | tau | Median trust | Trust of the top 20 by sim ROI | Their mean ROI, before -> after |
|---|---|---|---|---|---|
| $1M Black Friday | +41% | 0.09 | 0.82 | 0.00 | +3,281% -> +42% |
| $200K Play-Action | +8% | 0.12 | 0.72 | 0.00 | +1,772% -> +9% |
| $60K mini-MAX | 0% | 0.15 | 0.85 | 0.00 | +1,616% -> +1% |
| $40K First Down | -14% | 0.16 | 0.83 | 0.01 | +819% -> -10% |
| $7.5K Quarter Jukebox | -21% | 0.17 | 0.88 | 0.01 | +588% -> -14% |
| $3K Dime Package | -18% | 0.16 | 0.87 | 0.01 | +737% -> -13% |

- **A lineup's mean and its noise are nearly one quantity** (correlation +0.86 to +0.93): both come from a few big
  finishes. So the lineups the sim rates highest are the ones given no trust.
- **A row with no trust becomes the pool's row**, which is paid a little in every world. The top 20 by sim ROI go from
  losing the whole fee in 76 to 80% of worlds to none, their swing from 68 to 547 ROI units to about 1. The book's log
  utility reads them as the safest lineups on the slate.
- **Where the pool's plain mean is positive they outrank the lineups it trusts.** In the $1M contest the top 20 by the
  shrunk mean had a trust of 0.02 and sat at the 50th percentile of the pool by median simulated score.
- **Two centres**: tau is measured around the precision-weighted mean (-57% to -77%, where the rarely paid lineups are),
  the rows are pulled toward the plain mean (-21% to +41%).
- Fine: no row has zero variance, and the rows are uncorrelated on average (0.000), as the method assumes.

In the live book of that slate it shows: the picks were claimed at +23% on the shrunk rows while the same picks' own
rows, on the half of the worlds they were not chosen on, averaged +441% (+1,246% in the $1M contest). The book had
bought the noisy lineups.

## `scaled`

`chooser.scale_rows`: the same trust, applied to the mean alone. Each row's payouts are multiplied by one factor so its
mean ROI lands at centre + trust x (its mean - centre); it loses the fee in the worlds it lost. Two choices made on the
way:

- **The centre is the median of the candidates' mean ROIs.** The plain mean is carried by the rows with a first place
  in the sample (a row with no trust then lands above the trusted ones, as above); the precision-weighted mean sits
  with the rarely paid rows, and on a made-up pool of known long-run ROI it ranked the middle of the pool over the top
  (top 20 at -0.25 true ROI of a possible +2.45, 300 worlds; +2.40 with the plain centre, +1.03 with the median, and
  +2.40 with the median at 1,000 worlds).
- **The se is floored at its 10th percentile.** One row never paid in the sample has no variance there and, unfloored,
  outweighed the rest of the pool (the centre went to -100%).

On the 11-27 rows its top 20 are at the 100th percentile of the pool by median simulated score in every contest, cash
rate 38 to 47%. Its ROI numbers are for ranking: a lineup the sim cannot tell from the typical one is given the typical
ROI, and the $1M contest's best 20 are claimed at -35%.

## The slate book on 2026-11-27 under each estimate, on what really happened

`scripts/nfl/compare_choosers.py --config slate --config slate:roi_estimate=scaled --config slate:roi_estimate=raw
--config slate:roi_estimate=swing`: the same 233 entries and $222 of fees, the same candidates and worlds, settled
against the real fields (bankroll read from the results on 2026-11-29).

| Estimate | Real ROI | Entries cashed | In the field's top 10% | Real points per lineup | Claimed ROI | The sim's own ROI for the picks | Picks' median-score percentile |
|---|---|---|---|---|---|---|---|
| `swing` 0.25 | -44% | 30% | 6.9% | 50.0 | +6,376% | +8% | 99 |
| `scaled` | -68% | 22% | 6.0% | 49.7 | -2% | +15% | 94 |
| `raw` | -70% | 12% | 4.3% | 45.0 | +565% | +565% | 47 |
| `shrunk` (what was live) | -83% | 14% | 3.9% | 47.4 | +17% | +61% | 81 |

- One slate, and every book lost: this says which way each estimate leans, not what it earns.
- `scaled` scored more real points than `shrunk` in five contests of six (the $1M, three entries, the other way) and
  2.2 points a lineup more overall.
- `raw` entered lineups at the 17th to 21st percentile of median score in the two largest contests: the ceiling chase
  with nothing in its way.
- `swing` had the best night and is not usable here as it stands: its claim is +11,955% for the book. On a one-game
  slate a lineup's swing is the game's, so holding a lineup near its median pays it first place in every low-scoring
  world. Its ranking comes out as median score; its dollars mean nothing, so the book's spread across contests and
  worlds is not being weighed.

## NBA: the slate book on past slates (the item left open on 2026-11-28)

`ivan.core.slate_book.choose_book` on the stored rows of 21 slates (2026-11-02 to 11-27; the best 6,000 candidates by
raw ROI per contest, 1,000 worlds, bankroll $1,700, no cross-fit), 3,662 entries and $2,477 of fees, on real results:

| Estimate | Real ROI | Points per lineup | Cash | Top 10% | Top 1% | Net ahead of raw (share of slate resamples) |
|---|---|---|---|---|---|---|
| `swing` 0.25 | -34% | 267.4 | 31% | 15.8% | 2.5% | 90% |
| `raw` | -46% | 261.9 | 26% | 11.0% | 1.5% | |
| `shrunk` | -48% | 261.6 | 24% | 10.6% | 2.0% | 30% |

`scaled` cannot be read on those slates: on a pool already cut to the best 6,000 by raw ROI the spread of the means is
under their noise in 72% of contests, where it has nothing to rank on. Slate 157365 (2026-11-28) keeps every candidate
and had no final export yet.

## What changed

- `roi_estimate: scaled` (`--roi-estimate scaled`, both sports). The NFL desk's Choose and Slate book run it
  (`web.nfl.pipeline.DESK_ROI_ESTIMATE`; the Slate book's keep-shape box cleared = `shrunk`). `choose.py` from a
  terminal and the NBA config still default to `shrunk`.
- `compare_choosers.py` takes named settings (`slate:roi_estimate=scaled`).

## Not done

- More than one NFL slate: replays were purged by retention, so a wider read needs slates replayed or a few weeks of
  live ones.
- `scaled` on NBA results on a full pool.
- A `swing` whose reference is the world and not the lineup's own median, for one-game slates.
- The trust still comes from the row's own draws, so a lineup's luck in the sample and its noise are judged together.
