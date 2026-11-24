# Ways of choosing, scored in the real contests (2026-11-24)

The question: are our NBA entries too contrarian, and would the top of the pool by projection have done better.
Measured with `scripts/nba/compare_choosers.py` (`ivan.sports.nba.backtest.choosers`, described in
[../validation-and-backtests.md](../validation-and-backtests.md)) on every held slate with a stored candidate pool:
19 slates, 2026-11-02 to 2026-11-23, 139 contests, 3,492 entries, $2,382 in fees. Each book takes our entries' places
in the final standings export and everyone is ranked and paid again. Nothing was changed in the live path.

## The books

| Book | Entries | Net | ROI | Cash rate | Real points a lineup | Projection | Real ownership (sum) | In the field's top 1% | top 10% |
|---|---|---|---|---|---|---|---|---|---|
| entered (late swaps included) | 3,492 | -$1,305.32 | -55% | 17.2% | 252.3 | 272.8 | 182 | 0.6% | 6.8% |
| chosen (the chooser's picks before lock) | 3,196 | -$1,144.39 on $2,122 | -54% | 18.1% | 249.8 | 277.8 | 190 | 0.8% | 7.4% |
| pool_random | 3,492 | -$948.07 | -40% | 18.6% | 253.4 | 273.9 | 185 | 0.7% | 7.6% |
| top_proj (ours, when the chooser ran) | 3,492 | -$876.72 | -37% | 24.1% | 260.7 | 289.4 | 246 | 1.0% | 10.5% |
| top_proj_cap (60% a player) | 3,270 | -$799.00 on $2,257.70 | -35% | 23.5% | 257.5 | 284.5 | 220 | 1.1% | 10.7% |
| top_proj_tip (ours, at the first tip) | 3,492 | -$500.32 | -21% | 29.8% | 265.5 | 288.2 | 249 | 1.1% | 14.9% |
| top_pub (the public projection, at the first tip) | 3,492 | +$176.95 | +7% | 34.9% | 267.2 | 282.3 | 256 | 1.8% | 17.5% |

The chooser claimed +580% (fee-weighted) for its picks. `chosen` covers 18 of the 19 slates (156054 has no picks file).
`top_proj_cap` came back short on some contests: the pool could not fill N lineups under the cap.
Names and points lined up for 100% of the field's entries in every contest, and the `entered` row gives the ledger's
net contest by contest on the slate checked by hand (156338: -$65.50).

## Book against book

Over the contests both have, slates resampled 10,000 times; the bracket is the 5th to 95th percentile of the gap.

| Book | Against | Net gap | Ahead in | Points a lineup | Ahead in |
|---|---|---|---|---|---|
| entered | chosen | -$67 [-355 .. +145] | 36% | +2.7 [-2.6 .. +10.2] | 67% |
| pool_random | chosen | +$252 [-362 .. +795] | 76% | +2.8 [-3.9 .. +10.9] | 71% |
| top_proj | chosen | +$384 [-111 .. +879] | 90% | +11.4 [+4.8 .. +18.5] | 100% |
| top_proj_cap | chosen | +$422 [-96 .. +930] | 91% | +8.7 [+2.7 .. +15.2] | 99% |
| top_proj_tip | chosen | +$760 [+51 .. +1,562] | 96% | +16.6 [+4.9 .. +31.2] | 100% |
| top_pub | chosen | +$1,420 [+194 .. +2,863] | 98% | +18.7 [+5.9 .. +34.2] | 100% |
| top_pub | top_proj_tip | +$677 [-408 .. +1,840] | 84% | +1.8 [-2.4 .. +6.1] | 75% |

## What it says

1. The chooser's picks scored no better than lineups taken at random from the pool it chose from (2.8 points a lineup
   worse, not separable from zero), against a claim of +580%. Over these slates the simulated ROI carried no
   information about which lineups of the pool were good.
2. The top of the pool by our projection scored 11.4 points a lineup more than the chooser's picks, ahead in every
   resample. The picks sat 11.6 projected points under the top of the pool (277.8 against 289.4) and gave nearly all of
   it back in real points.
3. The same rule on our projection at the first tip scored 4.8 points more again (265.5 against 260.7): the late news
   between the chooser's run and lock. Our entries get part of that through the late swap; a book chosen once before
   lock does not.
4. At the same moment, the public projection's top scored 1.8 points a lineup more than ours [-2.4 .. +6.1]: not
   separable. The projection we have built is not shown to rank lineups better than the public one.
5. By contest size (rows by our entries in the contest):

   | Contests | Fees | entered | chosen | top_proj | top_proj_tip | top_pub | pool_random |
   |---|---|---|---|---|---|---|---|
   | under 20 entries of ours | $417 | -33% | -22% | +36% | +83% | +116% | -56% |
   | 20 or more | $1,965 | -59% | -61% | -52% | -43% | -16% | -36% |

   In the single-entry and small contests the projection books made money. In the large-field contests every book
   lost: 20 to 150 near-identical lineups from the top of one projection are not the answer there either.
6. By the method recorded with the picks: `slate` -65% on $1,869 of fees (104 contests), `greedy` +31% on $253 (24
   contests, the early slates). Too few greedy contests to read.

## What it does not say

- Dollars on 19 slates turn on two or three nights (156199 and 156184 are most of `top_pub`'s lead). The points gaps
  are the evidence; the dollar columns are context.
- The books other than `entered` are not late-swapped. A player ruled out after the chooser ran scores what he scored.
- The pool is the one our generator made. A projection book from a pool generated for it (no 0.25 randomness, more
  lineups near the top) is not tested here.
- Nothing here says why the simulated ROI is uninformative. The tail audit of the same day
  ([tail_audit_2026-11-24.md](tail_audit_2026-11-24.md)) looks at the draw.
