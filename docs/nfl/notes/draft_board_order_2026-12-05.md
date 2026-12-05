# The draft board's order: what to rank by (2026-12-05)

Question (the user, after the NFL Battle Royale draft of 2026-12-05, slate 157298, seat 6 of 6, $20,
11,800 entries, $50,000 to first): the board is ordered by book $ and "sometimes we end up trying to draft a
player before we need to". At my picks 7, 18 and 19 the board's first rows held Joe Milton III (35th on the
room's list, 4% to be gone by my next turn).

## Two causes

1. **My later picks in a rollout went by our mean.** A candidate is valued by taking him now and rolling the
   draft forward. A player the board liked for more than his mean (rarely drafted, so alone on my team when
   he hits) was never taken by "the best mean left" at my later picks, so the only rollouts with him on my
   team were the ones that took him now. The board could not see that he would still be there.
2. **Team $ off the contest's prize table is mostly noise at 1,000 worlds.** A quarter of the prizes is first
   place of 11,800. The candidates' values at three of my picks, on the board's 1,000 worlds (A) and on two
   independent sets of 10,000 worlds drawn for this note (B, B2), correlated across the candidates:

   | pick | real-table $, A with B | real-table $, B with B2 | top-1% chance, A with B | top-1% chance, B with B2 |
   |---|---|---|---|---|
   | 7 | 0.84 | 0.88 | 0.93 | 0.99 |
   | 19 | 0.29 | 0.84 | 0.80 | 0.97 |
   | 31 | 0.77 | 0.80 | 0.94 | 0.99 |

   Two standard errors of a gap between two candidates were $20 to $90 on team values of $30 to $90. Even at
   10,000 worlds one candidate's dollars moved $5 to $20 between the two sets.

## The test

Mock drafts on this slate's pool: the five other seats draft by the pick model (tau 0.3, the same noise for
their pick k whatever I did), my seat takes the first row of an order computed on the board's 1,000 worlds.
42 drafts an order, my seat cycling 1 to 6. The finished teams were then valued on 20,000 other worlds
(drawn with another seed by the same sampler, read-only) against a field of 4,800 teams drafted in those
worlds, off the contest's real prize table. So the order is chosen on one set of worlds and paid on another.

| my seat takes the first row by | later picks in the rollouts | team $ | ± se | against the old order (paired) | top 1% | first | cash |
|---|---|---|---|---|---|---|---|
| real-table $ (the board before this) | our mean, any seat | 91.98 | 8.97 | | 4.24% | 0.081% | 40.6% |
| real-table $ | our mean, starters before the bench | 86.08 | 8.24 | -5.90 ± 7.96 | 4.16% | 0.074% | 40.5% |
| book $ on the real table ($5,000 bankroll) | our mean, starters first | 83.73 | 9.11 | -8.25 ± 7.49 | 4.00% | 0.073% | 39.5% |
| real-table $ | the board's order | 106.14 | 11.54 | +14.16 ± 9.16 | 4.83% | 0.096% | 42.9% |
| finished team's mean points | our mean, starters first | 104.96 | 7.15 | +12.98 ± 7.45 | 5.57% | 0.088% | 50.9% |
| top-1% chance | our mean, starters first | 134.20 | 11.15 | +42.22 ± 8.93 | 5.85% | 0.125% | 47.0% |
| even-table $ (top 1% share) | our mean, starters first | 133.31 | 11.52 | +41.33 ± 9.54 | 5.87% | 0.123% | 47.6% |
| top-1% chance | the board's order | 158.30 | 13.11 | +66.32 ± 10.76 | 6.99% | 0.148% | 51.9% |
| **even-table $ (top 1% share)** | **the board's order** | 162.80 | 14.12 | +70.82 ± 10.89 | 7.01% | 0.154% | 52.2% |
| **book $ on the even table ($5,000 bankroll)** | **the board's order** | 164.39 | 13.98 | +72.41 ± 10.81 | 7.02% | 0.156% | 51.9% |
| even-table $, top 0.25% share | the board's order | 145.76 | 14.20 | +53.78 ± 10.69 | 6.27% | 0.137% | 49.9% |
| even-table $, top 3% share | the board's order | 152.60 | 12.57 | +60.62 ± 11.07 | 6.95% | 0.141% | 53.4% |
| our mean, starters before the bench (no board) | | 69.29 | 5.54 | -22.69 ± 6.82 | 4.09% | 0.053% | 43.9% |
| the pick model (a drafter of the field) | | 16.72 | 2.01 | -75.26 ± 8.82 | 1.04% | 0.008% | 24.8% |

The field's drafter is paid $16.72, the prize pool per entry ($16.95): the scale is right. The dollars of our
orders are far above the fee because our projection sits above the room's list for the players we take and
the worlds are drawn from our projection: read the rows against each other, not as a return.

## What was built

- The board is ordered off the **even table** (`core.draft.even_tiers`: the top 1% of places share their
  prizes) and my later picks in the rollouts go down the board's own order, a starting seat before the bench
  (`core.draft.rank_candidates`, `my_order`). Book $ and new $ are read off the even table too.
- The same day the user asked for the table in the room's order instead (`rank_by` "list", the column named
  ADP), the values read across and the highest book $ only highlighted: "I don't need to just choose the top
  row, I'm actively managing this while drafting".
- The share of the top that is pooled is 1% (`core.draft.TOP_SHARE`, also the "top 1%" column): 0.25% and 3%
  were within the noise of it.
- On the recorded draft the new board's first row was Josh Allen / Justin Jefferson at my pick 6, Jefferson
  at 7 and Tony Pollard at 18 (the user took Chase, Jefferson, Pollard); two standard errors of a gap are $3
  to $8 where they were $20 to $90.

- Later the same day the candidates became the next 24 of the room's list that my roster can seat (they were
  the best 24 by our mean plus 6 off the list, mostly quarterbacks: the user reads the table in ADP order and
  half its first 40 rows had no value). The same 42 mock drafts off the highest book $ with those candidates:
  $151.63 ± 10.52 a team, top 1% 7.18%, cash 53.8%, against $164.39 ± 13.98, 7.02% and 51.9% with the
  candidates by our mean: no difference these drafts can tell.

## Does the even table hide the win? (the same day)

The user's worry: paying every top-1% place alike could overvalue players who lift the cash rate without
making the team able to win. On this contest the even table credits $920 for any top-1% place, where places
1 to 12 really average $8,250 (half the prize pool) and places 13 to 118 average $90.

Test: the same mock drafts (42 an arm, my seat takes the highest book $, candidates the next 24 of the list),
the board valuing on a sharper table and on more worlds; the finished teams paid off the real table on 24,000
held-out worlds (a new draw of 32,000, seed 778; the board's worlds are its first 4,000 or 8,000).

| the board's worlds x rollouts | the table the board values on | real $ | ± se | against the first row (paired) | first | top 0.1% | top 1% | cash |
|---|---|---|---|---|---|---|---|---|
| 1,000 x 48 (the board) | top 1% share | 157.13 | 11.26 | | 0.146% | 1.30% | 7.21% | 54.1% |
| 4,000 x 12 | top 1% share | 164.33 | 12.19 | +7.20 ± 7.95 | 0.154% | 1.37% | 7.34% | 53.7% |
| 4,000 x 12 | two bands: top 0.1%, then to 1% | 146.70 | 11.41 | -10.44 ± 7.60 | 0.136% | 1.22% | 6.73% | 51.9% |
| 4,000 x 12 | the real table | 139.85 | 9.86 | -17.28 ± 7.78 | 0.129% | 1.16% | 6.46% | 50.5% |
| 8,000 x 12 | two bands | 152.93 | 9.73 | -4.20 ± 8.82 | 0.142% | 1.28% | 6.90% | 52.2% |
| 8,000 x 12 | the real table | 146.18 | 10.05 | -10.95 ± 8.97 | 0.135% | 1.21% | 6.66% | 51.2% |

The sharper the table, the fewer wins: the teams drafted off the top-1% table finish first and in the top
0.1% at least as often as any other arm's, with four or eight times the worlds too. A team's rate of reaching
the top 1% is the best guide to its winning that these worlds give; what a sharper table adds is mostly the
noise of the few worlds a team wins in. Four times the worlds at a quarter of the rollouts was no different
from the board as it is (+$7 ± 8).

Kept: the top-1% table (`core.draft.EVEN_BANDS`), 1,000 worlds, 48 rollouts. `even_tiers` takes bands, so the
test can be repeated. Added to the table instead, for the user to read the shape: **win** (the finished
team's chance of the top 0.1%) beside cash and top 1%, and **with mine** (what the players I hold score on a
player's big nights over what they score on all nights).

## Limits

One slate, one contest size, 42 drafts an order. The test is inside the sim: its worlds, its field, its pick
model. It says which order makes the most of what the sim believes, not that the sim is right. The engine is
shared with the NBA board, which now orders the same way and was not measured.

Not kept in the repository: the harness (a private copy of `data/nfl/drafts/157298`, the pool's file read
without the database, 20,000 worlds from `generate_correlated_samples_gaussian` with seed 777 on a read-only
connection).
