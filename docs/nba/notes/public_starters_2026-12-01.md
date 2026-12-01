# The public number of late fill-ins (2026-12-01)

**What happened on 2026-11-30 (slate 157449).** Denver ruled out Murray, Braun, Gordon and DeRozan at 17:00, an hour
before lock. Our minutes followed. The public side did not:

| Player | Salary | Public number | Field in our sim | Real ownership | Our exposure | Scored |
|---|---|---|---|---|---|---|
| Trevon Brazile | $3,000 | 8.2 | 0% | 49% | 8% | 27.25 |
| Ryan Nembhard | $3,200 | 16.0 (typed by hand; the replica said 4.8) | 1.8% | 38% | 57% | 23.75 |
| Cameron Johnson | $5,100 | 29.8 | 44% | 12% | 38% | 30.75 |

- Brazile had points, rebounds and threes posted and no assists market. `prop_sum` needed all three core markets, so
  he fell to the history ridge, which knows his past role alone.
- Nembhard had no props at all: the ridge again.
- Our own projection is drawn at `pub + 0.6 x (World - pub)`. The World had Brazile near 24.9; pulled toward 8.2 he
  showed 18.2, the worst of the cheap Denver starters, and the chooser took him 8 times in 95.

**The change** (`field/public_projection.py`, `projection/worlds.py`, `ingest._draw_games`; `nba_player.pub_source`):

1. *Partly priced*: points priced, rebounds or assists not: the missing one is his history's rate of it per point x the
   prop points, then the priced formula.
2. *Unpriced starter* (no points prop, in Rotowire's five): his public number is our own projection of him, the World's
   mean x 0.9, written whenever his team is projected.
3. Such a starter is not pulled toward the public number (it is his own); his level is the World's.

**Backtest** (`scripts/nba/backtest_field.py --since 2026-11-10`: 99 final contests on 19 slates, model field of 3,000;
runs `20261201-150003` before, `20261201-150838` history x 28 minutes, the two after it ours x 1.0 and x 0.9):

| | Ownership MAE | Top-20 MAE | Real top 10 found |
|---|---|---|---|
| before | 2.64 | 9.76 | 6.6 |
| partial + starters at history's rate x 28 minutes | 2.51 | 8.76 | 6.6 |
| partial + starters on ours x 1.0 | 2.39 | 8.56 | 7.0 |
| partial + starters on ours x 0.9 (applied) | 2.41 | 8.72 | 6.9 |

By where the number came from (player-contests; bias and MAE in points of ownership, before -> applied):

| Source | n | Bias | MAE |
|---|---|---|---|
| props | 6,136 | +1.10 -> +0.4 | 4.15 -> 3.82 |
| partial | 1,344 | -3.06 -> -0.3 | 3.64 -> 2.50 |
| starter | 280 | -1.77 -> +0.4 | 9.22 -> 7.16 |
| history | 9,095 | -0.23 -> -0.3 | 0.67 -> 0.68 |

The largest misses of the old rules that these two paths owned, slate means, real / before / ours x 1.0:
Buddy Hield 11-23 74 / 3 / 64; Isaiah Joe 11-24 55 / 3 / 69; Brazile 11-30 48 / 0 / 37; Goga Bitadze 11-29 48 / 4 / 57;
Kevin Huerter 11-12 46 / 13 / 47; Jaylon Tyson 11-14 59 / 10 / 74; Mario Hezonja 11-14 47 / 1 / 68; Meleek Thomas 11-14
43 / 6 / 43; Thomas Bryant 11-14 38 / 0 / 24; Nembhard 11-30 36 / 0 / 24. Top-20 MAE by slate fell on 13 of 19, most on
11-14 (20.5 -> 11.8), 11-30 (12.1 -> 7.1), 11-29 (13.1 -> 8.9), 11-23 (11.6 -> 7.8).

**What it costs.** The starter path trades missed chalk for false chalk. Before, 28 of 280 starter player-contests were
under by 20+ points of ownership and 19 over; at x 1.0, 3 under and 42 over; at x 0.9, 10 under and 27 over. The new
over-misses, real / ours x 1.0: Ousmane Dieng 11-13 2 / 53; Oso Ighodaro 11-10 4 / 50; Craig Porter 11-14 28 / 70; Noah
Clowney 11-14 6 / 39; Ryan Conwell 11-13 11 / 36; Max Strus 11-19 4 / 25. Four slates' top-20 MAE rose (11-10 night
17.2 -> 20.2, a slate with no props at all; 11-11 10.9 -> 11.3; 11-13 6.5 -> 6.8; 11-19 8.2 -> 9.6). Where our minutes for a fill-in are
wrong, the field is now wrong with us.

**Why not history alone.** History's rate x a flat 28 minutes for every unpriced starter made chalk of each $3,000
starter (Mike Conley 0.2% real -> 60%, Braden Smith 0.7 -> 66, Pete Nance 1.6 -> 67): bias +17.9 on the group. Over the
46 starters, real ownership followed our number (r 0.62) and not that one (0.24).

**The pull toward the public, by where the public number came from** (the rerun behind `scripts/nba/public_blend.py`,
27 slates since 10-28, 2,949 player-games, the public number as stored at the tip, so under the old rules; slope = how
far from the public number toward ours the scored points sat):

| Public number was | n | Slope | MAE ours alone | MAE pulled 0.6 |
|---|---|---|---|---|
| the props, in full | 1,741 | 0.34 | 8.23 | 8.17 |
| the ridge, player partly priced | 370 | 1.10 | 6.84 | 7.00 |
| the ridge, unpriced starter | 33 | 1.15 | 6.31 | 6.71 |
| the ridge, unpriced bench | 805 | 0.62 | 6.82 | 6.78 |

For the two groups this change moves, the old public number carried nothing (slope above 1): the pull toward it only
hurt. Against the partly priced players' new number the pull is neutral (slope 0.22, MAE 6.84 alone, 6.89 pulled), so
they stay pulled. For the unpriced bench the pull stands: where ours is 3+ above the ridge (104) ours alone runs 2.6
high and the pull takes the MAE from 7.40 to 6.89. So the exemption is the starters' alone.

**Open.**
- Still missed, not touched by this: players the books priced in full and the field under-owned (Kel'el Ware 11-11 55 /
  28, Luka Doncic 11-17 50 / 22, Scottie Barnes 11-23 42 / 11) and unpriced bench players who are not in the five
  (Tyrese Proctor 11-14 40 / 2, Isaiah Collier 11-10 52 / 3).
- 0.9 rests on 46 starters; refit when there are more.
- The backtest reads our number from the first tip record (lock), minutes after the capture the field is rebuilt from.
