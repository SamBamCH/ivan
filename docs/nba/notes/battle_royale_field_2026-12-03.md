# Battle Royale: the field rebuilt on the room's list (2026-12-03)

Measured on the slate of 2026-12-02 (draft group 157582: 120 players, 1,000 worlds, a 4,116-entry $20 contest)
and its three recorded drafts (95 picks by other drafters, 86 of them players of the pool). No DraftKings ADP
was on file for that night, so "the list" below is the order of our public number as it stood the morning
after: a stand-in. Nothing here is a backtest of the board's ranking.

## What was wrong with the first field

The other drafters were the classic ownership field's two groups (half of them with 45% noise on every
player), one view each.

| | the three real drafts | the first field (2,000 pods) |
|---|---|---|
| round 1 | Wembanyama, Jokic, Doncic, Gilgeous-Alexander the first four picks, all three times | seat 1 opens with Jokic in 35% of pods; 41 different openers |
| better players by the public number passed over, round 1 / round 2 (mean) | 1.1 / 2.2 | 3.6 / 6.8 |
| players two teams of the same seat share, against two of different seats | | 0.90 against 0.82 |
| players drafted in at least 99.5% of pods | | 10 (27 more in 50 to 99.5%, 46 in 5 to 50%) |

So the field had no convergence by seat and its ownership was spread far wider than a real contest's, where
most of the first 35 players are on one team in six.

## The list-based pick model

`P(take i) ~ list position ^ (-1 / tau)` among the players the seat can still take, fresh at every pick.

- **Fit**: tau 0.30 (0.28 to 0.34 within 2 log-likelihood units) on the 86 picks, -2.59 log-likelihood a pick.
  By third of the draft: 0.32, 0.28, 0.30, so one number serves the top of the draft and its end.
- **Convergence at 0.30**: seat 1 opens with the top of the list in 87% of pods (10 different openers), seat 2
  with the second in 62%; two teams of the same seat share 1.13 players against 0.75 for different seats.
- **Ownership**: 20 players in at least 99.5% of pods, 6 more above 90%, 11 in 50 to 90%, 44 in 5 to 50%. The
  edge of the draft, by place on the list: 30th 12.8% of teams, 36th 8.8%, 42nd 6.2%, 48th 4.4%, 55th 2.9%.
- **Exact copies stay rare**: 12,000 different teams of 12,000. The convergence is in the first rounds; the
  last three picks of a team are loose enough that two teams almost never match all seven.
- **Where it still misses**: better-listed players passed over, by round, real against model: 1.1 / 1.6,
  0.7 / 4.4, 6.3 / 6.3, 3.5 / 9.0, 9.9 / 9.7, 4.6 / 11.8, 7.6 / 12.6. The model is looser than the real
  drafters in rounds 2, 4, 6 and 7 by this count. Part of that is the stand-in list (the real room was sorted
  by ADP, which had Wembanyama ahead of Jokic all three times; our public number does not); the rest is what a
  fit against real lists will show. Every pick now writes its list into the draft's record for that.

## The payout

The first field paid a tier ending at rank r for beating the simulated team at rank r x 12,000 / 4,116 (first
place: the third best of 12,000). The rebuilt one treats the 12,000 as a sample: with a share p of it above, the
rank in the contest is 1 + Binomial(4,115, p), and the pay is the prize table over that rank. A random field
team is paid $16.99 by it against $17.01 of prizes an entry. A team that beats all 12,000 is first with chance
about 0.84, not 1.

## Seats (the question that started this)

`team_scores` against a brute-force seat assignment on 60 teams: equal to rounding. A third or fourth guard
sits at UTIL and counts; the sim does charge a guard-heavy build (draft 2, pick 13, holding Doncic and Brunson:
a third guard is the benched player in 28 to 30% of the worlds against 6% for a forward, and the seats cost the
finished team 3.0 points a night against 1.8), but that is about 1 point in 260, and the dollar gaps between the
best guard and the best forward at the recorded picks were -$5 to +$2 with two standard errors of $2 to $14.
Letting my later picks in the rollouts refuse a bench-only player while a counted seat was open moved a
candidate's value by under $1.25.

## Team dollars are higher on the new field

The same spot (draft 2, pick 13) values the best candidate's team at about $60 on the new field against $28 on
the first, on a $20 fee. The new field's teams follow a list and are weaker by our draws than teams that each
chased their own noisy view of the same public number; and my team is picked on our projection, which sits above
the public's for the players it likes (the chooser replay's inflation). Neither figure is a measured return.

## Not checked

The book column (log utility on the bankroll) against any outcome; the news split against a real contest;
whether DraftKings' public feed carries the ADP.
