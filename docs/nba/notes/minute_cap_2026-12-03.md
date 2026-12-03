# A ceiling on a man's regulation minutes (2026-12-03)

**Why.** The stint draw has no ceiling: a man the draw keeps on the floor stays there. On 2026-12-02's nine games (1,000
worlds) a 33-minute man was drawn at 58.7 minutes, and in regulation worlds 2.66% of player-worlds were over 40 minutes,
1.42% over 42 and 0.63% over 44.

**What players really do** (`scripts/nba/minute_cap.py`; box scores since 2025-10-01, games played, 16,457 regulation
player-games; minutes over the mean of his last ten played games, which is a noisier yardstick than a projection that
knows who is out, so these are upper bounds):

| usual minutes | games | sd | p95 over | p99 over | p99.9 over | most over | over 8 | over 10 | most minutes |
|---|---|---|---|---|---|---|---|---|---|
| 8-16 | 3,427 | 7.33 | 13.9 | 18.6 | 24.5 | 28.1 | 16.8% | 11.9% | 40.6 |
| 16-24 | 4,629 | 6.95 | 10.9 | 16.3 | 20.0 | 22.7 | 10.7% | 6.3% | 44.7 |
| 24-30 | 4,065 | 5.88 | 8.4 | 11.1 | 14.4 | 18.5 | 6.1% | 1.9% | 44.0 |
| 30-34 | 2,809 | 5.29 | 6.5 | 8.9 | 10.6 | 10.9 | 2.0% | 0.2% | 43.6 |
| 34+ | 1,525 | 4.96 | 4.5 | 6.1 | 9.0 | 9.4 | 0.4% | 0.0% | 46.8 |

Over 40 / 42 / 44 / 46 minutes in regulation: 0.74% / 0.16% / 0.03% / 0.01% of player-games. 5.2% of team-games go to
overtime; with them the shares are 1.51% / 0.66% / 0.28% / 0.12% and the most minutes 52.3.

**The ceiling** (`gamesim.stints.minute_caps`, config `gamesim.minute_cap`). Each man's ceiling is the minutes he is
steered to plus the headroom of his band (the p99.9 column: 24, 20, 15, 10.5, 9), 44 at most, never less than 3 over
his pin, 48 the game. At his ceiling he comes off and stays off, his place drawn from the bench as for a man fouled
out; the tilts are calibrated with the ceiling in place. Overtime is played on top, as before.

On 2026-12-02's slate, regulation worlds: over 44 minutes 0.63% -> 0.28%, over 46 0.16% -> 0.02%; over 40 unchanged
(2.66% -> 2.72%). A 34+ man's most minutes over his mean 10.8 -> 9.6, his 99th percentile 9.1 -> 7.8 over.

**Gate** (`scripts/nba/tail_audit.py --since 2026-11-01 --worlds 500 --minute-cap off | on`; 40 slates 2026-11-02 to
2026-12-02, 4,914 player-games; one slate without a tip record and one unreadable copy left out). Drawn | real:

| starters planned 30+ (941) | no ceiling | ceiling | tighter (p99 rows, 42) | real |
|---|---|---|---|---|
| minutes p90 | 39.7 | 39.7 | 39.7 | 38.0 |
| minutes p99 | 45.3 | 44.0 | 43.3 | 42.0 |
| most minutes (overtime included) | 60.0 | 56.3 | 57.0 | 48.0 |
| real over the drawn p90 (10% when right) | 7.2% | 7.1% | 7.1% | |
| real over the drawn p99 (1% when right) | 0.7% | 0.5% | 1.4% | |
| nights 8+ minutes over the plan | 4.3% | 4.1% | 3.0% | 1.3% |
| worlds over his own record minutes | 8.1% | 7.9% | 7.2% | 3.5% |
| fantasy points p99 | 72.8 | 72.6 | 72.0 | 72.0 |
| most fantasy points | 131.8 | 123.1 | 122.2 | 94.5 |

Starters planned 22-30 (806): minutes p99 39.7 / 39.7 / 39.0 against 39.9 real, real over the drawn p99 1.2% / 1.6% /
1.9%; fantasy points p99 57.7 in all three against 56.0. Bench 12-22 (1,196): unchanged in all three (minutes p99
32.7 against 31.9; most minutes 50.3 / 47.7 / 47.0 against 35.3). The fantasy-point rows (real over p90, over p99,
under p10) move by less than half a point in every band.

**Reading.** The ceiling removes nights that have not happened and leaves every band's middle and its fantasy points
where they were; no row gets worse. It does not fix the larger gap: a 30+ starter's drawn 90th percentile is 1.7
minutes over the real one, he goes 8 over his plan three times as often as he really does and beats his own record
minutes twice as often. That is the shape of the stint draw's upper half (too symmetric: real minutes fall short far more
often than they run long), not its extreme, and a hard ceiling tight enough to move it (the tighter column) starts to
cut real nights of the 22-30 starters. Left for a change to the draw itself.

**Setting.** `gamesim.minute_cap` true (the p99.9 table). The tighter table was measured and not applied.
