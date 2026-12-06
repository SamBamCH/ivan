# NFL Battle Royale: the draft board

DraftKings Battle Royale is a live snake draft: a lobby of a few teams, each drafting a roster from one slate
with no salary cap; the drafted teams of every lobby then play one large tournament. The board ranks the
players still available, during the draft, by what my finished team would be worth in that tournament. It is
the NBA board ([../nba/battle-royale.md](../nba/battle-royale.md): how a pick is valued, the pick model, the
field, the book, the coverage columns) on an NFL pool: one engine, two pools.

Code: `src/ivan/core/draft.py` (the numerics), `src/ivan/core/drafts/` (the board: records, the room's list,
contests, the fit, the state, the terminal commands; no sport), `src/ivan/sports/nfl/draft/` (`pool.py` the
pool, `contests.py` the DraftKings contests, `room.py` the NFL's `Room` and `BOARD`), the Draft view
`src/ivan/web/nfl/draft.py` on the shared `src/ivan/web/drafts.py`
([../web/nfl-app.md](../web/nfl-app.md#draft-viewdraft)), the same from a terminal `scripts/nfl/draft.py`.
Tests: `tests/nfl/test_nfl_draft.py`, `tests/core/test_draft.py`.

**Nothing here is backtested against a result.** One NFL draft is on file (2026-12-05), too few picks to fit
the pick model, which runs on its default (`tau` 0.3). The board's order was measured inside the sim on that
slate ([notes/draft_board_order_2026-12-05.md](notes/draft_board_order_2026-12-05.md)): the values are read off
the even prize table with my later picks down the values' own order, because the values off the contest's own
table were mostly noise at 1,000 worlds and asked for players rounds before the room would take them.

**The table is in the room's order** (the **ADP** column; `battle_royale.rank_by` "list"), with the values
beside each player and the highest book $ highlighted: the user picks by eye, leaving a player the values
like for a later turn when his ADP is rounds away (in a three-team draft most of the value is in that wait).
A dashed line in the table marks each of my next two turns (the rows above it are gone by then, straight down
the list). Only the next `candidates` (24) in ADP order carry dollars; a draft's **Sims** line raises that for the draft
([../nba/battle-royale.md](../nba/battle-royale.md), What the board computes, 5 and 6). The **win** and **with
mine** columns (7 there) show whether a pick helps the team finish where the money is and whether his ceiling
comes with my team's.

## The format, and what is confirmed

| Fact | Value | Source |
|---|---|---|
| roster | 7 picks: QB, RB, 2 WR, TE, FLEX, 1 bench (`config/nfl.json` `battle_royale.seats`) | DraftKings' NFL Battle Royale rules (effective 2026-11-30), read off the contest's Rules & Scoring 2026-12-05 |
| scoring | the highest scorers at each position start; the one left over is the bench and does not count (the best legal 6 of the 7, world by world) | the same rules |
| eligibility | FLEX = RB, WR, TE; the bench takes any of QB, RB, WR, TE | the same rules |
| positions | the draft room's own for a player where a rankings csv has given one (below), else the slate's | the rankings csv of 2026-12-05 gave 544 players one of QB, RB, WR, TE: the slate's positions |
| two teams | a lineup holds players of at least two NFL teams. **Not enforced by the board** (seven players of one team is not a draft the pick model or the board makes) | the same rules |
| pick clock | 30 seconds | the same rules |
| lobby | set per draft (the **teams** box, `--teams N`); 6 when nothing is given (`battle_royale.lobby_size`) | **not confirmed**: the rules leave it to the contest's details page |
| player pool | the working slate's players (below). Whether the draft's games are one classic slate's is not confirmed | |
| contests | by DraftKings contest id, or typed by hand: on 2026-12-05 the public lobby feed held 264 NFL Snake contests, none named Battle Royale | the lobby, 2026-12-05 |
| points | DraftKings classic offense points (the 300 / 100 / 100 yard bonuses included), as the slate's projection has them; no kicker, no defense | the same rules |
| field | every pod's teams in one tournament, paid by rank in it; nothing is paid within a pod. A drafter on auto-draft takes the highest left on his own rankings, else DraftKings' | the same rules |

The board warns when a team recorded off DraftKings does not fit the configured seats: that is the sign the
seats are wrong. A kicker or a defense is in the pool only when a seat takes one.

## The pool (`draft/pool.py`)

The NFL database holds one slate at a time (the working tables). The pool is that slate's players:

- **Our number and the worlds**: one correlated draw of the whole slate by the contest sim's own sampler
  (`correlated_samples.generate_correlated_samples_gaussian`: every game's correlations, defenses from the
  opponent's drawn score), `battle_royale.worlds` (1000) worlds. `ours` is the mean of a player's draws.
- **Kept per slate**: the draw is written to `data/nfl/drafts/<slate>/pool.npz` with a stamp of what it was
  drawn from (every player's row, the game lines on file, the number of worlds). The board reads the file;
  it draws again only when the stamp no longer matches (an ingest or an odds refresh moved a projection).
  The first board after an ingest takes about four seconds on an 11-game slate, the rest milliseconds.
  Once the working tables hold another slate, the file is the pool of this slate's drafts as it was left:
  the past board, the exposure and the pick model's fit read it.
- **Who is in it**: the best `battle_royale.pool_size` (140) players by the higher of our mean and the public
  number (never fewer than 1.5 players a pick of the draft), and under them enough of each seat's positions for a whole lobby (1.5 a seat a team). Not in it:
  a showdown's captain rows, a position no seat takes, a player projected under half a point, a player
  ruled out (O, IR, ...) unless the room's list still has him (then he is kept at zero: earlier pods hold him).
- **The public number**: what his salary says he scores, a straight line of our mean on salary within his
  position over the slate. It stands in for the room's order until the ADP list is on file, and is the
  `pub` column. It is our own projection smoothed by salary, not an outside projection: `gap` (ours minus
  pub) says where we differ from the salary, not from the public.
- **The room's list**: DraftKings' ADP, uploaded or pasted on the Draft view or `draft.py adp FILE`, kept in
  `data/nfl/drafts/<slate>/draft_list.json`. The csv's position column is the room's position for each player:
  kept with the list (`positions`) and in `data/nfl/draft_positions.json` across slates (the newest reading
  wins), and a player it names is seated by it: the seat of that name, and every seat that takes it as a
  slate position (`DraftSpec.room_mask`: a WR sits at WR, FLEX and the bench). The salary line of the
  public number stays within his slate position. Position and team tokens on a pasted line are dropped from the
  name. Until it is on file the board says so: the other drafters are simulated off the salary line.

Limits to know:

- **No scratches in the worlds.** A questionable player is drawn as playing in every world; the board lists
  the questionable players near the top of the list. There is no `plays` column (the NBA's play % has no
  NFL counterpart yet).
- **Draws can be negative**: the sampler's distributions are Normal. It is the sim's draw as it is.
- **One slate.** A draft over games of two slates (Sunday main and the night game) needs a slate that holds
  them all ingested as the working slate; `draft.py games ID KEYS` then narrows a draft to its own games.

## A draft, its contest, its field

As for the NBA ([../nba/battle-royale.md](../nba/battle-royale.md)): every draft belongs to a contest (its
size, fee and payouts; kept in `data/nfl/draft_contests.json` for the picker; the server's picker also lists the
laptop's, `data/nfl/draft_contests.published.json`, which its Refresh from laptop brings), the other drafters pick off
the room's list with looseness `tau`, the contest's field is pods drafted the same way
(`battle_royale.field_lobbies`), a candidate is valued by finishing my team `battle_royale.rollouts` times
and paying it against that field in the same worlds. The columns (team $, book $, new $, covered, cash,
top 1%, gone before / after) and the news split (`draft.py news ID --before S --move PLAYER=POSITION`) are
the same functions. `tau` is read from `data/nfl/models/draft_pick.json` once `draft.py fit` has written it
(it needs 40 picks of other drafters on file), else `battle_royale.tau`.

Records: `data/nfl/drafts/<slate>/<n>.json`, one per draft (my seat, the contest, every pick in order, its
games, its news, the list it was made from).

## Commands (`scripts/nfl/draft.py`)

The commands are `ivan.core.drafts.cli`'s, the same as `scripts/nba/draft.py` (which adds `night`):

```bash
python scripts/nfl/draft.py pool                              # the slate's pool: players by position, when its worlds were drawn
python scripts/nfl/draft.py contests [--fetch]                # the Battle Royale contests on file (--fetch reads the lobby)
python scripts/nfl/draft.py new --seat 3 --contest 187654321  # start a draft from seat 3 in that DraftKings contest
python scripts/nfl/draft.py new --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300, 6-20:60" [--teams 4]
python scripts/nfl/draft.py saved [--forget KEY]              # the contests kept from earlier drafts
python scripts/nfl/draft.py pick 2 "gibbs" [--at 9] [--outside]
python scripts/nfl/draft.py undo 2
python scripts/nfl/draft.py board 2 [--rows 25]
python scripts/nfl/draft.py list | exposure | delete 2
python scripts/nfl/draft.py adp DkPreDraftRankings.csv        # the room's list ("-": stdin; --clear)
python scripts/nfl/draft.py games 2 ATL-DET BUF-NE            # draft 2 is over these games only (--show lists them)
python scripts/nfl/draft.py news 2 --before 0.6 --move "burrow=out"
python scripts/nfl/draft.py values 2 off    # record picks only, nothing computed; `values 2 on` when I want the values
python scripts/nfl/draft.py values 2 off --ahead 2   # the same, but valued from two picks before mine
python scripts/nfl/draft.py sims 2 --candidates 60 --rollouts 48   # this draft's board values 60 players a pick (--reset: the config's)
python scripts/nfl/draft.py sim --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300"   # a mock draft; nothing is written
python scripts/nfl/draft.py fit [--dry]                       # tau from the recorded drafts
```

Every command takes `--slate KEY` (default: the working slate).

## Not built

A scratch chance in the worlds, an outside public projection, a pool over more than one slate, reading the
picks or the ADP off DraftKings, a backtest of the ranking. Best ball: the engine's format, pool and contest
are not tied to one slate's draft (`ivan.core.drafts.room.Room` is what a best ball board would implement,
with a season's worlds for the pool); nothing of it exists yet.
