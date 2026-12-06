# Battle Royale: the draft board

DraftKings Battle Royale is a live snake draft: a lobby of a few teams (6, or 4 on some nights: set per
draft), 30 seconds a pick, each drafting 7 players from
one slate with no salary cap. The drafted teams of every lobby then play one large tournament; there is no
swap after the draft. The board ranks the players still available, during the draft, by what my finished
team would be worth in that tournament, from the slate's own projection and score draws.

Code: `src/ivan/core/draft.py` (the numerics, no sport and no I/O), `src/ivan/core/drafts/` (the board every sport shares:
`records.py`, `lists.py`, `contests.py`, `fit.py`, `board.py` the `Board`, `room.py` the `Room` a sport implements, `cli.py`
the terminal commands), `src/ivan/sports/nba/draft/` (`pool.py` and `night.py` the NBA's pool, `room.py` its `Room`;
`board.py`, `contests.py`, `records.py`, `lists.py`, `fit.py` are the shared ones bound to it, under the names this page
uses), the desk's Draft view `src/ivan/web/nba/draft.py` on the shared `src/ivan/web/drafts.py`
([../web/nba-desk.md](../web/nba-desk.md)), the same from a terminal `scripts/nba/draft.py`. Tests:
`tests/core/test_draft.py`, `tests/nba/test_nba_draft.py`.

**The ranking has no backtest.** It is the contest sim's logic (a payout by rank against a simulated field,
over the same worlds) applied to a draft; the pick model has one number, fitted to the drafts on file (95
picks of other drafters on 2026-12-03, against a stand-in list). Read the board as an ordered shortlist with
the uncertainty it prints, not as a measured edge. What was measured when the field was rebuilt:
[notes/battle_royale_field_2026-12-03.md](notes/battle_royale_field_2026-12-03.md).

The engine (`core/draft.py`) knows no sport: a format (seats), a pool (players, their seats, the draws, the
room's list) and a contest. Another sport's Battle Royale is a `Room` (its pool, its paths, its contests) on the
same board: the NFL's is [../nfl/battle-royale.md](../nfl/battle-royale.md).

## The format, and what is confirmed

| Fact | Value | Source |
|---|---|---|
| lobby | **set per draft** (the **teams** box, `--teams N`; 2 to 12): 6 on 2026-12-02, 4 on 2026-12-03. Snake order (the order turns round every round) | the user, from the draft room; not found in DraftKings' data |
| roster | 7 picks: 2 G, 2 F/C, 2 UTIL, 1 bench | DraftKings' Snake game type rules (game type 188), read 2026-12-02 |
| eligibility | **one position a player, the draft room's own: G or F/C**, not the classic slate's (which gives some two: SG/SF). UTIL and the bench take anyone | DraftKings' rankings csv, 2026-12-05: 26 G and 45 F/C over 71 players; the slate's 7 SG/SF were 3 G and 4 F/C. Not yet checked against the tags in a draft room |
| scoring | the best 6 of the 7 count: the lowest scorer that can be left out is the bench that night | decided with the user |
| pick clock | 30 seconds | the same rules |
| player pool | **every game of the night**, not the main classic slate's games only (the user, in a live draft room, 2026-12-02); DraftKings' Snake draft group that day (157730) is one of its own | the draft room; the lobby |
| contests | **not in the public lobby feed**: on 2026-12-02 the feed's 3,458 NBA contests held Snake contests of 3 to 12 entries only, none named or typed Battle Royale | the lobby, 2026-12-02 |
| payouts, size | per contest: fetched by contest id from the contest detail, or typed by hand | not yet seen for a Battle Royale contest |

The seats are config (`config/nba.json` `battle_royale.seats`), so a correction is an edit there. The board
warns when a team recorded off DraftKings does not fit the configured seats: that is the sign the
eligibility above is wrong.

### The room's positions

A player's seats come from the draft room's position for him, read from the **position column of the rankings
csv** each time one is uploaded (`core/drafts/lists.py` `positions`). A room position takes the seat of its
name and the open seats (`DraftSpec.room_mask`): a G sits at G, UTIL or the bench, never at F/C. Two places
hold them:

- `slates/<dg>/draft_list.json` `positions`: the night's, with the list they came with.
- `data/nba/draft_positions.json`: every player a csv has ever named, the newest reading winning
  (`keep_positions`). It seats a player on a night with no list yet, and outlives a cleared list. `draft.py adp`
  prints who moved against it.

The night's list is read over the kept set. A player neither holds (a rookie's first night before the csv is
up, a pasted list, which carries no positions) is seated by his slate positions (G = PG, SG; F/C = SF, PF, C),
so an SG/SF is offered at both; the board warns by name for those near the top of the list, and the list's
line says when a list came without positions. The pool's `position` is the room's where known
(`position_source` room or slate; `slate_position` keeps the classic one).

Because the format has its own draft group, players are matched to the classic slates' pools by name
(`names.normalize_name`): the draft is worked on the main slate's page, and its pool is the whole night (below).

## Every draft belongs to a contest

A draft is started in one DraftKings contest, and its field is simulated at that contest's real size and
payout table. `draft/contests.py`:

- `listed(session, dg)`: the stored contests whose name or game type holds `battle_royale.contest_match`
  (`"royale"`) and that are the slate's (its draft group, or a start within 14 hours of its lock). The Draft
  view's picker; empty as long as the lobby feed does not carry the format.
- `fetch(session, dg)`: reads the lobby and stores the matching contests only.
- `contest(session, contest_id)`: one contest by id through `data_fetch.contests.ensure_contest` (the table,
  the lobby, then the contest detail) and `fetch_payouts`. It raises with what is missing.
- `by_hand(entries, fee, "1:2500, 2:1000, 3-5:300")`: the same typed in.
- `with_lobby(contest, n)`: the contest with n teams in each of its drafts (`Contest.lobby`). DraftKings gives
  the size of a draft nowhere, so it is typed when the draft starts: the **teams** box of the form,
  `draft.py new --teams N`. Left empty it is the saved contest's own number, else config
  `battle_royale.lobby_size`. The draft's format is read from its contest (`draft.pool.spec_of`): the snake
  order, the picks in the draft (teams x 7), the seats offered, and the pods its field is drafted in.
- `saved()`, `save(contest)`, `forget(key)`, `from_saved(key)`: **every contest a draft is started in is kept**
  by its shape (name, size, fee, payouts, teams a draft) in `data/nba/draft_contests.json`, so a contest typed by hand once is
  the **saved contest** picker's on the next night (`draft.py new --saved NAME`, `draft.py saved`). The first
  read seeds the file from the contests of the drafts already on file. The DraftKings id is the night's own: a
  saved contest starts with id 0 unless tonight's is given with it. A saved contest started with another
  number of teams is saved beside the first as a contest of its own (the picker names each one's teams).
  **On the server** (a consumer) the laptop's saved contests are listed under its own: every publish of the feed
  carries the laptop's file, a pull leaves it as `data/nba/draft_contests.published.json`, and `saved()` reads
  both (a laptop contest forgotten on the server is marked in the server's own file and stays hidden there).
  The server fetches no contest from DraftKings, and it has no bankroll: `Room.bankroll` is None on a consumer,
  so its board has no book column and the highlight goes by team $.

The draft's record keeps the contest, so nothing is fetched mid-draft.

## The pool: the night, or the games a draft is over

The draft room lists every game of the evening; the main classic slate holds only the early ones. So the pool
is read from **every held slate of the slate's day** (`draft/pool.py` `night_slates`: this slate first, then
the others by lock; a team on two slates is read from the first that holds it). **A game that no held slate
covers has no players on the board**: **Load every game tonight** on the Draft view (`draft.py night`,
`draft/night.py`) loads every classic slate the lobby lists for the day that is not held, each into its own
directory the way the desk loads a slate, without props (free; `--odds` fetches them, as a refresh of that
slate does: until then its players are projected from history and their public number is ours x 0.9). They
are ordinary slates, worked like any other; the board then holds their players, as good as those slates'
mapping. A player of an uncovered game who is drafted is typed into the **not listed** box
(`draft.py pick ID "name" --outside`): he is recorded as taken and is nobody's candidate.

**A draft can be over some of the games only** (a contest on part of the night): the **Games** boxes of the
draft's panel (`draft.py games ID BOS-NYK LAL-DEN`; the record's `games`). The pool, the field and the board
of that draft then hold those games' players and nobody else.

`load_pool`: every team's per-world fantasy points out of each slate's projection store
(`slates/<dg>/projection/<TEAM>.pkl`, `samples.fpts`: the World's draw, with the hand pins and the public
blend in it), joined to that slate's `nba_player` for position, status and the public number (`pub_fpts`,
else DraftKings' average). Both teams of a game share their worlds; games sit side by side, cut to the fewest
worlds any slate holds. Players the draw does not hold and players projected under half a point are left out;
the best `pool_size` (120) by the higher of our mean and the public number are kept. The pool is read again on
every pick (tens of milliseconds), so the board follows a refresh or a newly loaded slate.

## The room's list (ADP) and the other drafters

DraftKings sorts the draft room by **ADP** (average draft position), and the other drafters pick from the top
of that list. The list is DraftKings' rankings download from the draft lobby (a csv): **Upload the ADP csv**
under **The room's list (ADP)** on the Draft view, or `draft.py adp FILE`. `draft/lists.py` finds the name
column (headed name or player, or first and last name) and the ADP column (headed adp; else a rank column,
else the order of the rows) by their headers, and the list's source line says which were read; its position
column is the room's position for each player (above). A player with
no ADP in the file follows the rest in the file's order. The room's table can also be pasted (one player a
line, his name and his ADP in any order, a line with no number taking its place in the order given). It is kept in
`slates/<dg>/draft_list.json` for the night's drafts. A player of the pool who is not on the pasted list is
placed after it, in the public number's order, and the board names the best of them (a name that did not
match). **With no list pasted the room is ordered by our public number**, a stand-in the board warns about.
Whether DraftKings' public feed carries the ADP has not been checked.

The pick model (`core.draft.PickModel`): at every pick a drafter takes, among the players his roster can still
seat (Hall's condition over the seats), player i with chance proportional to `position_i ^ (-1 / tau)`. The
noise is in the log of the position, so the top of the list is nearly fixed and the end is loose: at tau 0.3
the second on the list is taken ahead of the first one time in eleven, the 40th ahead of the 36th two times in
five. That is the convergence of real pods (the same seat of two pods tends to the same players) and the
ownership it leaves: a player high on the list is on one team of every pod (one in six, 16.7%, in a pod of 6;
one in four in a pod of 4), a player at the
edge of the draft is on as many teams as pods he goes in.

`tau` is fitted to the drafts on file (`draft.py fit`, `draft/fit.py`: the likelihood of the other seats'
recorded picks, maximised; written to `data/nba/models/draft_pick.json`, read by the board; config
`battle_royale.tau` 0.3 until a fit is written). Every pick writes the list the draft was made from into its
record (`list`), which is what a later fit reads that draft against. The fit of 2026-12-03 gave 0.30 (0.28 to
0.34) on 86 picks, each third of the draft agreeing (0.32, 0.28, 0.30), read against that day's public
numbers since no list was on file. The fit pools the drafts of every size, each read in its own snake order;
that 0.30 is from drafts of 6 only, so a room of 4 is drafted at a looseness not yet checked against one.

What the model does not have: a drafter who follows a projection instead of the list, one who drafts for a
position he lacks before he must, and any memory within a draft (a drafter who reached once is no likelier to
reach again).

## The contest: pods, ownership, ties

A contest of N entries is N / T pods of T teams (T: the draft's teams, 6 or 4), each drafted from a full board.
`core.draft.build_field` (once per pool, list, contest and pod size, under a second):
`battle_royale.field_lobbies` (2,000) pods of T are drafted by the pick model and their 2,000 x T teams
(12,000 at 6, 8,000 at 4) scored in every world (best legal 6 of 7). They are a sample of the contest's other
teams, not the contest: a team with g of them above it in a world has
`1 + Binomial(N - 1, share above)` as its rank in the contest, and is paid the prize table averaged over that
rank (`rank_tables`). So first place is not "beat the 3rd best simulated team" but the chance that none of
N - 1 teams drawn like the sample is above. A team level with simulated teams (to 0.01 of a point: the same
seven players) shares the places it covers, as DraftKings splits a tie.

- **own** on the board: the share of the contest's teams holding a player, the share of pods he is drafted in
  over the pod's teams. 16.7% (25% in a pod of 4) is "in every pod"; the players under it are the fringe,
  where a team differs from the field. A smaller pod drafts fewer players (28 at 4 teams against 42), so the
  fringe starts higher on the list.
- My own pod is not treated apart: its other teams are T - 1 of N, and they act on me through who is left
  when I pick, which the rollouts hold.

## News: the contest fills over the day

Pods draft from the morning to the lock, and a team cannot be changed after its draft. So when news lands,
the pods that drafted before it hold the old picture and the pods after it the new one. Per draft
(`draft.py news ID --before S --move PLAYER=POSITION`, the **News** line of the draft's panel; the record's
`before` and `moves`):

- `before`: the share of the contest's pods that had drafted when the news came (a judgment: the contest's
  filled share at that time is the natural reading).
- a **move**: where the news puts a player on the list for the pods still to draft (a number, or `out`:
  nobody takes him now). The ADP lags news by construction (it is the average of the drafts already made), so
  a player the news lifted sits low on the room's list while the drafters who read the news reach for him.
- a player **ruled out** on his slate needs no move: with a list on file he stays in the pool scoring nothing,
  off the list now, so the earlier pods hold a dead seat and nobody drafting now can take him. (With no list
  on file he is left out of the pool altogether.)

The field is then `before` pods drafted on the list as it was and the rest on the list as it is; the rollouts
of my own pod use the list as it is. With no move and nobody ruled out the two lists are the same and
`before` does nothing (the board says so).

## A questionable player

His chance to play is the team page's **play %** box (`nba_player.p_play`,
[projections.md](projections.md)): the World puts him on the floor in that share of the worlds and gives his
minutes to his teammates in the rest, and the draft's pool is those worlds. So a team holding him, or the
teammate who gains when he sits, is valued over both outcomes at once, and the same worlds score the field.
The board shows **plays** for anyone on the floor in under 97% of the worlds (the share, and our mean when he
plays), and **warns when a player near the top of the list is questionable with no play % set**: he is then
drawn as certain to play.

## What the board computes

1. **The candidates** (`rank_candidates`, every pick, about 0.5 s): the next `candidates` (24) players
   of the room's list that my roster can seat: the ones the room is about to take, at every position (the
   best by our mean were mostly quarterbacks on an NFL slate, and a player far down the list is still there
   at a later turn). Each is taken at my next pick and the rest of the draft
   is rolled forward `rollouts` (48) times, the same rollouts for every candidate, the other seats by the
   pick model. My finished team is valued against the field.
   - **My later picks go down the board's own order**, a starting seat before the bench. The candidates are
     valued once with my later picks by our mean, then again with my later picks taking the highest of that
     first order still there (`my_order`). So a player the room leaves until my next turn is on my team in
     the rollouts of whoever I take first, and taking him now is worth more than taking another only by what
     would be gone otherwise. (With my later picks by our mean, a player the board liked for more than his
     mean reached my team only when taken now, and the board asked for him rounds early.)
   - **team $** is the team's expected pay off the **even table** (`even_tiers`): the contest's prizes with
     the top 1% of places sharing theirs equally, every place under them its own prize. The same dollars are
     paid, to the same top; who among the top takes first is left out. Off the contest's own table most of a
     team's dollars are first place, which a team reaches in a handful of the 1,000 worlds: at my pick 7 of
     the NFL draft of 2026-12-05 the candidates' real-table dollars at 1,000 worlds agreed with the same at
     10,000 worlds at correlation 0.84, at pick 19 0.29, and two independent sets of 10,000 worlds still
     differed by $5 to $20 a candidate, where the top-1% chance agreed at 0.97 to 0.99. The real-table figure
     is the hover on team $ (`real` in the terminal). Measured in
     [../nfl/notes/draft_board_order_2026-12-05.md](../nfl/notes/draft_board_order_2026-12-05.md): mock drafts
     off the board's first row, the finished teams valued on 20,000 other worlds, were worth $163 a team under
     this order and $92 under the order by real-table dollars with later picks by our mean.
2. **gap, ± 2se**: a candidate's team $ minus the best one's, and two standard errors of that gap, paired
   world by world. A gap inside ± 2se (greyed) is not a difference these draws can tell.
3. **book $** (`core.draft.book_value`): the same team beside my other finished teams of the slate's drafts,
   in certain dollars. Expected dollars add up whatever the teams share, so they cannot see exposure; the cost
   of holding the same player on every team is that the teams win and lose in the same worlds. The book is
   log utility on a bankroll (config `battle_royale.bankroll_dollars`, else our results through
   `ivan.core.bankroll`): the mean over the worlds of `log(bankroll + what the night nets)`, and a team's
   book $ is the certain amount worth as much as adding it, with its fee back so it reads beside team $
   (the candidate's team and my other teams both paid off the even table).
   It is equal to team $ for a bankroll far above the prizes and falls below it the more of the team's pay
   comes in worlds my other teams already win in. **The table is in the room's order** (`rank_by: "list"`: the **ADP** column, DraftKings' ADP when a list is
   on file), so the first thing read is who goes when; the values are read across, and the row with the
   highest book $ is highlighted wherever it stands (team $ when no bankroll is known). The user drafts off
   it by eye: a player the values like whose ADP is rounds away is left for a later turn. A click on a
   column orders by it; `rank_by: "book"`, `"ev"` or `"new"` puts the candidates first by that value.
4. **Coverage** (`core.draft.new_dollars`, `big_nights`; no sport in either, so a best ball board reads the
   same two): my finished teams of the slate's other drafts are paid in the same worlds this draft is valued
   in, each against its own contest's field, and `have` is what the best paid of them is paid in each world.
   - **new $** per candidate: what his finished team is paid above `have` in the same world (both off the
     even table), averaged, with
     the share of his team $ that is beside it. A team that wins on the nights a team of mine already wins as
     much adds nothing there. Equal to team $ before any team is finished.
   - **covered** per player: `have` averaged over his big nights (the `big_night` share, 10%, of the worlds
     he scores most in) over `have` on all nights, with ×N when N of my teams in the other drafts hold him.
     Above 1: his big night is one my teams already win in (through him, a teammate or his game). Under 1: my
     teams lose when he goes off, an outcome not covered.
   - The **Covered already** lines of the draft's panel: the share of the worlds one of my teams is paid in,
     paid 10 and 100 times this draft's fee, and of the first 60 on the list the eight players whose big
     nights my teams do best and worst in.

   On the 42 picks of the six drafts of 2026-12-02 and 12-03 (1,008 candidates): a player on none of my teams
   was covered 0.86 on average, on one 1.86, on two or more 2.47, so the column does say whose nights I hold.
   The share of a candidate team's dollars that is new was 72%, 72% and 69%: a seven-man team that shares one
   player with a team of mine still wins on different nights, and most of what is not new is the small prizes
   my teams collect on three nights in four. So the worlds price a repeat at about 3% of the team, and an
   order by new $ (`rank_by: "new"`) is close to the order by team $ (the first row's team $ 0.02 behind the
   best on average; it differs from the book order on 13 of 42 picks, by leaving the bankroll out more than
   by coverage). The highlighted row stays the highest book $; the two columns sort by a click.
5. **Who has values, and how many sims.** Only the candidates carry dollars: the first `candidates` (24) rows
   of the ADP order that my roster can seat; the rows after them show none. A draft can set its own candidates and rollouts (the **Sims** line of its
   panel, `draft.py sims ID --candidates N --rollouts N`, kept in the record's `sims`; empty or `--reset`:
   the config's). The board's time grows with candidates x rollouts (at my pick 19 of the NFL draft of 2026-12-05: 0.6 s at 24 x 48, 1.4 s
   at 60 x 48, 2.9 s at 140 x 48, 2.4 s at 24 x 200). More rollouts did not narrow ± 2se there (7.6 at 48, 8.0
   at 200): what is left is the worlds (`worlds`, the slate's draw), not the rollouts.
6. **My turns in the list.** In ADP order a dashed line stands above the row where one of my turns falls:
   the room makes n picks before my next pick (and n before the one after it, when I take one player
   now), so straight down the list the n rows above the line are gone by then. It is the list read
   literally; gone before / gone after are each player's own chance from the pick model. A click on a
   column to order by it takes the lines away.
7. **The shape of the team.** Beside cash and **top 1%**, **win** is the finished team's chance of the top
   0.1% of the contest, the places that hold most of the money (half of the $200K NFL contest's prizes are
   in its first 12 of 11,800): a player who lifts cash and not win is not helping the team win. **with
   mine** is what the players I already hold in this draft score together on his big nights (`big_night`,
   the 10% of the worlds he scores most in) over what they score on all nights (`core.draft.big_nights`):
   above 1 his ceiling arrives with my team's, under 1 against it. **own** is how many of the contest's
   teams hold him. The dollars stay on the top-1% table: valuing on a table that pays the top 0.1% apart, or
   on the contest's own, drafted teams that won less often, at 4,000 and 8,000 worlds too
   ([../nfl/notes/draft_board_order_2026-12-05.md](../nfl/notes/draft_board_order_2026-12-05.md)).
8. **gone before / gone after**: the share of 256 rolled drafts in which somebody takes him before my next
   pick, and before my pick after that one if I pass.

The value holds the chance that a player comes back: taking A now and finding B at the next turn is inside
A's rollouts, B taken there when he is the highest of the board's order left. It also holds the seats: a
third guard sits at UTIL and counts, a fifth can only be the bench (my last pick in a rollout), and a build
that leaves both F/C seats to the last rounds takes what is left there.

Known limits: our projection sits above the public number for the players we like, and selecting on that
gap inflates the claimed dollars (the chooser replay's finding, [notes/](notes/)); the worlds of different
games are independent draws; nobody in the field drafts on a projection like ours; my later picks in the
rollouts follow the order of the first valuation, made before the pick being valued, so they do not react to
what that pick changes (a second quarterback stays high in it after the first is taken; only the seats stop
him); the order was measured on one NFL slate, in the sim's own worlds, and not on an NBA night.

## Exposure, in money

`board.exposure(session, dg)` over the slate's drafts: fees in, and per player the drafts I hold him in, the
fees of those teams, and the expected winnings of those teams once they are finished (what rides on him).
A team still being drafted has no value yet. The board's **book $** is where that exposure acts on a pick.

## Files

`data/nba/slates/<draft group>/drafts/<n>.json`, one per draft, written on every pick (a restarted desk
resumes the draft): `id`, `seat` (1-based), `contest` (id, name, entries, fee, tiers, `lobby`: the draft's
teams; a record without it is read at config `lobby_size`), `picks` in order
(`k`, `seat`, `player` the pool's key, `name`, `at`), `boards` (the board's top rows at each of my picks),
`games` (the draft's games; absent: all), `before` and `moves` (its news), `list` and `list_source` (the
room's list at its last pick), `created_at`, `updated_at`.

`data/nba/slates/<draft group>/draft_list.json`: the pasted list (`at`, `source`, `adp` by player key, `positions` by player key when it was a csv with the column).
`data/nba/draft_positions.json`: the draft room's position for every player a csv has named (`at`, `positions` by player key).
`data/nba/models/draft_pick.json`: the fitted `tau` with its range, the picks and drafts behind it.
`data/nba/draft_contests.json`: the saved contests by shape key (`contest_id`, `name`, `entries`, `fee`, `tiers`, `lobby`, `saved_at`).
`data/nba/draft_contests.published.json` (the server only): the laptop's saved contests as of the last pull.

## Config (`config/nba.json` `battle_royale`)

`lobby_size` 6 (the teams of a draft whose contest names none: the form's empty **teams** box) · `seats` (name, count, positions, `counted: false` for the bench) · `pool_size` 120 ·
`field_lobbies` 2000 · `rollouts` 48 · `candidates` 24 · `contest_match` "royale" · `tau` 0.3 (until a fit is
written) · `bankroll_dollars` null (from our results) · `rank_by` "list" (or "book", "ev", "new") · `big_night` 0.1.

## Commands

```bash
venv/bin/python scripts/nba/draft.py contests --fetch
venv/bin/python scripts/nba/draft.py new --seat 3 --contest 187654321
venv/bin/python scripts/nba/draft.py new --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300"
venv/bin/python scripts/nba/draft.py saved                 # the contests kept from earlier drafts (--forget KEY)
venv/bin/python scripts/nba/draft.py new --seat 3 --saved "royale"   # a saved contest by its key or a piece of its name
venv/bin/python scripts/nba/draft.py new --seat 3 --saved "royale" --teams 4   # tonight's drafts have 4 teams (any `new` or `sim` takes it)
venv/bin/python scripts/nba/draft.py adp ~/Downloads/DkPreDraftRankings.csv   # the room's list: DraftKings' csv, or a player and his ADP a line (--clear drops it)
venv/bin/python scripts/nba/draft.py games 2 BOS-NYK LAL-DEN   # draft 2 is over these games (no keys: all; --show)
venv/bin/python scripts/nba/draft.py news 2 --before 0.6 --move "barnes=out" --move "quickley=14"
venv/bin/python scripts/nba/draft.py pick 2 "jokic"        # to whoever is on the clock
venv/bin/python scripts/nba/draft.py pick 2 "Some Player" --outside   # a player of a game no held slate covers
venv/bin/python scripts/nba/draft.py pick 2 "murray" --at 9  # correct pick 9 in place
venv/bin/python scripts/nba/draft.py undo 2
venv/bin/python scripts/nba/draft.py night [--odds]        # load tonight's classic slates not held
venv/bin/python scripts/nba/draft.py board 2
venv/bin/python scripts/nba/draft.py list
venv/bin/python scripts/nba/draft.py exposure
venv/bin/python scripts/nba/draft.py delete 2
venv/bin/python scripts/nba/draft.py fit [--dry]           # tau from the recorded drafts
venv/bin/python scripts/nba/draft.py sim --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300"   # a mock draft, nothing written
```

Every command takes `--slate DG` (default: the terminal's pin `IVAN_SLATE`, else today's main held slate).

## Not built

Fetching the ADP and reading the picks off DraftKings (the csv is downloaded and uploaded, the picks are clicked in by hand), the
contest's filled share read from DraftKings for `before`, a backtest of the ranking.
