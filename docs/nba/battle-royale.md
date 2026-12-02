# Battle Royale: the draft board

DraftKings Battle Royale is a live snake draft: a lobby of 6, 30 seconds a pick, each drafting 7 players from
one slate with no salary cap. The drafted teams of every lobby then play one large tournament; there is no
swap after the draft. The board ranks the players still available, during the draft, by what my finished
team would be worth in that tournament, from the slate's own projection and score draws.

Code: `src/ivan/core/draft.py` (the numerics, no sport and no I/O), `src/ivan/sports/nba/draft/` (`pool.py`,
`contests.py`, `records.py`, `board.py`, `night.py`), the desk's Draft view `src/ivan/web/nba/draft.py`
([../web/nba-desk.md](../web/nba-desk.md)), the same from a terminal `scripts/nba/draft.py`. Tests:
`tests/core/test_draft.py`, `tests/nba/test_nba_draft.py`.

**The ranking has no backtest and the pick model is unchecked against real drafts.** It is the contest
sim's logic (a payout by rank against a simulated field, over the same worlds) applied to a draft. Read
the board as an ordered shortlist with the uncertainty it prints, not as a measured edge.

## The format, and what is confirmed

| Fact | Value | Source |
|---|---|---|
| lobby | 6 drafters, snake order (the order turns round every round) | decided with the user; not found in DraftKings' data |
| roster | 7 picks: 2 G, 2 F/C, 2 UTIL, 1 bench | DraftKings' Snake game type rules (game type 188), read 2026-12-02 |
| eligibility | G = PG, SG; F/C = SF, PF, C; UTIL and the bench take anyone | the same rules |
| scoring | the best 6 of the 7 count: the lowest scorer that can be left out is the bench that night | decided with the user |
| pick clock | 30 seconds | the same rules |
| player pool | **every game of the night**, not the main classic slate's games only (the user, in a live draft room, 2026-12-02); DraftKings' Snake draft group that day (157730) is one of its own | the draft room; the lobby |
| contests | **not in the public lobby feed**: on 2026-12-02 the feed's 3,458 NBA contests held Snake contests of 3 to 12 entries only, none named or typed Battle Royale | the lobby, 2026-12-02 |
| payouts, size | per contest: fetched by contest id from the contest detail, or typed by hand | not yet seen for a Battle Royale contest |

The seats are config (`config/nba.json` `battle_royale.seats`), so a correction is an edit there. The board
warns when a team recorded off DraftKings does not fit the configured seats: that is the sign the
eligibility above is wrong.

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

The draft's record keeps the contest, so nothing is fetched mid-draft.

## The pool: the whole night

The draft room lists every game of the evening; the main classic slate holds only the early ones. So the pool
is read from **every held slate of the slate's day** (`draft/pool.py` `night_slates`: this slate first, then
the others by lock; a team on two slates is read from the first that holds it). **A game that no held slate
covers has no players on the board**: **Load every game tonight** on the Draft view (`draft.py night`,
`draft/night.py`) loads every classic slate the lobby lists for the day that is not held, each into its own
directory the way the desk loads a slate, without props (free; `--odds` fetches them, as a refresh of that
slate does: until then its players are projected from history and their public number is ours x 0.9). They
are ordinary slates, worked like any other; the board then holds their players, as good as those slates'
mapping. The board prints the games it covers and the slates they came from, and a player of an uncovered
game who is drafted is typed into the **not listed** box (`draft.py pick ID "name" --outside`): he is
recorded as taken and is nobody's candidate.

`load_pool`: every team's per-world fantasy points out of each slate's projection store
(`slates/<dg>/projection/<TEAM>.pkl`, `samples.fpts`: the World's draw, with the hand pins and the public
blend in it), joined to that slate's `nba_player` for position, status and the public number (`pub_fpts`,
else DraftKings' average). Both teams of a game share their worlds; games sit side by side, cut to the fewest
worlds any slate holds. Players ruled out, players the draw does not hold and players projected under half a
point are left out; the best `pool_size` (120) by the higher of our mean and the public number are kept.
The pool is read again on every pick (tens of milliseconds), so the board follows a refresh or a newly
loaded slate.

## The other drafters

The same engine as ownership ([field-and-simulation.md](field-and-simulation.md)): the field sampler's two
groups, with the parameters of `data/nba/models/field_two_group.json` (`draft.board.noise`). Each simulated
drafter is drawn once and keeps one view of the public number for the whole draft (`core.draft.PickNoise`):

- follows a provider (share `optimizer_share`): `view = public x (1 + provider's lean + sigma_personal x e)`,
  the provider one of `providers`, its lean per player `N(0, sigma_provider)` and shared by its followers;
- on his own (the rest): `view = public x (1 + sigma_casual x e)`.

At every pick he takes the best available player by his view that his roster can still seat (Hall's
condition over the seats). The providers' leans are drawn once per field and the rollouts read the same.
A real drafter's picks so far do not update the view the rollouts give his seat.

That file was fitted to classic lineup fields (duplication and ownership), not to drafts: how loose a
drafter is in a live draft room, and whether he follows DraftKings' own draft-room ranking rather than a
projection, is not known. The draft records below are what a check would use.

## What the board computes

1. **The field** (`core.draft.build_field`, once per pool and contest, about half a second):
   `battle_royale.field_lobbies` (2,000) lobbies are drafted by the pick model, the 12,000 teams are scored in
   every world (best legal 6 of 7), and the scores are read at the contest's size: a payout tier that ends at
   rank r is reached by beating the simulated team at rank r x teams / entries. A tier finer than the
   simulated field is credited in proportion. A team's expected payout is then a lookup per world.
2. **The candidates** (`rank_candidates`, every pick, about 0.1 to 0.5 s): the best `candidates` (24) legal
   players by our mean plus the best few by the public number. Each is taken at my next pick and the rest of
   the draft is rolled forward `rollouts` (48) times, the same rollouts for every candidate: the other seats
   by the pick model, my later picks the best available by our mean. My finished team is valued against the
   field. The board's order is that expected payout (**team $**).
3. **gap, ± 2se**: a candidate's team $ minus the best one's, and two standard errors of that gap, paired
   world by world. The payouts are top-heavy and the store holds 1,000 worlds, so a handful of worlds carry
   most of a team's dollars: a gap inside ± 2se (greyed) is not a difference these draws can tell.
4. **gone before / gone after**: the share of 256 rolled drafts in which somebody takes him before my next
   pick, and before my pick after that one if I pass.

The value already holds the chance that a player comes back: taking A now and finding B at the next turn is
inside A's rollouts.

Known limits: our projection sits above the public number for the players we like, and selecting on that
gap inflates the claimed dollars (the chooser replay's finding, [notes/](notes/)); the worlds of different
games are independent draws; the field is all public-number drafters.

## Exposure, in money

`board.exposure(session, dg)` over the slate's drafts: fees in, and per player the drafts I hold him in, the
fees of those teams, and the expected winnings of those teams once they are finished (what rides on him).
A team still being drafted has no value yet.

## Files

`data/nba/slates/<draft group>/drafts/<n>.json`, one per draft, written on every pick (a restarted desk
resumes the draft): `id`, `seat` (1-based), `contest` (id, name, entries, fee, tiers), `picks` in order
(`k`, `seat`, `player` the pool's key, `name`, `at`), `boards` (the board's top rows at each of my picks),
`created_at`, `updated_at`.

## Config (`config/nba.json` `battle_royale`)

`lobby_size` 6 · `seats` (name, count, positions, `counted: false` for the bench) · `pool_size` 120 ·
`field_lobbies` 2000 · `rollouts` 48 · `candidates` 24 · `contest_match` "royale".

## Commands

```bash
venv/bin/python scripts/nba/draft.py contests --fetch
venv/bin/python scripts/nba/draft.py new --seat 3 --contest 187654321
venv/bin/python scripts/nba/draft.py new --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300"
venv/bin/python scripts/nba/draft.py pick 2 "jokic"        # to whoever is on the clock
venv/bin/python scripts/nba/draft.py pick 2 "Some Player" --outside   # a player of a game no held slate covers
venv/bin/python scripts/nba/draft.py pick 2 "murray" --at 9  # correct pick 9 in place
venv/bin/python scripts/nba/draft.py undo 2
venv/bin/python scripts/nba/draft.py night [--odds]        # load tonight's classic slates not held
venv/bin/python scripts/nba/draft.py board 2
venv/bin/python scripts/nba/draft.py list
venv/bin/python scripts/nba/draft.py exposure
venv/bin/python scripts/nba/draft.py delete 2
venv/bin/python scripts/nba/draft.py sim --seat 3 --entries 4704 --fee 5 --payouts "1:2500, 2:1000, 3-5:300"   # a mock draft, nothing written
```

Every command takes `--slate DG` (default: today's main held slate).

## Not built

Reading the picks off the DraftKings draft page (they are clicked in by hand), an NFL adapter, a fit of the
pick model on recorded drafts, a backtest of the ranking.
