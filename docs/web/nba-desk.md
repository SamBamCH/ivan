# The NBA desk

`src/ivan/web/nba/` (one module per concern: `core.py` the app and the Desk object, `pages.py`, `team.py`, `pipeline.py`, `lateswap.py`, `exposures.py`, `exports.py`, `rerun.py`, `backtest.py`, `draft.py`; the desk's model is `ivan.sports.nba.desk`, no web imports; FastAPI + Jinja + htmx, templates `src/ivan/web/templates/nba_desk.html`
and `_nba_*.html`). One page to manage a slate in the last minutes before lock, plus the pipeline
panel, the exposures and the late swap. Mounted at `/nba` inside the one Ivan UI (`scripts/serve.py`,
[README.md](README.md)); the login is the site's. Every link carries the mount prefix (`root`). The flow of
a day is [../nba/game-day.md](../nba/game-day.md); this page is what is on the screen.

## Header

The frame's bar (**Ivan › NBA › day › slate › view**, [README.md](README.md)) with the desk's own items after it.

- **Slate**: the desk shows the slate in the bar, always, and holds as many slates as you open (one directory each,
  [../nba/data.md](../nba/data.md)). A slate reads **lock time · games · DK's slate title** ("19:00 · 8 games · Early Only";
  the main slate of the night has no title: `Lobby.slate_label`, the title from the lobby's `ContestStartTimeSuffix`, kept
  in the held slate's `slate.json` as `title` once the desk loads it). `/nba/` lists the days, `/nba/<day>/` opens the day's **main slate** (the held
  one, else the one with the most games, else its only one; `/nba/<day>/?pick` lists the day's classic draft groups
  instead: from the DK lobby for today and tomorrow, from the archive for past days, every held slate marked **held**),
  `/nba/<day>/<draft group>/` one slate. In the bar the day dropdown goes to the day's main slate, the slate dropdown
  and the ‹ › arrows to any slate in time order, and the page shows what its address names:
  - a slate of **today or later** that this machine does not hold **loads when its page is opened** (`begin_switch`):
    the producer fetches it from DraftKings into its own directory and projects it; a consumer asks the laptop for it
    over ssh (`publish nba <dg>`: the laptop fetches the slate if it does not hold it, publishes its bundle, and the
    consumer copies it; `scripts/nba/feed.py pull --slate DG`). Nothing else is touched: flipping back to a held slate
    is instant. While it loads the bar keeps the slate you picked, the header reads "loading slate N…" (or "asking the
    laptop for slate N…") and the board shows the progress: a spinner, the seconds so far and the last lines the load
    logged (fetching DraftKings, Rotowire, storing, projecting each team, the news), refreshed every 2 s; when it is done
    the whole page reloads on the new slate.
    When that slate's jobs run the page says so and offers the load as a button (`POST /slate`; the picker shows no load
    button of its own since opening the slate is the load).
  - a **held slate** opens on the view its lock picks: **pre-lock** before its first lock, **post-lock** (the late
    swap) after it, **backtest** once its day has passed (`backtest.slate.mode_for`). A refresh of the slate running
    meanwhile is a job like any other: "refreshing the pool…" in the bar, a line on the job strip, and its log in the
    slate page's terminal (below); its pages keep reading, its edits answer "wait", and the page reloads when the
    refresh is done.
  - a slate of an **earlier day** not held opens its backtest (below), read only: nothing is loaded or deleted.
  Every action of a slate hangs off its address (`/nba/<day>/<dg>/refresh`, `.../team/<TEAM>/pin`, `.../pipeline/sim`,
  ...), so two slates' pages serve side by side and a job on one never refuses a refresh of another; `/nba/desk/` goes
  to today's main held slate.
- **View** dropdown: **pre-lock** (the slate view below, `view=games`), **post-lock** (the late swap,
  `view=lateswap`), **draft** (the Battle Royale draft board, `view=draft`), **backtest**. With no view in the address the slate's lock picks one (above). The old
  `view=players` and `view=exposures` links open pre-lock: the players table, with the exposures in it, is a section of
  pre-lock and post-lock.
  A team's page (below) sits one level under the slate: **Ivan › NBA › day › slate › TEAM**.
- **locks in / locked**: the slate's countdown. Next to it, **refreshed HH:MM (desk | autopilot | script)**: when this
  slate's pool was last refreshed and by what (`slate.json`); on a consumer one stamp, **projections HH:MM**: when the slate's
  projection was last written, by the laptop's refresh as pulled or by a team re-figured here by an edit (the hover has the
  laptop's refresh time and the pull time); a consumer shows no other refresh times.
- **autopilot** box (producer only; `scripts/nba/autopilot.py on|off|status`): the capture tick refreshes,
  fetches props at the offsets and re-projects every 15 minutes while no desk job runs, so the server's Refresh finds a fresh pool; the
  last tick's time shows next to it ("held" when it stood down, "failed" in red). See
  [../nba/game-day.md](../nba/game-day.md#2-refresh-through-the-day). On a consumer the same spot shows
  the laptop's state instead: autopilot on/off, who published last (desk, autopilot, nightly) and when.
- **The job strip** (the frame's bar, every page of the sport: `GET /nba/jobstrip`, `Sport.job_strip`): one thin line on
  the sport's running job, any slate's (its slate as a link, the job's name, status, seconds so far, the estimate's
  seconds left and the last line it logged), read every 4 s while one runs and every 20 s otherwise, so a job started
  on one page stays in sight on the next; a job that ended stays on the strip for 90 s (green done, red failed). The
  slate page's terminal has the log. **Everything this server runs is a job of the one runner**
  (`ivan.web.jobs.JobRunner`, records and logs under `data/nba/jobs/`): the scripts as subprocesses, queued one at a
  time, and a slate's refresh, pull from the laptop, restore and first load as in-process jobs (`refresh`, `pull`,
  `restore`, `load`: `JobRunner.begin` / `log` / `end`, started by `pipeline._begin`, closed by `_finish`), which run
  at once in their own thread and have no cancel. So the strip and the terminal are the two places a job is read, and
  there is no other progress display on a held slate.
- **A− fit A+**: the page size. **fit** (the default) scales the whole page so the team grid with its columns fills
  the window's width; A− / A+ set a size by hand. Remembered in this browser only.

## The slate view (pre-lock), top to bottom

The slate page **reads**. Nothing on it edits a projection: a team's minutes, pins and starter calls are on
its own page (below), and every edit there writes the team into the pool at once, so this page, the sim, the chooser
and the other desk all show the same numbers. You open a team only to map its minutes (the games strip's chips say
which: grey unmapped, yellow an open question, red changed since mapped) or when news breaks.

**The page has no banners.** What runs and what happened is read in two places: the job strip on the bar and the
**terminal** under the actions (`_nba_pipeline_status.html`): the running job's status and log on top, and under it
the desk's messages, newest last, each with its time (what a refresh found, the news it read, a **heads up** before a
run, a refusal such as "already refreshing the pool"; `Desk.flash.log`, the last 8 of 60 kept). The team page still
shows the answer to an edit next to the edit (the card's own line).

Under the actions, when it applies, a line reads **this pool is from HH:MM**: another held slate of the same day was refreshed
after this one and its pool carries DraftKings statuses this one does not (`Desk.sibling_changes`: the players of this slate
whose status differs on the most recently refreshed sibling, downgrades first, with a **Refresh DK** button). 2026-11-06:
the Turbo slate was last refreshed at 13:10 and kept Barnes questionable with 31 minutes while the main slate, refreshed at
18:40, had him OUT, and the Turbo lineups carried him at full exposure. The same players carry the flag on their team's
card ("OUT on the 18:00 slate's pool, refreshed 18:40 (here Q): refresh this slate", a bad alert when it rules him out).

1. **Games strip** (`_nba_games.html`, also at the top of every team page): one table above the actions, fixed column widths and row heights: each tip time heads four
   columns (away, home, spread as "DET -7.5" or "PK" for a pick'em, total), and row N holds every tip's Nth game
   (the strip scrolls sideways when the tips outgrow the row). Each team is a chip coloured by its
   map state (green mapped, yellow an open question, red changed since mapped, grey unmapped; a dot for news or for
   what the last refresh moved); a chip is a **link to the team's page**; a started game is faded. Its first slot
   is the **mapped** summary: teams mapped of the slate, the open questions, "good to go".
2. **Actions** (`_nba_pipeline.html`, re-rendered by every `/pipeline/<step>`), the steps of a slate in order:
   1 **Refresh DK** (free) / **Lines** (every game's spread and total, about 3 credits) / **Props** (about 12 credits a
   game plus the lines; confirm dialog); on a consumer a single **Refresh from laptop** pulls the laptop's pool in the
   background (the board shows "refreshing from the laptop…" and reloads when it is in). Every refresh
   reads the news too, and before the slate's lock rebuilds the public field and ownership when a public number moved
   (props arrived, a status changed: about 45 s more; at once when none did), so the ownership column always belongs to
   the public projection beside it. A **pub** pin typed on a team page does not rebuild them: the next refresh or sim
   does, or `scripts/nba/field_ownership.py` from a terminal (about 45 s). The field and ownership have no button, and
   neither has the optimal solve (`scripts/nba/optimal.py`). Every job reloads the page when it is done (the status
   poll that finds a job finished answers `HX-Refresh`; a failed job keeps the panel and its log on the screen).
   The **snapshot** is not a button either: Generate,
   Sim and the row take it themselves before they start (`ingest.capture_pool`: the capture rows the scorecard scores,
   source "ours", and the projections CSV, from the projection store, without projecting anything; values still typed
   into a grid are applied first), so the record is what the run was built on. From a terminal, `scripts/nba/snapshot.py`.
   2 **Generate**, 3 **Sim**, 4 **Choose**, and **2–4 in a row**: jobs (below).
   Under Generate's and Sim's knobs a **time estimate** re-reads as you type (`/pipeline/estimate?step=…`,
   `ivan.sports.nba.slate.job_time`, `scripts/nba/job_time.py estimate`): "≈ 4 min, done 18:52 · lock 19:00", from this machine's
   past runs of that step (seconds per unit of work: lineups per worker for generate, contests × sims × field cap for the
   sim and the late swap; a conservative default until a step has 4 runs), green when even a slow run leaves 5 minutes
   before lock, amber when only the expected run does, red when the run would end inside those 5 minutes or after lock.
   A red or amber run still starts; the terminal says **heads up** and why (nothing is refused). The late swap's deadline is
   the next tip. While a job runs its status line shows the estimate and the seconds left; the record it leaves carries
   the estimate and the work units, so the next fit learns from it (`scripts/nba/job_time.py fit` prints the model).
   **Knobs**: resting the pointer on Generate or Sim opens its knobs under the button (`_nba_knobs.html`; they stay open
   while the pointer is in them or a field has focus): generate's fresh pool, lineups, jobs, min salary, max salary per
   team, randomness, **sweep** (the request spread over several randomness levels with a lower floor at each,
   `generate_lineups.py --sweep`; [../nba/field-and-simulation.md](../nba/field-and-simulation.md)), min fpts frac,
   player min fpts; sim's sims and field cap. A button sends only its own knobs
   (2–4 in a row sends both); the desk keeps every knob it was last sent, seeded from `config/nba.json`, and the jobs
   read them through `data/nba/jobs/desk_config.json`. Choose has no panel knobs: they are set per contest in the
   contests section, a blank one is the desk default (the slate book). **Slate book** beside Choose (its one knob under
   it: the bankroll in dollars, blank = read from our results, `scripts/bankroll.py`; a figure in
   `config/nba.json → choose.bankroll_dollars` or typed here pins it) chooses the whole slate as one book from the
   entries file alone, the per-contest knobs unused (`scripts/nba/choose.py --method slate
   [--bankroll-dollars B]`, [../nba/field-and-simulation.md](../nba/field-and-simulation.md#choose-contestchoosepy-contestexportpy)).
   5 **Late swap** opens the late swap view. Contests of the entries file that are the same contest (same entries, fee,
   payouts: the evening's identical single-entry contests) are simulated once and the result copied to the others
   ([../nba/field-and-simulation.md](../nba/field-and-simulation.md)).
   Under the steps (the producer only; a consumer has the header's one stamp): when each input was last fetched (props, DraftKings, starters, projected; amber when old), when
   the news was read, the slate's lineups and how many candidate results the sim left; then **the terminal** (the job's status and log, the desk's
   messages), the exports and the latest picks (per contest the picks' mean ROI on the rows the chooser ranked on, with the sim's own number in grey beside it, their cash rate and the book's median and chance of a loss).
3. **Contests** (folded once the entries are on file): **Upload entries CSV** (the DraftKings entries export, saved as
   `data/nba/input/entries.csv`; the page reloads), every contest of the file with its fee, field and our entries,
   checked against the loaded slate (`historical_contest_information`): green the loaded slate, red another slate's
   (the sim skips those contests and says so in its log, `contest.simulate.simulate_entries`), grey not stored yet
   (checked when the sim starts, one DraftKings lookup). Each contest's **choose** cell sets the chooser's knobs for
   that contest alone (method slate / greedy / portfolio, cash, roi, diversity, bankroll, the slate's bankroll in dollars; blank = the desk default from `config/nba.json`, shown greyed, the bankroll's blank = read from our results). They save
   as they are typed (`/contest/<id>/weights` = `scripts/nba/contest_weights.py set <id> knob=value`) into
   `data/nba/input/contest_weights.json`, and Choose passes that file as `--weights-json`, so a contest's own knobs
   win over the defaults.
4. **News** (below): the slate's questions and outs; a name opens the team's page, where the call is made.
5. **Players** (below): every player of the slate with his row and his exposure; loads after the board.

Hover popups (a projection's stat lines, a player's last ten box-score games with an `S` in the `st` column for a game he started and a red `DNP` row for a game he dressed and did not play) open after a short pause on the cell, beside it
rather than over the rows below, and close as soon as the pointer leaves the cell; the cell and its row are marked
while one is open.

## The team page (`/nba/<day>/<slate>/<TEAM>/`)

A held slate's team on a page of its own, reached from a chip in the games strip, a name in the news table or
the players table, or an old `/desk/?open=TEAM` link. The bar reads **Ivan › NBA › day › slate › TEAM**; **‹ slate** and
the bar's slate go back; **the other side** opens the opponent's page; the **games strip** heads the page as on the
slate page, the page's own chip outlined, so any other team is one click away. The page shell renders at once and the card
(`GET /team/<TEAM>`, `_nba_side.html`) loads into it, as the board does on the slate page. Tonight's game heads the
card: tip, countdown, the line ("DET -7.5 · O/U 228"; "no line" until Refresh lines or Refresh props fetches them).

**The market rates follow the books.** On each request (at most every 20 s) the desk looks whether the odds table moved
since this slate's market rates were built (a props fetch, for this slate or another of the day: the table is shared); when it
has, the rates are rebuilt past the status cutoffs and the teams whose means moved re-projected (`Desk.follow_odds` =
`ingest.ensure_market_rates`, about a second a team; the card says who). A publish does the same before it projects. Before 2026-11-07 the rates were a snapshot taken at the slate's own
refresh, and a slate projected the night on means a later fetch had replaced in the table.

**Every edit on the page writes the team into the slate's pool at once** (`Desk.reproject` = `ingest.project_team`: the
team's mapping, then its game drawn again in the World, both teams' `nba_player` rows and store records, about a second
and a half): a pin, a starter call, Map, a scenario, Simulate team. The opponent's card moves with it (its
rebounds, steals and blocks come off this team's misses and turnovers). Leaving the page loses nothing and there is nothing to publish afterwards. The page stays open while the
slate's jobs run and while the slate refreshes (edits wait for the refresh; a job never blocks a page). The card's alert score
(bad 10, warn 3, info 1) colours its frame:

| Level | Fires when |
|---|---|
| bad | a rotation player is OUT or scratched ("out, frees N minutes"); a fresher sibling slate of the day has him OUT ("OUT on the 18:00 slate's pool, refreshed 18:40 (here Q): refresh this slate"; another status difference is a warn); dnp-prone, deep bench projected like a rotation player, impossible band, distribution suspect |
| (flag) | **cut-prone: N% of nights under 8 min**: a 10+ minute row whose own cut rate is 30% or more; the World draws those nights; a named starter is exempt |
| warn | a new starter or a benched regular; the market disagrees with history ("market ..."); a questionable rotation player; new team / above recent maximum / market implies other minutes / no history for a 10+ minute player; a 24+ minute player left with no minutes in the rotation; no Rotowire lineup or an unconfirmed one inside 75 minutes of tip |
| info | minutes far from history for a 12+ minute player; the available roster's history minutes far from 241; rotation depth notes; unpriced rotation players |

The flags come from `ivan.sports.nba.backtest.validation.review_team`, the same ones `scripts/nba/validate.py review` prints.

### One view: the card is the simulation

There is one view of a team. Every edit re-projects the team and draws its game again in the World (`Desk.reproject`,
config `projection.n_worlds` worlds, both teams at once), and everything on the card reads that one draw from the
projection store: the heatmap, the drawn numbers, every hover's distribution. Nothing runs in the background and
nothing is painted.

The **World** line above the grid: worlds drawn, the drawn total and margin beside their lines, how often this team
wins, how often the game ends 20 or more apart, overtime, the team's fantasy points (the plan's beside it), and
whether the optimal lineups are solved (`scripts/nba/optimal.py`; the desk has no Solve button and no column for the result).

Rows: starters first, then the players who are out, then the bench, minutes descending; the available players the plan
left at zero or you dropped sit as blank rows with `plays 39% · 8 min`, the World's fringe (the + beside a dropped name restores him). Per player:
status, Rotowire starter mark, history minutes (and the last games), the plan's minutes with the World's drawn band,
**fpts** (the World's) and **pub** (the public projection the field plays to), DK FPPG,
salary, the rate source (market or history), the ownership, the market-implied minutes for
priced players, the flags.

The grid's columns, right of the 48 minute cells, are only what the draw reads or what came out of it. Every box moves the
simulation; a number that did not (the seven per-stat columns, the two per-$1k value columns, the optimal share) is not a
column. What you tell the simulation: **min** (his minutes, a pin box; for a man with props the box moves his drawn minutes, the
heatmap and his teammates, and his own fantasy points stay on the props: the box's hover says so; hover for the minutes the World drew over his own games, the same chart
as a stat's, with the set minutes as a dashed line on it; its head line reads the set minutes and the books', and under the chart one line has the drawn median, the 10-90 band and the share of worlds he plays, a second how often he sits a night he is available; then his recent games with a DNP row in red), **book** (the minutes the books price him for tonight, `projection.book_minutes`: a minutes market where one is posted, else his points, rebounds and assists lines over his own per-minute rates; the best single read of his minutes, mean miss 4.1 against 4.9 for the model. Amber when it sits 3 or more from the min column; the hover says what each stat implies; a click puts it in his min box, to be applied by Refigure like a typed number; blank when fewer than two of the three are priced; `Desk.book_minutes_of`), **max** (the most regulation minutes he may play tonight: the stint draw takes him off for good once he reaches it, overtime is played on top. Grey = the ceiling the draw reads from his minutes, `gamesim.stints.minute_caps`, [../nba/field-and-simulation.md](../nba/field-and-simulation.md); type a number for a minutes restriction and it is his, whatever the table says and with config `gamesim.minute_cap` off. His min stays the middle of his night, so a max at or just over the min has him play almost exactly the max in every world: the box turns amber and the hover says to lower the min a few minutes under it. `Desk.cap_of`, override `cap` → `nba_player.min_cap`), **play%** (the share of the worlds he gets on the floor tonight: grey = what the last draw gave him, his cut history, his status and the stint draw together; the hover adds his own rate of sitting a game he was available for, [projections.md](../nba/projections.md); type a number to say otherwise, 100 = he plays tonight, and on a zero-minute row the chance he gets his few minutes, 0 to take him out of the draw; `Desk.team_rows`' `play`). What came out: **fpts** (the World's mean ± sd over the worlds the game was drawn in; under it, for a
man the draw sits in 5% or more of the worlds, `N when he plays · sits X%`: his mean over the worlds he gets on the
floor, which is the number his props, the public number and a typed fpts are set against; hover for each
of the seven stats as planned and as drawn, the books' line and mean, the 10-50-90 of his night, the plan's total), **sim** (the
number the generator, the contest sim and the late swap use, greyed in the box: the World's mean pulled toward **pub** by
config `projection.public_weight`, the hover says from what to what; a number typed here is used as is, never pulled, and is
what he scores when he plays: his play% takes its share off his mean), **pub** (the hover says where the number came from: the props, the props with a
missing market filled, our own projection for an unpriced starter, or history alone; a number typed here builds the field and, through `projection.public_weight`, moves **sim** on the same Refigure), **own**. The foot row adds the
minutes and the fantasy points up for the team (fpts: the World's, the plan's in the hover). The **min** total is what the
team is asked to play: the rows' minutes, with `+N` beside it for what the zero-minute men are expected to take (each one's
few minutes x his play%). The two together should be 240; red when they are not, and the hover says the factor the World
will scale every man's minutes by (rows 240 + 22 from the fringe: every pin x 0.92). Bring it back by lowering minutes or
typing a zero-minute man's play% down.

The **min** and **fpts** cells carry a hover. **Hover**: a chart, **his games** (blue: the share of the games he
played this season at each value; last season's are added when he has under five) against **ours tonight** (orange: the
share of the World's worlds at each value) as side-by-side bars over the same bins on one axis, the books' consensus
line dashed across it. **The y axis is the same on every chart**, 0 to 50% (`rows.CHART_YMAX`), so a bar's
height means the same from one player or stat to the next; a taller bar (blocks at 0 for a guard) stops at the top with
its share written above it (the min and fpts charts fit their tallest bar instead, the bins being wide). Whole values, binned in equal steps once the range passes 16 bars; the
last 1% of our worlds is left off so a far tail does not squeeze the bars. The hover takes no pointer, so the numbers are
in the legend: how many games, each side's mean and the minutes it came in. A box with a hover carries no tooltip of its
own (it sat on top of the hover): what the box holds and what typing in it does is the hover's last line. The two charts come from the same worlds
(`GET /team/<TEAM>/props/<player>/minutes` and `.../fpts`, `Desk.draw_hover`): his games' minutes against the drawn
minutes (the record's `minutes_dist`), his games' fantasy points against the drawn ones (from the record's 101
quantiles, so a hand **sim** pin moves the chart with it), with the draw's numbers under it (fpts: mean ± sd,
10-50-90, and the share of worlds at five fantasy points per $1,000 of salary) and no books; their y axis fits the
tallest bar, the bins being wide. Under each chart are
his recent games as a table (`Desk.stat_games`: date, team, started, minutes, what he put up, the
team's margin) with the shaded lines and their reason: struck through with diagonal lines = a regular absent, or a regular who left the game early (a 24+ minute man whose last exit was 12 or more minutes before the end, before garbage time, at under 60% of his usual minutes: `projection.rotation.game_context`, terminal `scripts/nba/game_context.py`); red = a blowout. The table is **his team's last
games whether he played them or not** (`Desk.recent_games`): a game he sat reads **OUT** in red (not available: the
league's list in `nba_sat` with its reason beside it, or he is in no box score of the game) or **DNP** in grey (on the
active list, not used) where the minutes would be. The games are his own box score rows plus the games of the team he is
with now that he is in none of, from his first game with that team on, so a man hurt for three weeks shows the games he
missed and a man traded in does not show the team's games before him. The chart draws the games he played among them. Our distribution is recorded when the game is drawn
(`projection.worlds.stat_shares`, the store record's `stat_dist`); a team projected before this was recorded shows his
games alone and says so until any edit or refresh projects it again. The hover is fetched the first time the cell is
hovered (`GET /team/<TEAM>/props/<player>/<stat>`, `_nba_props.html`; about a second the first time after the odds moved, then at once),
so the card itself and Refigure stay quick. A line the book posted before the player was last downgraded (to an out status, or out
of the starting five) is struck through in the books' row and the header says how many are set aside and when he moved: those lines priced his
old role and the projection does not read them; an upgrade never sets lines aside and one back out of a downgrade counts them
again (`changes.mark_status_changes` at the refresh, `touch_status` on a hand starter call; [../nba/projections.md](../nba/projections.md),
Market rates).

The per-stat hover of one stat (`GET /team/<TEAM>/props/<player>/<stat>`, `Desk.stat_hover`: his games against ours with the books' line and each book's price) is still served and no cell of the grid opens it. A stat total pinned earlier (a `points` ... `turnovers` column of the overrides file) is still read by the projection; the grid has no box for it, so clear it in the file or with **Clear**.

What a typed minutes number goes through, in plain words (the code-level version of the same path is in
[../nba/projections.md](../nba/projections.md#one-edit-traced-through-the-code)):

![What happens to a minutes number you type](../nba/figures/minutes_pin_overview.drawio.svg)

Inputs on the row:

- **minutes** pins (0 scratches); **max** (1 to 48); **play%** (0 to 100); **fpts** (sim) pin; **pub** pin; blank unpins. Saved to
  `minutes_overrides.csv` at once (columns `minutes, fppm, min_low, min_high, starter, fpts, pub, play, cap, points, rebounds,
  assists, fg3m, steals, blocks, turnovers`; from a terminal, edit the file and run `scripts/nba/project.py --team TEAM`); the team re-projects and is written to the pool (`/team/<TEAM>/pin`;
  **Refigure** and the pipeline buttons send every typed box the same way). The older **fppm** pin (every rate scaled
  together) and the per-stat totals are still read from the file and noted in the fpts hover; the grid has no box for them.
  A player has one row in the file, under his NBA name key (`ivan.sports.nba.names.normalize_name`: no Jr / III):
  the desk's routes, `Desk.set_override` and `write_overrides` all take a name to that key and fold any other spelling
  into it, so clearing a call clears the player (2026-11-13: `jaime jaquez` and `jaime jaquez jr` were both on file
  and his starter call could not be cleared).
- **starter** toggle (`/starter`): the hand call; a call that benches him sets his props posted before the click aside, one
  that starts him counts them again (the market rates are rebuilt before the team re-projects; `ingest.refresh_market_rates`).
- **Refigure** (`/refigure`): re-run the team's projection now with the current pins (the mapping, then the game). When a pub box changed, the public projection is written to the pool and the team is drawn once more on it, so **sim** shows the pull at once.
- **Simulate team** (`POST /team/<TEAM>/simulate`, with the sims box, 250 to 20,000; terminal
  `scripts/nba/project.py --slate DG --team TEAM --worlds N`): draw the team's game in that many worlds from the pins as
  they stand and write it as the team's projection (`Desk.reproject` with `n_worlds`). The grid, the drawn numbers and
  every hover are these worlds until the next draw; a Refigure or any other edit draws at config
  `projection.n_worlds` again. Numbers typed and not yet refigured are not applied by it.
- **Clear** (`/clear`): drop the team's pins and grid.

**Minutes open** (the amber line over tonight's grid, and a badge on the row with a stripe at its left edge): the players whose
availability is not what it was at the team's last game or at the last refresh of this pool, which is where tonight's
uncertain minutes are (`Desk.status_moves` = `ivan.sports.nba.slate.changes.status_moves`; terminal
`scripts/nba/status_moves.py [--team XXX]`, which has no memory of the last refresh). **NEW OUT**: he played the last
game and is out tonight, with the minutes he played; the line adds these up as "min freed", and his row stays in sight
instead of folding away with the other out players. **BACK**: the league's feed listed him out for the last game
(hurt, resting, away: `nba_sat`; a G League assignment or a coach's inactive is not counted) and he is not out tonight.
**NEW Q**: he played the last game and is Q, GTD, D or P tonight. **MOVED**: his status changed at the last Refresh
(the same diff as "since the last refresh" below) and none of the others says it; a player with one of the others whose
status also moved at the refresh carries both. Each hover says from what to what.

**History** (the select in tonight's bar: last 5, 10, 20, or this season; 10 at start): how much of a player's history
every hover on the page shows, the bars of each chart and the rows of the table under it being the same games
(`POST /team/<TEAM>/history-games`, `desk.rows.HIST`). A view setting of the running desk, one for every slate and
team; it changes no number the pipeline reads, so it has no script. The card it was changed on redraws at once, another
card on the page at its next redraw.

**Without** (beside the history select; `POST /team/<TEAM>/history-without`, `desk.rows.WITHOUT`; terminal
`scripts/nba/games_without.py --team TEAM --out "NAME" [--out ...] [--player NAME]`): tick the players who are out and
Apply. Every hover on the page (the bars of each chart and the rows of the table under it) then reads only the team's
games none of them played, the history select counting back through those games (`Desk.without_filter`; a man with no
minutes in the box score counts as not playing; a named man's own hover is left whole). The played-game panel opens on the
most recent of those games and says how many there are; when no game matches every man it says so, shows the latest game,
and offers a button for the nearest smaller set (one man left out of the condition at a time, newest first:
`projection.rotation.find_without`). Picking a game in the panel's own list still shows that game. A view setting of the
running desk, per team; no number the pipeline reads changes. Clear unticks everyone.

**Since the last refresh** (top of the card): what the last Refresh moved for the team (`ivan.sports.nba.slate.changes`,
returned by `ingest.run_ingest` and printed by `ingest.py`; a consumer's Refresh diffs its pull): statuses, players
into or out of Rotowire's five and a confirmed lineup, players added to or dropped from the pool, projections that
moved 3+ points, new headlines. The team's chip in the games strip gets a blue dot with the list on hover.

**Notes** (`/team/<TEAM>/note` = `scripts/nba/notes.py set|clear|list`, `ivan.sports.nba.slate.notes`): the pencil beside a
name on tonight's grid asks for a note on that player (blank clears it); it turns amber when he has one, hovering shows
it, and the card lists the team's notes with a clear button. A note belongs to the slate it was written on (draft group
and day): it shows only while that slate is loaded, a past day restored from its archive included, and stays until
cleared. The slate's scorecard lists the notes that stood at lock beside how each player went
([../nba/validation-and-backtests.md](../nba/validation-and-backtests.md)). Each machine keeps its own (the table is not in the feed).

What is unusual about tonight's game (rest, a regular starter out, a changed five, a blowout spread) and the draw check (a
player whose worlds say something the page does not) are not on the card; both run from a terminal:
`scripts/nba/considerations.py [--team XXX]` and `scripts/nba/draw_check.py [--team XXX] [--warn]`
(`ivan.sports.nba.slate.considerations`, `ivan.sports.nba.projection.checks.draw_checks`).

The **rotation grid** (`_nba_rotation.html`): players × 48 minutes, a heatmap. Each cell is the share of the World's
worlds the player is on the floor in that minute (the store record's `cover`, `Desk.drawn_of`), drawn as a bar from
the bottom of the cell as tall as that share, so a row reads as a silhouette: full = always, empty = never (under 2%).
The bar's colour is the band, to tell on from off at a glance: navy = usually on (80%+), blue = sometimes, pale =
rarely (under 20%); the key is in the grid's bar and the exact share in the cell's tooltip. The foot row is
the number on the floor each minute (five). It is read-only:
the rows follow the minutes in the **min** column (type a number, **Refigure**) and the starter calls, and the World
decides when each man plays (config `gamesim.rotation`). A player the plan left at zero is a blank row, with low pale
bars where the World plays him anyway. A team with no draw on record yet shows a blank grid and says so until it is
simulated (**Simulate team**, or any edit). **Map** (`POST /team/<TEAM>/map`, `Desk.map_team`; terminal `scripts/nba/mapping.py --slate DG
--map TEAM`) pins every player with minutes at the minutes he shows and records what the team was mapped against;
**Clear pins** (`/rotation/clear`) drops the mapping and every minutes pin on the team; **drop** (the × beside a name,
`/rotation/drop`) gives a player no minutes, **restore** undoes. A player the mapping counted on ruled OUT (a DK status on a
refresh, a scratch call), or a five that comes in differently from the five it was mapped with (Rotowire's lineup with
the hand starter calls, a full five against a full five), voids the mapping on its own (`ivan.sports.nba.slate.mapping`,
`Desk.void_if_stale` before every re-projection, `ingest.void_stale_mappings` inside the refresh; `scripts/nba/mapping.py`):
the record and the team's positive minutes pins go, the model's minutes for the new pool and five show, the card says so and
reads unmapped; the old mapping is kept as a scenario assuming what it assumed ("Johnson in", "Hauser starting"), so it comes
back on its own if the news reverses. A five that comes in as mapped changes nothing. The refresh note and the team's dot
carry it ("mapping void: the lineup came in differently (-Hauser +Pritchard)"). On a played game's grid, spot colours mark
the slot each player held (the lanes under it name each spot's holders; there is no separate key) and a digit in a
cell is that player's n-th foul in that minute. A played game's **min** column is what the player played, overtime
included: his stints added up in seconds, the box score's number and the one in the minutes hover
(`projection.rotation.last_game_grid`); the cells only approximate it, each stint edge being rounded to a whole minute
and overtime having no column (the cell's tooltip says how much of it was overtime). Under the players who played, past a
dashed line, the played game lists **who sat it**: first the **usual starters** among them (a filled red **STARTER OUT**
or **STARTER DNP**, the name in bold on a red wash; the bar above the grid names them too, "starters out: ..."; a usual
starter started half or more of the games he had played for the team that season before this one, two at least:
`projection.rotation.usual_starters`), then the men who were available and not used (a grey **DNP**), then
the men who were out (a red **OUT** with the reason: the injury as the league listed it, "two-way, not active", "on G
League assignment"; two-way and assigned players last), as blank rows with no minutes; a long reason is cut short in the row and whole on hover. They come from the league's box
score feed (`nba_sat`, `data_fetch.sat.game_sat`; terminal `scripts/nba/sat.py show --game-id ID --team XXX`, filled by the
nightly or `scripts/nba/sat.py fetch`); a game not fetched yet shows none. These rows are never struck through for
tonight's status: the hover on the name says when such a player is also out tonight. Tonight's foot row adds the
minutes up under `min` and, under `proj`, adds up the team's projected fantasy points beside its trailing average.
Rookies carry a purple **R** badge with their games played this season (`R4`) and a purple edge on the name, on
tonight's grid and on a past game's alike (`Desk.rookie_of`). A rookie is a player whose first NBA season is this one
in nba_api's all-players list (`ivan.sports.nba.data_fetch.experience`, fetched by the nightly or `scripts/nba/experience.py
fetch`), matched by name without suffixes, then by last name on his team; a name the list lacks is a rookie when no
NBA game is on file before this season.
The past-game dropdown lists the team's games with stints, this season then last: each option reads the date, the opponent, the final from the team's side (`W 112-105`) and how many of that night's five had not started the team's previous game (`2 new starters`; the oldest game in the list is compared with the game before it; blank when either five is unknown) (`projection.rotation.game_scores` / `starter_changes`). The default is the latest game.
**Shaded games** are the ones that are no picture of the usual rotation, so the games worth reading for tonight stand out as the unshaded ones (`Desk.game_context` = `projection.rotation.game_context`; terminal `scripts/nba/game_context.py [--team XXX] [--last N]`): **struck through with diagonal lines and greyed = an injury** (a regular did not play: he had averaged 24+ minutes over at least three of the team's five games before it, `absent_regulars`; or a regular left early and played under half his season's minutes): still readable, not where the eye goes. **Filled red = not close** (six or more minutes of garbage time by the stints, or a final margin of 20 or more). **Both = red under the lines.** In the dropdown, whose options take a colour but no pattern, a struck game is greyed and starts with a slash. The option's line says which ("blowout +33", "no Cunningham, Duren", "Duren left early"), the picked game's reason is written beside the dropdown, and the same shading is on every player's recent-games hover (the minutes cell here, the hist cell of the players table; `_nba_recent.html`), each line with the team's final margin and the reason; a player's own absence does not shade his own line. Overtime is named and not shaded. The thresholds are constants in `projection/rotation.py` (`BLOWOUT_MARGIN`, `GARBAGE_SHADE_MIN`, `REGULAR_MIN`, `REGULAR_LOOKBACK`, `REGULAR_PLAYED`, `GONE_EARLY_SHARE`). On the game's grid those starters carry a blue **NEW** badge (`new_starters`). The panel has no header line: the dropdown names the game.
**vs our grid** (a box in the past game's bar) lays what we projected for that game over what was played, as the backtest
view does under each team: our grid for that day is the one drawn on the desk that day (`data/nba/days/<day>/edits/rotations/`),
else the archive's grid rows at that day's lock (`backtest.slate.grid_for_day`); blue cells were on the floor in both,
orange played but not in ours, hatched in ours but sat, a player we projected who did not play is a DNP row, the minutes
column reads played / ours, and the bar gives the share of the 240 player-minutes on the floor in both and where ours came
from (`Desk.overlay_ours`, `/rotation/game` with `overlay=1`; the box stays on across the dropdown's games).
The past game's grid sits right under tonight's, always open, with no header of its own (the dropdown names the game).
It has two small rows above the minutes: each team's running score at the end of every
3 minutes, the team's own row green while it leads and red while it trails; the team, home/away and the final sit at the
right end of the rows, past the minutes columns,
and the score at each minute on hover (`Desk.score_strip` = `pbp.game_score`, the stored play-by-play, no fetch;
overtime folds into the last cell like the grid; no rows when the game's feed is not on disk).

Late news is made with the row's own controls: the × beside a name drops a player who is out, the **st** cell makes
the man replacing him the starter; the sim, choose or late swap is then run from the pipeline. **Scenarios**: save the team's edits under a name, activate,
delete (`/scenario/*`); the one whose assumptions hold activates itself when the facts move.

Each card lists its open questions with the latest news on file (headline, source link, first seen).

## Players (view `players`)

The whole pool as one sortable table, read only, by ownership: team, position, salary, status, minutes,
proj, value, ownership, flags. A name or a team opens the team's page. The fpts filter applies.

## Backtest (view `backtest`, `/?view=backtest&dg=<draft group>`, `_nba_backtest.html`)

A past slate, drilled into one level at a time (the routes are `ivan.web.nba.backtest`); the desk's working tables are not
touched. Each level shows only what belongs to it:

1. **The slate** (`?view=backtest`): its games, one row each. Everything else of the slate is folded under them.
2. **One game** (`?view=backtest&game=<AWAY-HOME>`): both teams as published at the tip, as the game simulation draws them
   from the tip record, and as played, with the draw's inputs open to change.
3. **One player** (a name on the game's page): his drawn distributions against what he did.

Terminal: `scripts/nba/backtest_game.py --slate N [--game AWAY-HOME] [--player NAME]` for the three levels
(`ivan.sports.nba.backtest.game`), `scripts/nba/backtest_slate.py --draft-group N | --date YYYY-MM-DD` for the money and the
player table (`ivan.sports.nba.backtest.slate`), `scripts/nba/backtest_field_dist.py --slate N [--contest ID]` for a
contest's real field against the sim's (`ivan.sports.nba.backtest.field_dist`). The slate's first screen, top to bottom:

- **The head**: the day, the slate, its lock.
- **The readiness strip** (`_nba_bt_fetch.html`, `GET /backtest/fetch`; a held slate only): the state the calendar colours
  the day with (`ivan.sports.nba.backtest.readiness.slate_status`: **ready** when every team's box score and, where we
  played, every contest's final export are on file; **failed** when a fetch failed; **pending** otherwise) with the reason,
  and on the laptop two buttons for what is missing, each a job: **Fetch box scores** (`POST /backtest/fetch/boxscores` =
  `scripts/nba/nightly.py --max-games 40`: the season's box scores not yet stored, this day's among them, then the
  scorecards and the play-by-play; off when every team is on file) and **Fetch standings** (`POST /backtest/fetch/standings`
  = `scripts/nba/standings.py --slate N scrape`: the final export of every contest of ours on this slate and the largest
  public ones, through the logged-in Chrome; off when every contest is scored, and on a desk without the login). The strip
  polls while the job runs and the page reloads on the new data when it is done. The morning after a slate, with the box
  scores and the standings not yet in, this is where they are fetched from.
- **Games** (`ivan.sports.nba.backtest.game.overview`; `scripts/nba/backtest_game.py --slate N`): one row per game, by tip:
  the books' line in the tip record (the home spread, the total), the final, how far the total and the home margin landed
  from the line, each team's fantasy points published → scored, and over everyone projected to play or who played, how
  far our minutes and fantasy points were off (mean absolute error) and the bias, the three largest misses (8 points or
  more), and whether the game has been drawn here (`yes`, or `edited` when an edited draw is on file). Each game is judged
  on **its own tip record** (the newest at or before its tip), the same numbers its page calls published, so a player
  ruled out between the slate's lock and his game's tip is not a miss. The line above the table sums the slate. A row
  opens the game. A slate without tip records (not held here, or archived before 2026-10-23) lists its games from the
  scorecard's projection at lock and cannot open them.
- **Three folds** under the games, closed by default and built only when opened (`GET /backtest/fold/<money|rerun|players>`,
  `_nba_bt_fold.html`; the slate's backtest behind the money and the players takes about five seconds the first time and
  is kept two minutes; `?open=money|rerun|players` in the address opens one on load): **Money** (the tiles and the
  contests), **Whole slate, current code** (the rerun block) and **Every player** (the table). They are described next.
- **Tiles** (the Money fold): net and ROI, winnings on fees, entries cashed, the sim's claim (the chooser's ROI for the same entries,
  fee-weighted; red when it claimed far more than happened). The money (the tiles, the contests and their panels) shows
  **on the laptop only**: a consumer desk (the server) gets a line saying so and keeps the players. The same numbers,
  summed per day and over the season, are on the NBA picker and the Ivan home tile ([README.md](README.md#the-money));
  `ivan.sports.nba.backtest.results` makes them for all three.
- **Contests** (the Money fold): fee, field, our entries found, best rank, cashed, the cash line, won, net, ROI, the claim, the share of
  the field duplicated, where the points came from. Our entries are the ones under our DraftKings user name plus the Entry
  IDs in the upload files the desk wrote (`chosen_entries.classic.*.csv`, `lateswap.*.csv`). A contest is scored only from
  a **final** standings export (every game over, no LOCKED slot, `standings.export_is_final`): DraftKings' own points,
  ranks from them, ties sharing the payouts of the places they cover (the payout table). A contest whose newest export is
  the late swap's mid-slate fetch (every not-yet-tipped player reads LOCKED, ours included) or that has no export is listed
  **unscored**, greyed, with what it cost: it is not in the tiles, and the line under them says how many and the fees until
  Fetch standings brings the final export. Nothing is rescored from the box scores (2026-11-04: eleven such contests scored
  on one to four visible players read as a $28.86 loss on a slate that made $194.82; the rescore of final exports also
  differed from DraftKings' points by $46 across the slate).
  **A row opens the contest's panel** (`GET /backtest/contest/<id>`, `_nba_bt_contest.html`,
  `ivan.sports.nba.backtest.slate.contest_detail`): the contest-level data only, player performance being the table
  below. Its tiles (net and ROI, cashed and best rank, the chooser's claim with its time and method, the **payout curve**:
  what 1st, 2nd, 3rd, 5th, 10th ... and the last paid place got), the places paid, the cash line, the winning score, the
  duplication; **our entries** in it, best first (rank, points, payout, copies of the lineup in this field, the sim's ROI for
  the lineup at choose time: chooser runs from 2026-10-29 keep it per lineup, matched through the chooser's upload file, so
  a late-swapped entry shows its claim at choose time, and the lineup); **the field**: every player this field owned, by
  ownership (DraftKings' %drafted in this contest), our projected ownership at the first tip (red when the field had 10+
  points more than we projected), our share of our entries in this contest, **lev** = the field's ownership minus ours (red
  when the field was 10+ points heavier on him than we were, green the other way), points projected and scored.
  Between the tiles and those two tables, **the field's lineups** (`GET /backtest/contest/<id>/field`, `_nba_bt_field.html`,
  `ivan.sports.nba.backtest.field_dist.contest_field_dist`; terminal `scripts/nba/backtest_field_dist.py --slate N
  [--contest ID]`), loaded once the panel is open: the contest's real field (its derived field, from the final export)
  against the field the sim drew for this contest (the newest sim run's `output/sim/<stamp>/contest_<id>.npz`), every entry
  counted, as six charts of two bars a bin, real (orange) beside predicted (blue): salary used, projected points (our last
  projection before lock), summed ownership (each player's ownership in the real field, for both), points scored (the
  real field's are DraftKings'; the predicted lineups are scored with what the players did; the dashed line is the cash
  line), copies of the lineup (both fields cut to one size) and the most players from one team. Under each chart the mean
  and 10-50-90 of both and **gap**, the share of entries that would have to move to another bin for the two to match; beside
  the charts the ten players whose ownership in the predicted field was furthest from the real one. A contest the sim did
  not run here, or without a derived field, says which of the two is missing.
- **Current code** (the Whole slate fold; `_nba_rerun.html`, `ivan.web.nba.rerun`; terminal `scripts/nba/rerun_slate.py --slate N [-n 1000]`):
  what the game simulation on this checkout says about the slate, drawn from its **tip records**, every game from its
  own (the pool, grid rows, props and lines as the desk had them just before that game tipped: the newest record at or
  before its tip, `backtest.rerun.record_by_game`; [../nba/data.md](../nba/data.md)) with the
  history cut at that day, against what happened. There is no tip to pick. **Rerun with the current code** queues the
  script as a job with the sims count typed in the box (100 to 5,000; a few seconds per 500 sims per game); the block polls while it runs and shows the newest record on file (its commit and time). Then: the
  **layered scorecard** (possessions, points and margin, minutes, attempts, makes and outcomes, fantasy points: the
  drawn mean's MAE and bias, the share of actuals inside the drawn 10-90 band, the mean percentile of the actual, and the
  same error for what was published at the tip or for the line), the **games** (line → drawn → actual for the total and
  margin, possessions, garbage time and overtime shares, and the factor by which each team's attempts were scaled to meet
  the line: below 1 means the pool projected more points than the line allowed), and **per team every player** (one
  folded line per team with its published, drawn and actual fantasy points; a team opens on a click): minutes
  and fantasy points as published → drawn → actual, the chosen stat's drawn mean and actual, and the drawn
  **distribution** of that stat as bars (the 10-90 band shaded, the actual's bin dark with a red mark) with the
  percentile the actual fell at (red under 10 or over 90). The stat select (fantasy points, minutes, points, rebounds,
  assists, threes, steals, blocks, turnovers, attempts, free throws) re-renders the block. Records live under
  `data/nba/slates/<dg>/rerun/<stamp>-<commit>/`; a slate archived before 2026-10-23 has no tip record and the button says so.
- **Players** (the Every player fold): a row of **team chips** (projected → scored fantasy points, the grid agreement), then **every player of
  the slate in one sortable table** (`_nba_bt_rows.html`, `flat_table`), the most points scored first: team, position,
  salary, the lineup at lock (S confirmed starter, s expected, b bench), minutes and fantasy points projected (our last
  capture before lock) → played, the miss, the value as played (points per $1k), our share of our entries, the field's
  ownership (DraftKings' %drafted in the largest contest), our projected ownership at the first tip, **lev** (the field's
  ownership minus ours), the desk's note that stood at lock. DNP rows grey, priced rows green. A chip or a team cell opens
  the **team's panel** (`GET /backtest/team/<TEAM>`, `_nba_bt_team.html`) above the table: the team's totals, **the game
  as played over our grid** (the grid drawn on the desk, `slates/<dg>/edits/rotations/<TEAM>.json`, else the grid rows
  the archive kept at the tip, `rotation_cells`, kept from 2026-10-29 by `archive_at_lock.py`; each minute marked on the
  floor in both (blue), played but not in ours (orange), or in ours and sat (hatched); the share of the 240 player-minutes on the floor in both) and
  the team's rows with the same columns, and **open the game →**, the link to the game's own page (below: both teams laid
  out like the pre-lock team page). No team is open until it is asked for. The same overlay is on a live slate's team page, per past game (the last-game
  panel's **vs our grid** box).

### One game (`?view=backtest&game=<AWAY-HOME>`, `_nba_bt_game.html`)

`GET /backtest/game/<AWAY-HOME>` (`ivan.sports.nba.backtest.game.view`; `scripts/nba/backtest_game.py --slate N --game
AWAY-HOME`, or one of its teams). Only this game: the head (tip, the line, the final, a chip per game of the slate, **‹
games** back to the slate), then one card per team, away first. The game is **drawn by the game simulation on this
checkout from the game's tip record** (the pool with its minutes, grid rows, scratch and cut chances as the desk had
them; per-minute rates rebuilt as of that day; shooting profiles, foul rates and paces cut at the day: the same inputs
as the whole-slate rerun, one game of them). The first time a game is opened it is drawn at once (about 15 seconds the
first time a day is opened in a server process, a second or two after that) and the draw is kept in
`data/nba/slates/<dg>/backtest/<AWAY-HOME>/base.json`.

Each team's table is the pre-lock grid read backwards. Per pool player who was projected or played:

- **the grid**: tonight's heat cells (a bar as tall as the share of the drawn worlds he is on the floor that minute,
  navy 80%+, blue, pale under 20%) with what was played laid over them (the stored stints): **a minute he played** keeps
  the solid bar and the rest of the cell is orange (he played beyond the share we gave him; all orange = we never had
  him on), **a minute he sat** has its bar hatched (we had him on, he was not). Solid blue is what we had right, orange
  and hatching the miss, each in proportion to its size. The foot row is the
  drawn five per minute.
- **min**: published at the tip, **set** (the draw's input, a box), the drawn mean (hover: 10-90, how often he plays),
  played (red when 6 or more from the drawn mean).
- **st**: a box for the draw's starters (the tip record's call until changed) and what happened (S = he started, red
  when it was not what the tip record had).
- **fpts**: published, **model** (the mean drawn from the tip record as it was), **edited** (the mean with your edits,
  blue when it moved 2 or more), scored, Δ (scored minus the drawn mean) and **pct**, where the score fell in the drawn
  distribution (red under 10 or over 90).
- **the seven stats**: the drawn mean and what he did (red outside the drawn 10-90).

The line above the tables is the game as drawn (total, margin, win, 20+ and overtime shares, the worlds, the commit);
each team's head has its fantasy points published / drawn / scored and the minutes and fantasy point errors of the draw
beside those of what was published. Players who played from outside the pool are named under the table.

**Changing the inputs** (`POST /backtest/game/<AWAY-HOME>/simulate`; one form over both teams):

| Button | What it does | Terminal |
|---|---|---|
| **Simulate game** | draws the game with the boxes as they stand, at the sims typed (250 to 20,000) | `backtest_game.py --slate N --game K --set "name=min, name=min" [--start NAME] [--bench NAME] [--spread X] [--total X] [--worlds N]` (`--simulate` to draw again as stored) |
| **Actual minutes** | sets every pool player to the minutes he played (0 for one who sat) and the five who started, and draws | `backtest_game.py --slate N --game K --actual` |
| **Reset** | drops the edits and the edited draw | `backtest_game.py --slate N --game K --reset` |

A typed **minutes** number is what the player's rotation is steered to, with no scratch and no cut chance (the backtest
says he played that); 0 takes him out; his team-mates without a number share what is left of 240 in proportion to their
minutes (the set column's grey number is what the draw used, its foot the team's total, red off 240). The per-minute
**rates stay the tip record's**, so with Actual minutes what is left between drawn and scored is the rates and the luck,
not the minutes. A typed number moves where a player's minutes centre, not how widely the stint draw spreads them. The
**line** boxes replace the spread and total the draw is reconciled to (**use the final** fills them with the result). A
**starter** box decides who is on the floor at the tip; it and the minutes need the stint rotation (config
`gamesim.rotation`: the plan rotation draws the stored grid rows and the page says so). The edits are kept in
`backtest/<AWAY-HOME>/edits.json` and their draw in `what_if.json`; the unedited draw is redrawn first when it is from
another commit or another number of worlds, so the model and edited columns differ by the edits alone (both draws use
the game's seed). Nothing is written to the pool, the tip record or the projection store.

### One player (`GET /backtest/game/<AWAY-HOME>/player/<name>`, `_nba_bt_player.html`)

A name on the game's page opens his panel under his team (`ivan.sports.nba.backtest.game.player_view`;
`backtest_game.py --slate N --game K --player NAME`): nine charts, fantasy points, minutes and the seven stats, each the
distribution the game was drawn in (blue; the tip record's draw in grey beside it when the game carries edits), **what he
did as the orange line**, what was published as the dashed one, with the drawn mean, the 10-50-90 and the percentile his
night fell at. Each chart's y axis fits its own tallest bar.

The plan this is phase 1 of: [../nba/notes/slate_views_plan_2026-10-29.md](../nba/notes/slate_views_plan_2026-10-29.md).

## Jobs (`/pipeline/<step>`)

The actions bar's Generate, Sim, Choose and 2–4 in a row post to `/pipeline/<step>` with the Config
tile's knobs; the late swap view's form posts its own (`ls_*`). Generate, sim, late swap and the row take a snapshot first
(the only snapshot there is; `scripts/nba/snapshot.py` from a terminal).
Generate writes no ownership; the sim builds the public field once, at the largest size any contest in the run
needs, every contest slices it, and the largest contest's field becomes the ownership column.
`scripts/nba/field_ownership.py` (about 45s; no button) builds the field on
the stored public projection and writes ownership from it, on demand; every refresh before lock does the same by itself (`ingest.run_ingest`), the
autopilot's included. The desk warns
(a line in the terminal) when a team's mapping is incomplete. The scripts run one at a time in `ivan.web.jobs.JobRunner`
(a slate's refresh is a job of the same runner, in the server's own process); status at
`/pipeline/status` (polled every 2 s while a job runs; the poll that finds the job done reloads the whole page, whatever
the job was, so every section shows what it wrote; a pool-writing job, field, sim or solve, has the desk reload the pool
first; a failed job leaves its log on the screen), cancel at `/pipeline/cancel/<job id>`, logs
under `data/nba/jobs/`. The entries upload (`/entries`, the contests section) replaces the slate's
`data/nba/slates/<dg>/input/entries.csv`.

## Players (a section of pre-lock and post-lock: `GET /players`, `_nba_players.html`, `exposures._exposures_view`)

One table: every player's row and his exposure. Every player of the slate, held by a lineup or
not, with his row (team, opponent, position, salary, starter call, projected minutes with the books' implied minutes,
history with the recent-games hover, fppm, projection ± sd with the stat lines on hover, the public projection, value,
ownership, opt, the review's flags) and his **exposure** in one set of lineups: **in** (lineups holding him), **exp**
(share of the set), **lev** (exposure less ownership) and, for our entries, **@pick** and **Δ** (our projection
when the chooser picked him and what moved since). The **exposure in** switch picks the set: the candidate pool, the
sampled field of every simmed contest or of one, **our entries** of every contest or of one. Our entries are the entries
as they stand now, before lock and after it (`ivan.sports.nba.desk.entries.latest_entries`; terminal:
`scripts/nba/entries.py --slate DG`): entry by entry, the newest lineup that the chooser
(`output/chosen_entries.lineups.<stamp>.csv`), the uploaded entries file (`input/entries.csv`, by the file's time) or a
late swap (`output/lateswap.<stamp>.json`, the entries it changed) gave it; the option's label says which wrote them and
when. A player the set does not hold reads 0. The set is remembered on the slate's desk (until the server restarts);
with none picked it is our entries when any holds a lineup, else the pool. Rows: the set's players by exposure, then the rest by ownership; a header
click sorts; a name opens his team's page.

Filters: text, team, status, a minimum exposure, **in the set only**, and the page's **show ≥ N fpts** floor (the same
one the team cards use, remembered in the browser). A player the set holds is shown whatever his projection: a pick
now projected low or OUT (struck in red) is the one to see.

**histogram** (folded under the switch; its line carries the mean, p10, median and p90): the set's lineups by projected
total, ownership sum or salary used, with the bins knob, and over a sampled field the dotted shape of the real fields.

The section loads after the board and its switches reload only the section; a job that ends reloads the page, so it
shows what the job wrote. While the slate refreshes it says so and comes back with the page. `GET /exposures` is the
same section (its address before the two tables were one).

## Draft (view `draft`, `_draft.html`, `ivan.web.nba.draft` on `ivan.web.drafts`)

The Battle Royale draft board ([../nba/battle-royale.md](../nba/battle-royale.md): the format, how a pick is
valued, the pick model, what is unconfirmed). On a consumer (the server) the view is there too, on the server's own data: its drafts and its saved contests are its own (the laptop never reads them), the laptop's saved contests are in the picker beside them, marked `laptop` (they arrive with **Refresh from laptop**; forgetting one there hides it on the server only), there is no bankroll, so no book column, and nothing is asked of DraftKings: no **Find contests in the lobby**, and a contest id is only recorded, so a contest is a saved one or typed by hand. The server's pool is the slates it has pulled (their projection stores come with the pull, so its numbers are the laptop's as of the last pull, 30 minutes at most); a slate of the night it does not hold is opened from the bar's slate picker, which asks the laptop for it, in place of **Load every game tonight**. The board partial loads the section
itself (`GET /draft`); nothing of the desk is built for it, each request opens its own session on the slate, and a
draft action is not an edit for the autopilot. The routes and the three templates (`_draft.html`, `_draft_board.html`,
`_draft_exposure.html`) are shared with the NFL's Draft view (`ivan.web.drafts.install`; the sport's wording comes in as
`draft.w`); the NBA adds the night block and `POST /draft/night`. Every button is `ivan.sports.nba.draft.board`, the same
functions as `scripts/nba/draft.py`:

| On the page | Route | Script |
|---|---|---|
| **Start draft** (**teams**: how many teams the draft has, 2 to 12; empty = the saved contest's own, else config `battle_royale.lobby_size`; seat 1 to that; a **saved contest** from the picker, the contest from the lobby's list, by its DraftKings id, or its entries, fee and payouts typed as `1:2500, 2:1000, 3-5:300`: a contest a draft starts in is saved for the picker) | `POST /draft/new` | `draft.py new --seat N [--teams T] --saved NAME`, `--contest ID` or `--entries N --fee F --payouts "..."` |
| **forget** beside the saved-contest picker (asks first) | `POST /draft/saved/forget` | `draft.py saved --forget KEY` (`draft.py saved` lists them) |
| **Find contests in the lobby** | `POST /draft/contests` | `draft.py contests --fetch` |
| a click on a player's row: he goes to the seat on the clock (the snake order says whose pick it is) | `POST /draft/<id>/pick` (`player` as plain JSON `hx-vals`) | `draft.py pick ID "name"` |
| **not listed** box + **Taken**: a drafted player who is not in the table (his game is on no held slate) | `POST /draft/<id>/pick` with `outside=1` | `draft.py pick ID "name" --outside` |
| **Undo** | `POST /draft/<id>/undo` | `draft.py undo ID` |
| a filled cell of the draft grid, then a player: that pick is corrected in place, the others stand | `GET /draft/<id>/board?fix=K`, `POST /draft/<id>/pick` with `at=K` | `draft.py pick ID "name" --at K` |
| **Load every game tonight** (shown when the lobby lists a classic slate of the day this machine does not hold; a job) | `POST /draft/night` | `draft.py night` (`--odds` fetches their props too) |
| the board itself | `GET /draft/<id>/board` | `draft.py board ID` |
| **#n** in Tonight's drafts opens that draft; **✕** removes a draft (one with picks asks first: its team leaves the exposure and the book, its picks the pick model's fit) | `GET /draft?draft=<id>`, `POST /draft/<id>/delete` | `draft.py list`, `draft.py delete ID` |
| Tonight's drafts and Exposure (read again after every pick) | `GET /draft/exposure` | `draft.py exposure` |
| **The room's list (ADP)**: **Upload the ADP csv** (DraftKings' rankings download; read as soon as it is chosen; its position column is the room's position for each player, which decides his seats, and the list's line says when a list came without them), or the room's table pasted + **Save pasted list** (an empty box clears the list on file) | `POST /draft/list` (`file` multipart, or `text`) | `draft.py adp FILE` (`--clear`) |
| **Games** boxes + **Set games** (the draft's panel): the games this draft is over | `POST /draft/<id>/games` (`games` repeated) | `draft.py games ID KEYS` |
| **News** + **Set** (the draft's panel): the percent of the contest's pods that drafted before the news, and one player's place on the list for the pods still to draft (a number or `out`); **×** on a move takes it back | `POST /draft/<id>/news` (`before`, `player`, `to`, `drop`) | `draft.py news ID --before S --move PLAYER=POSITION` |
| **Values off** / **Values on** (beside the search box): off, the board only records picks (the grid, the teams, the table in ADP order with my turns; no dollars, no gone chances), so a click comes back at once; on computes the board as it stands. Kept on the draft. **ahead** (the box beside it, 0 to 6): with the values off they are computed all the same once my pick is that many picks away or fewer (1: as the pick before mine is recorded), behind the page: the board comes back at once, says "computing the values…" and reads itself again until they are there, so recording the picks in between stays instant | `POST /nba/<day>/<dg>/draft/<id>/values` (`on` 0 or 1, `ahead` N) | `draft.py values ID off` / `on` (`--ahead N`) |
| **Sims** + **Set** (the draft's panel): this draft's candidates (the players that get dollar values) and rollouts at every pick; empty goes back to the config's | `POST /nba/<day>/<dg>/draft/<id>/sims` | `draft.py sims ID --rollouts N --candidates N` (`--reset`) |
| (no button) the pick model's looseness from the recorded drafts | | `draft.py fit` |

- **Status line**: the contest, my seat, the round and pick, who is on the clock (**MY PICK** in green), the last
  pick with Undo, and the projection the board stands on (the store's time, players, worlds).
- **Games line**: the games the pool covers and the slates they were read from. The draft room holds every game of
  the night; the pool is every held slate of the day, so a game missing from this line has no projection until its
  slate is loaded.
- **This draft's contest** (a folded panel under the warnings; open when the draft has news or a game set): its games,
  what the other drafters pick from (DraftKings' ADP, or our public number when no list is pasted) and how loosely,
  the simulated field's size and how many of its teams differ, the share drafted before the news, and the book (my
  other finished teams and the bankroll). The Games and News forms are in it, and once a team of another draft is
  finished the **Covered already** lines: how often one of my teams is paid, and the players whose big nights my
  teams win in and do not (`core.draft.big_nights`; `draft.py board ID` prints the same).
- **The table** (`_draft_board.html`): the available players in the room's order (the **ADP** column; amber: where the news puts him now), the row with the highest book $ highlighted, each with **book $** (the finished
  team beside my other finished teams, in certain dollars on the bankroll: what exposure costs is in it) with
  **team $** beside it (the team's expected winnings when he is taken at my next pick, off the even prize table; the highlight when no bankroll
  is known), **new $** (what that team is paid above what the best of my other finished teams tonight is already
  paid in the same world, and the share of its team $ that is) and **covered** (×N = on N of my teams in tonight's
  other drafts; the number = how my finished teams do on his big nights against all nights: green from 1.5, a night
  already covered, red under 0.75, a night my teams lose), **gap** to the best team $ and **± 2se** (grey = these draws cannot tell them apart), cash, top-1% and **win** (top 0.1%)
  chances, **with mine** (how the players I hold in this draft score on his big nights against all nights), **own** (the share of the contest's
  teams that hold him; 16.7% = taken in every pod, green under 8%), **plays** (the share of the worlds he is on the
  floor and our mean in them, shown under 97%), and the chance he is
  **gone before** my next pick and **gone after** it. Grey rows are players my roster has no seat for (they can
  still be clicked: someone else takes them). The search box narrows the table, Enter takes the one row left, and
  it keeps the focus after a pick. Headers sort.
- **The draft grid** (above the table): a row per round, a column per seat, every pick in its cell with its pick number,
  the arrow at the left the way the round runs; my column is green, the cell on the clock outlined. It is laid out as
  the draft room's own board, so a pick recorded for the wrong seat or a missed pick shows at a glance. Clicking a
  filled cell puts the board in correction mode (amber banner, Cancel): the next player clicked, or typed in the not
  listed box, replaces that pick.
- **My team**: seat by seat with the open ones, and its value once the seven are in.
- **Tonight's drafts / Exposure** (`_draft_exposure.html`): fees in, the expected winnings of the finished
  teams, and per player the drafts, the fees and the expected winnings riding on him.

A yellow line under the status says when a recorded team does not fit the configured seats (the slot
eligibility in `config/nba.json` `battle_royale.seats` is then wrong), when a taken player is not in the pool, when
no ADP list is pasted (the others then pick off our public number), when good players of the pool are missing from
the pasted list, and when a player near the top of the list is questionable with no play % set (he is drawn as
certain to play).
The drafts are files (`slates/<dg>/drafts/<n>.json`): a restarted desk shows them as they were.

## Late swap (post-lock, view `lateswap`, `_nba_lateswap.html`)

Under the buttons, **Upload entries CSV** (the same `/entries` upload as the contests section, with the file's time and
entry count): after lock, the DraftKings entries export with the lineups as they stand, which is what the swap edits. The
file is the slate's own (`slates/<dg>/input/entries.csv`): a new slate starts with none. A contest in it that the stored
contest table puts on another draft group (an older slate's export) is listed apart in red and not swapped (the run logs
"contest of slate N, not this slate; skipped"); the view says to upload this slate's export.

Two buttons. **Fetch standings** (`/lateswap/fetch`, job `fetch_standings` = `scripts/nba/fetch_standings.py`;
producer only) downloads every entries contest's standings export through the logged-in Chrome profile
and keeps it under raw `dk/standings/<contest id>/`: press it a minute after a tip. **Run late swap**
(`/pipeline/lateswap` = `scripts/nba/lateswap.py`) with: candidates (distinct lineups per entry; an entry's
"cands" count is lower only when no more fit its open slots or the time limit `lateswap.unique_seconds` ran
out), field cap, sims; **standings**
(`ls_source`: "stored while current" = `--source auto`, the stored export while no game has tipped since it
was taken, a download otherwise; "DraftKings live"; "stored export"); **field** (`ls_field`: "one for all
contests" = `--field shared`, the biggest contest's export completed once and sampled per contest; "each
contest's own"); live scoring (`ls_live`). Each contest's heading shows its export's time, green while
current, amber "before the last tip" once a game has tipped since. No lineup is written twice in a contest: an entry
moved off a lineup another entry holds, without a gain of its own, carries "unique"; one that could not move (its
original repeats another's and all eight are locked) carries "duplicate" in red.

**Ending a run early.** While the late swap runs, the terminal has two buttons: **cancel** kills the job and nothing is
written; **stop, keep what is done** (`/pipeline/stop/<job>` = `scripts/nba/stop_job.py lateswap`,
`ivan.sports.nba.slate.stop`) lets it finish the contest it is on, then writes the upload file and the report for the
contests already swapped. The entries of the contests it did not reach are in the upload file as they are in the entries
file, and the report's head lists them in red ("stopped early · not swapped: …"). The same button on a running
**Generate** ends the solving and keeps the lineups made (deduplicated, with the pool report). The request is a file in
the slate's directory (`slates/<dg>/stop.<step>`) that the job clears when it starts and when it ends.

Below, the report of the newest `lateswap.<stamp>.json`: per contest and entry, the original and the swapped
lineup with the expected payout of each, and the exposure table before and after. The upload box
(`/lateswap/standings`; the only way on a consumer or limited desk, which runs `--source raw`) stores
standings CSVs exported by hand under the same raw path.

## Exports and downloads

- `/export/projections.csv`: the pool's projection (name, team, position, salary, minutes, proj, sd, pub,
  ownership, status), which is also what the desk shows and what Generate reads (every edit writes the pool), so the
  file, the page and the lineups agree; sent with `Cache-Control: no-store`. The filename's stamp is the pool's
  projection time. `scripts/nba/consumer_check.py` compares the file with the producer's pool.
- `/export/lineups.csv`: the slate's generated pool, one row per lineup, PG..UTIL as names, or DraftKings ids with `?ids=1`;
  when the slate has no lineups the file is one explanatory line, never another slate's lineups (each slate's live in its
  own database). The filename carries the slate id.
- `/download/<name>`: files from the slate's `output/` (the chooser's CSVs, the late swap CSV).

## Consumer mode (the server)

Set by `IVAN_FEED_SSH` in `.env` (the laptop's tailnet IP as ssh reaches it; the older `IVAN_FEED_URL` still works). The
desk never fetches DraftKings, the odds API or Rotowire. Every 30 minutes `ivan-nba-pull.timer` pulls every slate the
laptop published (`scripts/nba/feed.py pull`); a slate page's one data button, **Refresh from laptop** (`/refresh` =
`scripts/nba/feed.py pull --slate DG`, `feed.pull_ssh`), pulls that slate now, in the background: the laptop publishes
on request (each held slate's pool with every edit written into it, its pins and grids, its projection store, the shared
props, lines and headlines), the server copies it over ssh and applies every bundle that moved, each into its own slate
directory here. Picking a slate the laptop does not hold has the laptop fetch it first. Only a consumer (a machine with
`IVAN_FEED_SSH` or `IVAN_FEED_URL` set, `slates.is_consumer`) reads a published layer at all; the laptop ignores one it may
find under a day (`slates.published_pins`, `published_grid`). The laptop's pins and grids
arrive as the slate's `published/` layer and show as green placeholders; the consumer's own edits (amber) sit on top in
its own files, a blank box falls back to the published value, Clear pins drops only its own layer, and a pull
re-projects only the teams it edited. The card says "published" and counts "N of your own". No props, lines or news
buttons, no news auto box: the headlines come with the pool. When nothing changed on the laptop, Refresh says so. The
header reads "projections HH:MM" (the pool's newest projection time; the hover has the laptop's refresh and the pull time from the slate's record)
(`slate.json`) and the pull state (`data/feed-state/nba.json`, `feed.status`).

To try to break a consumer desk without touching his: `deploy/sandbox_server.sh up` runs a second consumer
on the server, fed by the same directory his Refresh fills, reached over an ssh tunnel at `http://127.0.0.1:8002/nba/`
(see [../deployment.md](../deployment.md#a-sandbox-consumer-on-the-server)). To test this desk from the
producer without a browser on the other machine:
`scripts/nba/consumer_check.py` (see [../deployment.md](../deployment.md)) logs in with a cookie minted on
the server, walks the pages and the CSV exports through the public hostname or the tailnet, presses
Refresh and compares what the desk shows with the bundle the laptop published.

## Trying a branch's desk before it is merged

A worktree has no venv, `.env` or `data/`. Run the site on another port with the main checkout's interpreter and
database, and `PYTHONPATH=src` so the worktree's code wins over the editable install ([README.md](README.md) has
the read-only form):

```bash
cd ~/ivan/.claude/worktrees/<branch>
IVAN_NBA_DB_URL=sqlite:////home/sam-pratt/ivan/data/nba/nba_history.sqlite PYTHONPATH=src \
  ~/ivan/venv/bin/python scripts/serve.py --sports nba --port 8002      # http://127.0.0.1:8002/nba/
```

Views that read the raw archive (a past game's score strip reads the stored play-by-play) need the main checkout's:
link it once with `mkdir -p data/nba && ln -s ~/ivan/data/nba/raw data/nba/raw` in the worktree. The backtest view
reads our upload files: link `data/nba/output` the same way. Raw files and outputs the branch's desk then writes land
in the main folders, as the live desk's would. The slate directories (`data/nba/slates`) stay the worktree's own, so the
backtest's overlay shows grids drawn on the live desk only after the merge.

It shows the live slate. Its pins, grids, jobs and autopilot switch live under the worktree's own `data/`, so the
live desk's edits are not in it and nothing typed here reaches the live desk. **Refresh, every team-page edit,
Generate and Sim write the shared database** (the pool, the projections, the lineups), so on a slate day look but
leave those to the live desk, or copy the sqlite file (5 GB, `sqlite3 … ".backup …"`) into the worktree's `data/nba/`
and run without `IVAN_NBA_DB_URL` for a free hand (the branch of 2026-11-03 was built that way). A Refresh also reads the news, which only adds headlines.

## Login and public access

The site's one password (`ivan.web.auth`, [README.md](README.md#login-and-public-access)): `IVAN_PASSWORD_HASH`
in `.env`, the login page at `/login`. On the server the whole site is also on the internet through the
Cloudflare tunnel (`deploy/setup_cloudflare_tunnel.sh`), which refuses to serve without a password. The tunnel
can cache a `.csv` URL at the edge: the CSV routes send `no-store` headers (fix of 2026-10-26); a bypass-cache
rule for the hostname is the belt and braces.
