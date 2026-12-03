from datetime import datetime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, relationship
from sqlalchemy import (
    Column,
    Integer,
    String,
    JSON,
    DateTime,
    func,
    Float,
    Boolean,
    ForeignKey,
    UniqueConstraint,
    MetaData,
    Date
)
from typing import List


nba_metadata = MetaData()
NBABase = declarative_base(metadata=nba_metadata)
class NBAStat(NBABase):
    __tablename__ = "nba_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Game identifiers
    game_id = Column(String, nullable=False, index=True)
    game_date = Column(Date, nullable=True, index=True)
    season = Column(String, nullable=True)  # e.g., "2023-24"

    # Player identifiers
    player_name = Column(String, nullable=False) #normalized on input
    position = Column(String, nullable=True)  # G, F, or C from START_POSITION

    # Team info
    team_abbreviation = Column(String, nullable=False)

    # Box score stats
    minutes = Column(Float)
    points = Column(Integer)
    rebounds = Column(Integer)
    rebounds_off = Column(Integer)
    rebounds_def = Column(Integer)
    assists = Column(Integer)
    steals = Column(Integer)
    blocks = Column(Integer)
    turnovers = Column(Integer)

    # Shooting stats
    fgm = Column(Integer)  # field goals made
    fga = Column(Integer)  # field goals attempted
    fg_pct = Column(Float)
    fg3m = Column(Integer)  # 3-pointers made
    fg3a = Column(Integer)  # 3-pointers attempted
    fg3_pct = Column(Float)
    ftm = Column(Integer)  # free throws made
    fta = Column(Integer)  # free throws attempted
    ft_pct = Column(Float)

    # Fantasy points
    dk_fpts = Column(Float, default=0.0)

    __table_args__ = (
        UniqueConstraint("game_id", "player_name", name="uq_nba_stats_game_player"),
    )

class NBAPlayer(NBABase):
    __tablename__ = "nba_player"

    id              = Column(Integer,   primary_key=True)
    name            = Column(String,    nullable=False, unique=True)
    team            = Column(String,    nullable=False)
    opponent        = Column(String,    nullable=True)
    position        = Column(String,    nullable=False)
    roster_slot_id  = Column(Integer,   nullable=False)
    gametime        = Column(DateTime,  nullable=False)
    salary          = Column(Integer,   nullable=False)
    status          = Column(String,    nullable=True)
    fpts_mean       = Column(Float,     nullable=True)
    fpts_std        = Column(Float,     nullable=True)
    fpts_updated_at = Column(DateTime,  nullable=True)
    # Projected ownership percentage (0-100): the public field's exposure (public_field.py)
    ownership       = Column(Float,     nullable=True, default=0.0)
    pub_fpts        = Column(Float,     nullable=True)      # the public's projection (Stokastic replica from the props); the field is built on it, never on ours
    pub_updated_at  = Column(DateTime,  nullable=True)
    pub_source      = Column(String,    nullable=True)      # where pub_fpts came from: props | partial | starter (ours: an unpriced man in tonight's five) | history | hand
    # Minutes behind fpts_mean (minutes-anchored projection); None for CSV projections
    minutes_proj    = Column(Float,     nullable=True)
    # Marginal distribution as 101 quantiles (JSON list); the correlated sampler
    # maps uniforms through it. None -> Normal(fpts_mean, fpts_std).
    fpts_quantiles  = Column(JSON,      nullable=True)
    # DraftKings' own AvgPointsPerGame from the draftables payload (free yardstick)
    dk_avg_fpts     = Column(Float,     nullable=True)
    draft_group_id  = Column(Integer,   nullable=True)
    # the team minutes model's inputs (projection/team_minutes.py), written with the projection
    minutes_role    = Column(String,    nullable=True)   # star | starter | rotation | deep
    p_out           = Column(Float,     nullable=True)   # scratch probability in the draw
    rates           = Column(JSON,      nullable=True)   # stat -> per-minute rate after the usage bump
    minutes_p10     = Column(Float,     nullable=True)
    minutes_p90     = Column(Float,     nullable=True)
    rotation_cells  = Column(JSON,      nullable=True)   # his row of the rotation grid (48 x 0/1), when the rotation model projected him
    boundary_sd     = Column(Float,     nullable=True)   # spread of his substitution times, minutes
    p_cut           = Column(Float,     nullable=True)   # the soft pool (projection/cuts.py): P(tonight's rotation does not hold for him: under 8 minutes)
    fringe_p        = Column(Float,     nullable=True)   # a player the mapping left at zero: P(he plays anyway) ...
    fringe_minutes  = Column(Float,     nullable=True)   # ... and the minutes he takes when he does
    p_sit           = Column(Float,     nullable=True)   # his own chance of sitting the whole night while available (projection/cuts.sit_probability: his recent rate of it, held to his role's); NULL = not rated (gamesim.sit = table, a zero-minute man)
    p_play          = Column(Float,     nullable=True)   # a hand play chance (the desk's play box): the share of the worlds the World gets him on the floor, whatever his cut history; NULL = the draw's own (a zero-minute man's hand chance is his fringe_p)
    min_cap         = Column(Float,     nullable=True)   # a hand ceiling of regulation minutes (the desk's max box): the stint draw takes him off for good at it; None = the draw's own (gamesim.stints.minute_caps)
    minutes_sd      = Column(Float,     nullable=True)   # his own spread: sd of his minutes over his last 20 games played (history.min_sd20)
    status_changed_at = Column(DateTime, nullable=True)  # when he was last downgraded (to an out status, out of the five; changes.mark_status_changes): a prop
                                                        # a book posted before it priced his old role and does not count for him (market.fresh_rows cutoffs)


class NBAProjectionCapture(NBABase):
    """
    One row per player per capture: what we (or a yardstick source) projected
    at that moment, with the lock time, so accuracy can be read by offset
    before lock. Appended by every ingest/capture tick; never updated.
    """
    __tablename__ = "nba_projection_capture"

    id              = Column(Integer,  primary_key=True, autoincrement=True)
    captured_at     = Column(DateTime, nullable=False, index=True)
    draft_group_id  = Column(Integer,  nullable=True, index=True)
    lock            = Column(DateTime, nullable=True)
    source          = Column(String,   nullable=False, default="ours")   # ours | stokastic | dk_avg
    player_id       = Column(Integer,  nullable=True)
    player_name     = Column(String,   nullable=False, index=True)
    team            = Column(String,   nullable=True)
    opponent        = Column(String,   nullable=True)
    gametime        = Column(DateTime, nullable=True)
    salary          = Column(Integer,  nullable=True)
    status          = Column(String,   nullable=True)
    starter         = Column(String,   nullable=True)    # confirmed | expected | bench | unknown
    minutes_proj    = Column(Float,    nullable=True)
    fpts_mean       = Column(Float,    nullable=True)
    fpts_std        = Column(Float,    nullable=True)
    priced          = Column(Boolean,  nullable=True)
    pinned          = Column(Boolean,  nullable=True)
    # why the minutes are what they are (added 2026-10-21; older captures have NULLs)
    baseline_min    = Column(Float,    nullable=True)    # history baseline before the team allocation
    hist_team       = Column(String,   nullable=True)    # team of the last game in his history (a change = new role)
    hist_games      = Column(Integer,  nullable=True)    # games behind the history (0 = salary prior)
    hist_min        = Column(Float,    nullable=True)    # trailing minutes x play rate
    start_ewm       = Column(Float,    nullable=True)    # trailing share of games started
    play_ewm        = Column(Float,    nullable=True)    # trailing share of dressed games played
    fpm             = Column(Float,    nullable=True)    # projected fantasy points per minute (after the usage bump)
    usage_mult      = Column(Float,    nullable=True)
    market_fpts     = Column(Float,    nullable=True)    # the books' implied fantasy points when priced
    minutes_model   = Column(String,   nullable=True)    # independent | team
    minutes_p10     = Column(Float,    nullable=True)    # the minutes draw's band (team model)
    minutes_p90     = Column(Float,    nullable=True)
    minutes_role    = Column(String,   nullable=True)
    p_out           = Column(Float,    nullable=True)


class NBAOdds(NBABase):
    """
    Player props, one row per (book, market, side, line), each tied to the game it prices (the-odds-api event: game_id,
    commence_time as the ISO UTC string the API gives, the two teams). A slate reads only the rows of the games it plays
    (projection/market.fresh_rows); a row without a game was stored before 2026-11-07 and counts only by its last_update
    (scripts/nba/odds_games.py --backfill gives it its game from the raw payloads).
    """
    __tablename__ = "odds"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    player          = Column(String,  nullable=True)
    market          = Column(String,  nullable=True)
    sportsbook      = Column(String,  nullable=True)
    side            = Column(String,  nullable=True)
    point           = Column(Float,   nullable=True)
    price           = Column(Integer, nullable=True)
    last_update     = Column(String,  nullable=True)
    game_id         = Column(String,  nullable=True, index=True)   # the-odds-api event id
    commence_time   = Column(String,  nullable=True)               # the game's tip, ISO UTC ("2026-11-07T01:10:00Z")
    home_abbr       = Column(String,  nullable=True)
    away_abbr       = Column(String,  nullable=True)

class NBAMarketRate(NBABase):
    """Per-minute rate implied by the props at fetch time (see projection/market.py)."""
    __tablename__ = "nba_market_rate"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    player_name     = Column(String,  nullable=False, index=True)   # normalized
    stat            = Column(String,  nullable=False)               # points, rebounds, ...
    market_mean     = Column(Float,   nullable=False)               # consensus mean for the game
    rate            = Column(Float,   nullable=False)               # market_mean / basis_minutes
    basis_minutes   = Column(Float,   nullable=False)               # projected minutes when priced
    books           = Column(Integer, nullable=True)
    line            = Column(Float,   nullable=True)
    fetched_at      = Column(DateTime, nullable=True)
    odds_rows       = Column(Integer, nullable=True)   # the odds table as it stood when the rates were built (rows, max id): a props fetch
    odds_max_id     = Column(Integer, nullable=True)   # replaces rows, so a different stamp means the books moved (ingest.market_rates_current)


class LineupPool(NBABase):
    """
    The player pool a slate's lineups were generated from: id, name, team, position, salary per player, written once per
    generate run. Lineups are exported from this, so a slate switch (the laptop's feed replacing nba_player under the
    server) never makes them unreadable (2026-10-24).
    """
    __tablename__ = "lineup_pool"
    __table_args__ = (UniqueConstraint("draft_group_id", "player_id", name="uq_lineup_pool"),)

    id              = Column(Integer, primary_key=True, autoincrement=True)
    draft_group_id  = Column(Integer, nullable=False, index=True)
    player_id       = Column(Integer, nullable=False)
    name            = Column(String,  nullable=False)
    team            = Column(String,  nullable=True)
    position        = Column(String,  nullable=True)
    salary          = Column(Integer, nullable=True)
    lock            = Column(DateTime, nullable=True)
    written_at      = Column(DateTime, nullable=False, default=datetime.now)


class Lineup(NBABase):
    __tablename__ = "lineup"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    player_ids_list  = Column(JSON,    nullable=False)
    created_at       = Column(DateTime, server_default=func.now(), nullable=False)
    draft_group_id   = Column(Integer, nullable=True, index=True)      # the slate it was generated for (older rows: inferred, see nba_desk.backfill_lineup_slates)

    simulation_results = relationship(
        "LineupSimulationResult",
        backref="lineup",
        cascade="all, delete-orphan",
        lazy="select"
    )

    def player_ids(self) -> List[int]:
        return list(self.player_ids_list)

    def to_dict(self, session: Session) -> dict:
        players = (
            session.query(NBAPlayer)
                   .filter(NBAPlayer.id.in_(self.player_ids_list))
                   .all()
        )
        pitchers = [p.id for p in players if p.position.upper()=='P']
        batters  = [p.id for p in players if p.position.upper()!='P']
        if len(pitchers)!=1 or len(batters)!=9:
            raise ValueError("Lineup must have 1 pitcher and 9 batters.")
        out = {'pitcher_id':pitchers[0]}
        for idx,b_id in enumerate(batters,1): out[f'batter{idx}_id'] = b_id
        return out

    def save(self, session: Session) -> None:
        session.add(self)
        session.commit()

class HistoricalContest(NBABase): 
    __tablename__ = "historical_contest_information"

    contest_id          = Column(Integer, primary_key=True)
    draft_group_id      = Column(Integer, nullable=False)
    name                = Column(String, nullable=True)
    date                = Column(DateTime, nullable=True)
    entry_fee           = Column(Float, nullable=False)
    contest_type        = Column(String, nullable=True)
    total_entries       = Column(Integer, nullable=False)
    multi_entry         = Column(Integer, nullable=False)

class ContestPayout(NBABase):
    __tablename__ = "payouts"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    contest_id    = Column(
        Integer,
        ForeignKey("historical_contest_information.contest_id"),
        nullable=False,
        index=True
    )
    min_position  = Column(Integer, nullable=False)
    max_position  = Column(Integer, nullable=False)
    payout_amount = Column(Float, nullable=False)   # e.g. 1500.0
    payout_text   = Column(String(32), nullable=True)  # e.g. "$1,500.00"
    currency      = Column(String(16), default="USD")  # “USD”

class LineupSimulationResult(NBABase):
    __tablename__ = "lineup_simulation_results"

    id         = Column(Integer, primary_key=True, autoincrement=True)
    lineup_id  = Column(Integer, ForeignKey("lineup.id"), index=True, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # store per-simulation arrays; each JSON list has length = num_simulations
    fpts    = Column(JSON, nullable=False)
    payout  = Column(JSON, nullable=False)
    roi     = Column(JSON, nullable=False)
    rank    = Column(JSON, nullable=False)

    # attach each sim‐result row to exactly one contest
    contest_id = Column(
        Integer,
        ForeignKey("historical_contest_information.contest_id"),
        nullable=False,
        index=True
    )
    contest_name = Column(
        String, 
        ForeignKey("historical_contest_information.name"),
        nullable=False,
        index=True
    )

class ContestSimReport(NBABase):
    """
    One row per simulated contest: everything simulate_one_contest knew about
    the run (field sample, payout scaling, invariants) as a JSON document, so
    a person can verify the sim after the fact. Per-slate working data, like
    lineup_simulation_results.
    """
    __tablename__ = "contest_sim_report"

    contest_id   = Column(Integer, primary_key=True)
    contest_name = Column(String, nullable=False)
    created_at   = Column(DateTime, default=datetime.utcnow, nullable=False)
    report       = Column(JSON, nullable=False)


class NBAGameOdds(NBABase):
    """
    Game lines (moneyline, spread, total) per book and outcome, the shape of
    ivan.sports.common.odds.parse_game_odds. Replaced per game on every fetch;
    the history lives in the raw payloads (odds/lines) and the archive captures.
    projection/lines.py reduces them to one consensus row per game.
    """
    __tablename__ = "game_odds"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    game_id       = Column(String,  nullable=False, index=True)
    sport_key     = Column(String,  nullable=True)
    commence_time = Column(DateTime, nullable=True)
    home_team     = Column(String,  nullable=True)
    away_team     = Column(String,  nullable=True)
    home_abbr     = Column(String,  nullable=True, index=True)
    away_abbr     = Column(String,  nullable=True, index=True)
    bookmaker     = Column(String,  nullable=True)
    market        = Column(String,  nullable=True)
    last_update   = Column(String,  nullable=True)
    outcome_name  = Column(String,  nullable=True)
    side          = Column(String,  nullable=True)
    point         = Column(Float,   nullable=True)
    price         = Column(Integer, nullable=True)
    fetched_at    = Column(DateTime, nullable=True)


class ProjectionSnapshot(NBABase):
    """
    Frozen snapshot of player projections at a specific time.
    """
    __tablename__ = "projection_snapshot"

    id              = Column(Integer,   primary_key=True)
    snapshot_date   = Column(DateTime,  nullable=False, index=True)
    player_name     = Column(String,    nullable=False, index=True)
    team            = Column(String,    nullable=False)
    opponent        = Column(String,    nullable=True)
    position        = Column(String,    nullable=False)
    roster_slot_id  = Column(Integer,   nullable=False)
    gametime        = Column(DateTime,  nullable=False)
    salary          = Column(Integer,   nullable=False)
    status          = Column(String,    nullable=True)
    fpts_mean       = Column(Float,     nullable=True)
    fpts_std        = Column(Float,     nullable=True)
    fpts_updated_at = Column(DateTime,  nullable=True)
    ownership       = Column(Float,     nullable=True, default=0.0)  # Projected ownership %

class ClassicContestMetadata(NBABase):
    """
    Contest-level metadata and distribution parameters for Classic contests.
    Stores normalized histogram data for projection and ownership distributions.
    Used to train models that predict field distributions based on contest parameters.
    """
    __tablename__ = "classic_contest_metadata"

    contest_id = Column(Integer, ForeignKey("historical_contest_information.contest_id"),
                    primary_key=True)
    
    max_projection  = Column(Float, nullable=False)
    max_ownership   = Column(Float, nullable=False) 

    # Histogram bins (BINS=20 fixed-width bins [0-1])
    # Each entry is a count, normalized to sum to 1.0
    hist_proj_counts = Column(JSON, nullable=True)  # 20-bin normalized projection distribution
    hist_own_counts = Column(JSON, nullable=True)   # 20-bin normalized ownership distribution

class StartingLineups(NBABase):
    """
    projected starting lineups via scrape of rotowire nba lineups url
    """
    __tablename__ = "starting_lineups"

    player_name = Column(String, nullable=False, primary_key=True)
    team        = Column(String, nullable=False)
    position    = Column(String, nullable=False)
    confirmed   = Column(Boolean, nullable=False, default=False)  # True if lineup is confirmed, False if expected
    fetched_at  = Column(DateTime, nullable=True)                 # when the Rotowire page was read



class NBANews(NBABase):
    """
    One news item per Rotowire headline (ivan.sports.nba.data_fetch.newsfeed): the player, team, injury, headline, the report's text
    and its source link (the tweet or article it cites: Underdog, Shams, the beat), Rotowire's date and when we first saw
    it. Rotowire gives a date only, so first_seen is the clock: poll every few minutes and it is the news time within
    the poll interval. Never updated; the id is Rotowire's headline id.
    """
    __tablename__ = "nba_news"

    id          = Column(Integer,  primary_key=True)                # Rotowire's headline id
    player_name = Column(String,   nullable=False, index=True)      # normalized
    player_raw  = Column(String,   nullable=True)
    team        = Column(String,   nullable=True, index=True)
    position    = Column(String,   nullable=True)
    injury      = Column(String,   nullable=True)
    injured     = Column(Boolean,  nullable=True)                   # Rotowire's is-injured flag on the item
    headline    = Column(String,   nullable=False)
    text        = Column(String,   nullable=True)
    source_url  = Column(String,   nullable=True)
    url         = Column(String,   nullable=True)                   # Rotowire's headline page
    date        = Column(String,   nullable=True)                   # Rotowire's date text
    first_seen  = Column(DateTime, nullable=False, index=True)


class NBASlateNews(NBABase):
    """Which headlines a slate's refreshes brought (history database): the slate's pre-lock news is nba_news joined through
    here. Written by ingest.check_news for every headline of the slate's players that is on the page at the refresh."""
    __tablename__ = "nba_slate_news"
    __table_args__ = (UniqueConstraint("draft_group_id", "news_id", name="uq_slate_news"),)
    id             = Column(Integer,  primary_key=True, autoincrement=True)
    draft_group_id = Column(Integer,  nullable=False, index=True)
    news_id        = Column(Integer,  nullable=False, index=True)       # nba_news.id (Rotowire's headline id)
    seen_at        = Column(DateTime, nullable=False, default=datetime.now)


class NBAPlayerNote(NBABase):
    """
    A note typed next to a player on the desk (ivan.sports.nba.slate.notes): it belongs to one slate (draft group and day)
    and shows only while that slate is loaded, until cleared. Cleared notes stay with cleared_at set, so the slate's
    scorecard can say which notes stood at lock.
    """
    __tablename__ = "nba_player_note"

    id             = Column(Integer,  primary_key=True)
    draft_group_id = Column(Integer,  nullable=False, index=True)
    slate_day      = Column(String,   nullable=True, index=True)     # YYYY-MM-DD of the slate's lock
    player_name    = Column(String,   nullable=False, index=True)    # normalized
    player_raw     = Column(String,   nullable=True)
    team           = Column(String,   nullable=True)
    text           = Column(String,   nullable=False)
    created_at     = Column(DateTime, nullable=False)
    updated_at     = Column(DateTime, nullable=False)
    cleared_at     = Column(DateTime, nullable=True)


# ----------------------------------------------------------------------------- the play-by-play tables (data_clean.pbp writes them)
class NBAStint(NBABase):
    """One stretch on the floor for one player in one game."""
    __tablename__ = "nba_stint"
    __table_args__ = (UniqueConstraint("game_id", "player_name", "stint_no", name="uq_nba_stint"),)

    id          = Column(Integer, primary_key=True, autoincrement=True)
    game_id     = Column(String, nullable=False, index=True)
    game_date   = Column(Date, nullable=True, index=True)
    team        = Column(String, nullable=False, index=True)
    player_name = Column(String, nullable=False, index=True)       # normalized
    stint_no    = Column(Integer, nullable=False)
    start_sec   = Column(Float, nullable=False)                     # elapsed game seconds at entry
    end_sec     = Column(Float, nullable=False)
    minutes     = Column(Float, nullable=False)                     # scaled to the box score
    period_in   = Column(Integer, nullable=True)
    period_out  = Column(Integer, nullable=True)
    margin_in   = Column(Integer, nullable=True)                    # team minus opponent at entry
    margin_out  = Column(Integer, nullable=True)
    to_buzzer   = Column(Integer, nullable=True)                    # 1 when the stint ended with the game
    starter     = Column(Integer, nullable=True)
    raw_ratio   = Column(Float, nullable=True)                      # raw stint total / box minutes (far from 1 = a missed substitution)


class NBAFoul(NBABase):
    """One foul called on one player in one game."""
    __tablename__ = "nba_foul"
    __table_args__ = (UniqueConstraint("game_id", "player_name", "elapsed", "kind", name="uq_nba_foul"),)

    id          = Column(Integer, primary_key=True, autoincrement=True)
    game_id     = Column(String, nullable=False, index=True)
    game_date   = Column(Date, nullable=True, index=True)
    team        = Column(String, nullable=False, index=True)
    player_name = Column(String, nullable=False, index=True)       # normalized
    period      = Column(Integer, nullable=False)
    elapsed     = Column(Float, nullable=False)                     # elapsed game seconds
    foul_no     = Column(Integer, nullable=True)                    # his personal-foul count after this one (None for a technical)
    kind        = Column(String, nullable=True)                     # the play-by-play subType: Shooting, Personal, Loose Ball, Offensive, Technical...
    personal    = Column(Integer, nullable=False, default=1)        # 1 = counts toward six


class NBASub(NBABase):
    """One recorded substitution: player_in came on for player_out at `elapsed` game seconds."""
    __tablename__ = "nba_sub"
    __table_args__ = (UniqueConstraint("game_id", "team", "player_out", "player_in", "elapsed", name="uq_nba_sub"),)

    id          = Column(Integer, primary_key=True, autoincrement=True)
    game_id     = Column(String, nullable=False, index=True)
    game_date   = Column(Date, nullable=True, index=True)
    team        = Column(String, nullable=False, index=True)
    player_out  = Column(String, nullable=False, index=True)       # normalized
    player_in   = Column(String, nullable=False, index=True)
    period      = Column(Integer, nullable=False)
    elapsed     = Column(Float, nullable=False)


class NBASat(NBABase):
    """One player who was with a team for a game and did not play it: out (inactive, or dressed and held out hurt) or
    available and not used (a coach's decision). From the league's box score feed (data_fetch.sat)."""
    __tablename__ = "nba_sat"
    __table_args__ = (UniqueConstraint("game_id", "player_name", name="uq_nba_sat"),)

    id          = Column(Integer, primary_key=True, autoincrement=True)
    game_id     = Column(String, nullable=False, index=True)
    game_date   = Column(Date, nullable=True, index=True)
    team        = Column(String, nullable=False, index=True)
    player_name = Column(String, nullable=False, index=True)       # normalized
    display     = Column(String, nullable=True)                     # the name as the feed writes it
    kind        = Column(String, nullable=False)                    # "out" | "dnp"
    reason      = Column(String, nullable=True)                     # the feed's code: INACTIVE_INJURY, DNP_COACH, ...
    note        = Column(String, nullable=True)                     # the feed's description ("Left Ankle; Sprain")
