#!/usr/bin/env python3
"""
Nightly NBA data job: box scores for the current season (nba_api), capped per run
because of nba_api rate limits; the timer runs it three times a day so it catches up.
Then the projection scorecard for every slate whose box scores have arrived
(ivan.sports.nba.backtest.validation.run_pending_scorecards) -> data/nba/diagnostics/scorecard/.
Then the play-by-play stints, and who sat each game (ivan.sports.nba.data_fetch.sat -> nba_sat).
Then every player's first NBA season (ivan.sports.nba.data_fetch.experience) for the desk's rookie marks.
"""
import argparse
import logging
import sys

from ivan.database.session import get_session, init_db
from ivan.sports.nba.data_fetch.boxscores import current_season, fetch_boxscores
from ivan.sports.nba.ingest import ensure_schema
from ivan.sports.nba.backtest.validation import run_pending_scorecards


def season_year(season: str) -> int:
    """'2026-27' -> 2026"""
    return int(str(season)[:4])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", default=None, help="e.g. 2026-27 (default: current)")
    ap.add_argument("--max-games", type=int, default=60)
    ap.add_argument("--no-scorecard", action="store_true", help="skip the projection scorecards")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    engine = init_db("nba"); ensure_schema(engine); session = get_session(engine)
    season = args.season or current_season()
    logging.info(f"box scores for {season}")
    fetch_boxscores(session, season=season, max_games=args.max_games)
    if not args.no_scorecard:
        try:
            cards = run_pending_scorecards(session, log=logging.info)
            logging.info(f"scorecards written: {len(cards)}")
        except Exception as e:   # noqa: BLE001 - the box scores are the job; the scorecard must not fail it
            logging.warning(f"scorecard failed: {type(e).__name__}: {e}")
        try:
            from ivan.sports.nba.data_fetch import pbp as P
            ensure_schema(engine)
            ids = P.games_without_stints(session, since=__import__("datetime").date(season_year(season), 10, 1))[:40]
            for gid in ids:
                P.process_game(session, gid, log=logging.info); __import__("time").sleep(0.8)
            logging.info(f"play-by-play stints: {len(ids)} games")
            missing = P.games_without_fouls(session)
            for gid in missing[:200]:
                P.process_fouls(session, gid, log=lambda m: None)             # from the stored raw play-by-play: no fetch
            if missing:
                logging.info(f"fouls parsed for {min(len(missing), 200)} games")
            missing_subs = P.games_without_subs(session)
            for gid in missing_subs[:200]:
                P.process_subs(session, gid, log=lambda m: None)
            if missing_subs:
                logging.info(f"substitutions parsed for {min(len(missing_subs), 200)} games")
        except Exception as e:   # noqa: BLE001
            logging.warning(f"play-by-play failed: {type(e).__name__}: {e}")
        try:                                                                      # who sat each game: out, or available and not used (the past-game grid)
            from ivan.sports.nba.data_fetch import sat as SAT
            ids = SAT.games_without_sat(session, since=__import__("datetime").date(season_year(season), 10, 1))[:60]
            for gid in ids:
                SAT.process_game(session, gid, log=lambda m: None); __import__("time").sleep(0.3)
            logging.info(f"who sat: {len(ids)} games")
        except Exception as e:   # noqa: BLE001
            logging.warning(f"who sat failed: {type(e).__name__}: {e}")
        try:
            from ivan.sports.nba.data_clean.standings import derive_pending
            derived = derive_pending(session, log=logging.info)
            logging.info(f"standings derived: {len(derived)}")
        except Exception as e:   # noqa: BLE001
            logging.warning(f"standings derive failed: {type(e).__name__}: {e}")
        try:                                                                      # the money per slate (results.ledger_days), so the first page
            from ivan.sports.nba.backtest import results                                   # after a scrape does not pay the parse; complete slates are not touched
            led = results.ledger_days()
            logging.info(f"results ledger: {led['overall']['slates']} slates, {led['overall']['incomplete']} incomplete, net {led['overall']['net']:+.2f}")
        except Exception as e:   # noqa: BLE001
            logging.warning(f"results ledger failed: {type(e).__name__}: {e}")
    try:
        from ivan.sports.nba.data_fetch import experience
        experience.fetch(log=logging.info)                                       # the rookie marks on the desk
    except Exception as e:   # noqa: BLE001
        logging.warning(f"experience fetch failed: {type(e).__name__}: {e}")
    try:
        from ivan.core import feed
        from ivan.sports.nba.slate import autopilot
        feed.publish("nba", which="both", log=logging.info, producer=autopilot.producer_info("nightly"))
    except Exception as e:   # noqa: BLE001
        logging.warning(f"feed publish failed: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
