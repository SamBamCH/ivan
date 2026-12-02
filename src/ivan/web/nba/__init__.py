"""
The NBA desk: the slate page, the team page, the pipeline, the late swap, the exports (ivan.web.main mounts `app` at /nba).
One module per concern; the routes register on the shared app when the package is imported:

    core.py       the FastAPI app, one Desk per slate bound per request (desk, LOCK), the job runner, consumer / limits, render helpers, sport()
    pages.py      the shell, the slate page (read only), the team page, the board
    team.py       the team page's edit routes (pins, starters, the grid, scenarios, notes, late news)
    pipeline.py   Refresh, Snapshot, generate / sim / choose jobs, news + autopilot switches, entries, slate switch
    lateswap.py   the post-lock view
    exposures.py  the players table of pre-lock and post-lock (every player's row and his exposure in a set of lineups)
    exports.py    CSV exports and downloads
    rerun.py      the backtest view's "current code" block: the game simulation rerun from a past slate's tip record (a job), scored per layer
    backtest.py   the backtest view: the slate's games, one game drawn from its tip record with its inputs open to change, one player's distributions;
                  the folded sections (money, rerun, players), the team and contest panels, the readiness strip and the fetch jobs
    draft.py      the Draft view: the Battle Royale draft board (new, pick, undo, the board, the exposure in money)
    knobs.py      the pipeline's knobs; edits.py the typed edits; outputs.py what the pipeline wrote
"""
from __future__ import annotations

from .core import app, desk, sport, runner, LOCK, CONSUMER, LIMITED, LIMITS, KEY, LABEL, VIEWS, LOADING, PROGRESS, DESKS, desk_for, bound, slate_url, _loaded_slate, _render, _here      # noqa: F401
from .knobs import pipeline_form, PIPELINE_DEFAULTS, clamp_form, write_desk_config                                            # noqa: F401
from . import edits, outputs, exposures, pipeline, lateswap, pages, team, exports, rerun, backtest, draft                             # noqa: F401  (the routes register here)
from .core import slate as _slate_router

app.include_router(_slate_router)                                   # every slate's actions, under /<day>/<draft group>/, once every module has registered its routes
