"""
The actions bar and the jobs: Refresh (the producer fetches, a consumer pulls the laptop), the chain, generate / sim / choose / field as jobs, the news and autopilot switches, the entries upload, the slate switch.

Everything this server runs is a job of the one runner (ivan.web.jobs): the scripts as subprocesses, and a slate's refresh, pull,
restore or first load as in-process jobs (_begin / _finish). So the bar's strip shows whatever runs on every page and the slate
page's terminal (_nba_pipeline_status.html) has its log; the desk's messages are lines of that terminal too (Desk.flash.log).
"""
from __future__ import annotations

import html
import json
import sys
import threading
import time
from datetime import date, datetime, timedelta
from ivan.sports.nba.ingest import restore_from_archive
from ivan.sports.nba.data_fetch import newsfeed as NF
from typing import Optional
from fastapi import File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from ivan.core import feed
from ivan.sports.nba.slate import autopilot
from ivan.sports.nba.slate import job_time as JT
from ivan.sports.nba.names import normalize_name      # the NBA key (no Jr / III): the one the pool, the pins file and the desk use
from ivan.sports.nba.ingest import after_pull, capture_pool, refresh_pool
from ivan.sports.nba.data_fetch.slate import IngestError
from ivan.sports.nba.models import Lineup, LineupSimulationResult, NBAPlayer
from ivan.sports.nba.paths import NBA_DATA_DIR
from ivan.web import auth
from .core import CONSUMER, LIMITED, LOADING, LOBBY, LOCK, PROGRESS, MAX_JOBS, NEWS_AUTO_SECONDS, SCRIPTS, _active, _busy, _here, _render, _submit as _submit_job, app, desk, desk_for, runner, slate, slate_jobs
from ivan.sports.nba import slates as S
from .edits import _apply_typed_pins
from .knobs import MAX_UPLOAD, PIPELINE_DEFAULTS, _field, clamp_form, pipeline_form, write_desk_config
from .outputs import _entries_info, _entries_path, _latest_outputs
from ivan.sports.nba.desk import lineup_slates


class _JobLog:
    """What a slate's background work logs into: its job's log (the terminal, the strip's last line) and the loading page's lines."""
    def __init__(self, job, lines: list):
        self.job, self.lines = job, lines

    def append(self, m) -> None:
        self.lines.append(str(m)); runner.log(self.job, m)


def _begin(dg: int, what: str, name: str = "refresh") -> _JobLog:
    """Mark the slate busy: on its desk when it has one, else in LOADING (a slate being fetched for the first time), and record
    the work as a running job of this slate (runner.begin: in this process, no queue), so the strip on every page and the slate
    page's terminal show it like any other job. Returns the log the thread writes into."""
    d = desk_for(dg, create=False)
    if d is not None:
        d.busy = what
    else:
        LOADING[int(dg)] = what
    job = runner.begin(name, meta=dict(step=name, slate=int(dg), what=what), title=what)
    PROGRESS[int(dg)] = dict(what=what, started=datetime.now(), lines=[], job=job)
    return _JobLog(job, PROGRESS[int(dg)]["lines"])


def _finish(dg: int, msgs: list, changes: Optional[dict] = None, news_checked: bool = False, ok: bool = True) -> None:
    """The slate's work is done: its desk (made now when the slate is new) rebuilds, the messages go into the job's log and the
    desk's (the terminal: nothing is flashed), and the job ends last, so the page that reloads on it reads the new pool."""
    job = (PROGRESS.get(int(dg)) or {}).get("job")
    LOADING.pop(int(dg), None); PROGRESS.pop(int(dg), None)
    try:
        d = desk_for(dg)
        if d is None:
            return
        with d.lock, S.using(dg):
            try:
                d.rebuild()
            except Exception as e:   # noqa: BLE001
                msgs.append(f"rebuild failed: {type(e).__name__}: {e}"); ok = False
            if changes is not None:
                d.changes = changes
            if news_checked:
                d.news_checked_at = datetime.now()
            d.busy = None
            for m in msgs:
                d.flash.note(m)
    finally:
        if job is not None:
            for m in msgs:
                runner.log(job, m)
            runner.end(job, ok)


def _start_restore(draft_group: int) -> None:
    """Load a past slate into its own directory from its archive capture in a background thread (ingest.restore_from_archive): nothing fetched."""
    dg = int(draft_group)

    def run():
        ok = True
        with S.using(dg):
            sess = S.session(dg)
            try:
                info = restore_from_archive(sess, dg, log=log.append)
                msg = f"slate {dg} restored from its {info['source']} capture of {info['captured_at']:%m-%d %H:%M} ({info['players']} players, {info['odds']} prop rows)"
            except IngestError as e:
                msg = f"restore failed: {e}"; ok = False
            except Exception as e:   # noqa: BLE001
                msg = f"restore failed, the slate is unchanged: {type(e).__name__}: {e}"; ok = False
            finally:
                sess.close()
        _finish(dg, [msg], ok=ok)
    log = _begin(dg, f"restoring slate {dg} from the archive", "restore")
    threading.Thread(target=run, name=f"ivan-restore-{dg}", daemon=True).start()


def _start_refresh(what: str, draft_group: int, update_odds: bool, lines: Optional[bool] = None, name: str = "refresh") -> None:
    """Fetch, store, project and write the public projection of one slate in a background thread with the slate's own session (one
    transaction); the slate's pages keep reading meanwhile (its edits wait), then its desk rebuilds from the new pool. Before the
    slate's lock the field and ownership follow in the same job (ingest.run_ingest: at once when no public number moved, about 45s
    when one did)."""
    dg = int(draft_group)

    def run():
        changes = None; ok = True
        with S.using(dg):
            sess = S.session(dg)
            try:
                _, _, news, moved = refresh_pool(sess, dg, update_odds=update_odds, starters=True, log=log.append, lines=lines, by="desk")
                changes = dict(at=datetime.now(), teams=moved or {})
                msg = f"{what}: done" + (_news_note(news, sess) if news else "; the news check failed (see the auto box, or scripts/nba/newsfeed.py check)")
            except IngestError as e:
                msg = f"{what} failed: {e}"; ok = False
            except Exception as e:   # noqa: BLE001 - the transaction rolled back: the old pool stands
                msg = f"{what} failed, the previous pool is unchanged: {type(e).__name__}: {e}"; ok = False
            finally:
                sess.close()
        _finish(dg, [msg], changes=changes, news_checked=True, ok=ok)
    log = _begin(dg, what, name)
    threading.Thread(target=run, name=f"ivan-refresh-{dg}", daemon=True).start()


def _start_pull(what: str, draft_group: int, ask: bool = False) -> None:
    """The consumer's Refresh from laptop for one slate in a background thread (feed.pull_from_producer: ssh publish, rsync, apply,
    then ingest.after_pull layers this desk's own edits back on). `ask` has the laptop load the slate first when it does not
    hold it (`publish nba <slate>`: a load there takes a minute); the page shows `what` meanwhile and reloads when it is done."""
    dg = int(draft_group)

    def run():
        from ivan.sports.nba.slate import changes as CH
        msgs = []; changes = None; ok = True
        with S.using(dg):
            try:
                changed = feed.pull_from_producer("nba", NBA_DATA_DIR.parent / "feed-state", log=log.append, slate=dg)
                applied = changed.get("slates") or {}
                if applied.get(dg) or applied.get(str(dg)):
                    sess = S.session(dg)
                    try:
                        before = None
                        r = after_pull(sess, log=msgs.append)
                        if r["teams"]:
                            msgs.append(f"the laptop's slate is in (headlines included); your own edits re-projected on top for {', '.join(sorted(r['teams']))}")
                        else:
                            msgs.append("the laptop's slate is in, as it stands there (headlines included)")
                        changes = dict(at=datetime.now(), teams=CH.diff(before, CH.snapshot(sess)) if before else {})
                    finally:
                        sess.close()
                    S.touch(dg, "pulled")
                else:
                    fs = feed.status("nba")
                    prod = fs.get("producer") or {}
                    msgs.append("nothing new: the laptop's copy of this slate has not changed since the last pull"
                                + (f" (autopilot {'on' if prod.get('autopilot') else 'off'} there)" if prod else ""))
            except Exception as e:   # noqa: BLE001
                msgs.append(f"{what} failed: {type(e).__name__}: {e}"); ok = False
        _finish(dg, msgs, changes=changes, news_checked=True, ok=ok)
    log = _begin(dg, what, "pull")
    threading.Thread(target=run, name=f"ivan-pull-{dg}", daemon=True).start()


def begin_switch(draft_group: int, source: str = "lobby") -> Optional[str]:
    """Start holding another slate: the producer fetches a lobby slate from DraftKings (refresh_pool, into its own directory) or
    restores an archived one from its capture; the consumer asks the laptop for it and copies it (publish nba <dg>). Nothing
    else is touched. Returns why it could not start (that slate is already loading, or its jobs run), None when it did."""
    dg = int(draft_group)
    if LOADING.get(dg):
        return f"already {LOADING[dg]}"
    d = desk_for(dg, create=False)
    if d is not None and d.busy:
        return f"already {d.busy}"
    if _active(dg):
        return "a job is running on this slate; refresh after it finishes (or cancel it)"
    if CONSUMER:
        _start_pull(f"asking the laptop for slate {dg}", dg, ask=True)
    elif source == "archive":
        _start_restore(dg)
    else:
        title = (LOBBY.lobby_slates().get(str(dg)) or {}).get("title")
        if title:
            S.write_meta(dg, title=title)                     # DK's slate title ("Early Only") stays with the slate once the lobby drops it
        _start_refresh(f"loading slate {dg}", dg, update_odds=False, name="load")
    return None


def _news_note(r: dict, sess) -> str:
    """'; news: 3 new, 1 on this slate: X · headline' after a refresh read Rotowire (the slate's pool from its own session: this runs
    in the load thread, where no desk is bound)."""
    pool = {normalize_name(n) for (n,) in sess.query(NBAPlayer.name).all()}
    on_slate = [x for x in r["new"] if x.player_name in pool]
    return f"; news: {len(r['new'])} new" + (f", {len(on_slate)} on this slate: " + "; ".join(f"{x.player_raw} · {x.headline}" for x in on_slate[:6]) if on_slate else "")


def _news_check(log) -> dict:
    sess = S.session(desk.dg)
    try:
        r = NF.check(sess, log=log)
        pool = {p.name for p in desk.slate.players}
        on_slate = [x for x in r["new"] if x.player_name in pool]
        desk.news_checked_at = r["fetched_at"]
        return dict(new=len(r["new"]), on_slate=on_slate, total=r["total"])
    finally:
        sess.close()


@slate.post("/news/auto")
def news_auto(request: Request, on: str = Form("")):
    """Auto-check every NEWS_AUTO_SECONDS while the desk runs (off by default; nothing else fetches on its own)."""
    with LOCK:
        desk.news_auto = bool(on)
        desk.flash.append("news auto-check " + ("on: every 5 minutes while the desk runs" if desk.news_auto else "off"))
    return RedirectResponse(_here(request), status_code=303)


@app.post("/autopilot")
def autopilot_toggle(request: Request, on: str = Form("")):
    """The autopilot switch (ivan.sports.nba.slate.autopilot; scripts/nba/autopilot.py on|off from a terminal): with it on, the
    capture tick refreshes every held slate that has not locked every 15 minutes and fetches props at the offsets,
    standing down while a desk is being worked. Nothing on a consumer."""
    if not CONSUMER:
        autopilot.set_on(bool(on), by="desk")
    return RedirectResponse(request.headers.get("referer") or _here(request), status_code=303)


def _news_loop():
    """Every NEWS_AUTO_SECONDS, each held slate's desk with its auto box on reads Rotowire (a consumer's headlines come with the laptop's pool)."""
    from .core import DESKS, bind, unbind
    while True:
        time.sleep(NEWS_AUTO_SECONDS)
        if CONSUMER:
            continue
        for d in list(DESKS.values()):
            if not getattr(d, "news_auto", False):
                continue
            tokens = bind(d)
            try:
                with d.lock:
                    r = _news_check(lambda m: None)
                    if r["on_slate"]:
                        d.flash.note(f"news: {len(r['on_slate'])} new on this slate: " + "; ".join(f"{x.player_raw} · {x.headline}" for x in r["on_slate"][:6]))
            except Exception:   # noqa: BLE001 - the next tick tries again
                pass
            finally:
                unbind(tokens)


threading.Thread(target=_news_loop, name="ivan-news", daemon=True).start()


@slate.post("/reload")
def reload(request: Request):
    """Load what is on disk without fetching anything: the pool another process wrote (scripts/nba/ingest.py or project.py
    in a terminal, a feed pull), the pins file, the lineups. The "new data" badge posts here."""
    if (b := _busy(request)) is not None:
        return b
    with LOCK:
        desk.rebuild()
        desk.flash.append("reloaded from disk")
    return RedirectResponse(_here(request), status_code=303)


@slate.post("/refresh")
def refresh(request: Request, what: str = Form("dk")):
    """dk: pool + statuses + Rotowire starters and news (free). lines: also the game lines, spread and total (~3 credits).
    props: also the player props and the game lines (~12 credits a game). A consumer has one Refresh from laptop: it pulls this
    slate from the laptop in the background. The slate's pages keep reading while it runs; its edits wait."""
    with LOCK:
        dg = desk.dg
        if desk.busy:
            desk.flash.append(f"already {desk.busy}")
        elif CONSUMER:                                           # Refresh from laptop: the producer publishes on request, this desk copies and applies it (feed.pull_ssh)
            _start_pull("refreshing from the laptop", dg)
        elif _active(dg):
            desk.flash.append("a job is running on this slate; it reads the pool, so refresh after it finishes (or cancel it)")
        else:
            _start_refresh("refreshing the pool" + (" and the props" if what == "props" else " and the game lines" if what == "lines" else ""), dg,
                           update_odds=(what == "props"), lines=True if what == "lines" else None)
    return RedirectResponse(_here(request), status_code=303)


def _pipeline_ctx() -> dict:
    jobs = slate_jobs()[:8]
    cur = next((j for j in jobs if j.status == "running"), None) or next((j for j in jobs if j.status == "queued"), None)
    log = runner.read_log(cur, tail_lines=14) if cur else (runner.read_log(jobs[0], tail_lines=14) if jobs else "")
    try:
        slates = lineup_slates(desk.session)
    except Exception:   # noqa: BLE001 - a desk without the lineup tables yet
        slates = []
    current = next((p.draft_group_id for p in (desk.slate.players if desk.slate else []) if p.draft_group_id), None)
    from ivan.sports.nba.field.generate import slate_lineups
    n_lineups = slate_lineups(desk.session).count()                    # the loaded slate's (other recent slates' are kept beside them)
    from ivan.sports.nba.contest import results as RS
    n_sims = RS.count(desk.session)                                     # every candidate the sim scored (arrays beside the run; rows of an older run)
    projected = desk.session.query(NBAPlayer).filter(NBAPlayer.fpts_mean.isnot(None)).count() > 0
    ent = _entries_info()
    # each step opens when the one before it has run: generate needs a projected pool, sim needs lineups (and entries), choose needs sims
    ready = dict(generate=projected, sim=bool(projected and n_lineups and ent.get("exists")), choose=bool(n_sims and ent.get("exists")),
                 all=bool(projected and ent.get("exists")))
    just_finished = bool(jobs and not _active() and jobs[0].finished and (time.time() - jobs[0].finished) < 8)
    now = datetime.now()
    return dict(form=pipeline_form, jobs=jobs, current=cur, log=log, active=bool(_active()), entries=ent,
                outputs=_latest_outputs(), lineups_in_db=n_lineups, sims_in_db=n_sims, lineup_slates=slates, current_draft_group=current,
                ready=ready, projected=projected, just_finished=just_finished,
                fresh=desk.freshness(now), chain=_chain_info(now), news=desk.news_status(now), now=now)


PUBLISH_RED_MIN = 10   # unpublished changes older than this turn the published label red


CHAIN_STEPS = [("optimal", "optimal", ("solve",)), ("snapshot", "snapshot", ("snapshot",)), ("field", "field", ("field",)), ("generate", "lineups", ("generate", "all")),
               ("sim", "sim", ("sim", "all")), ("choose", "picks", ("choose", "choose_slate", "all")), ("lateswap", "late swap", ("lateswap",))]


def _chain_info(now: datetime) -> dict:
    """
    The slate's chain of stages and whether each is current: the projection (the pool, written by every edit and refresh;
    its time is the newest fpts_updated_at), then what was built on it: the snapshot (the capture rows the scorecard scores),
    the field + ownership, the lineups, the sim, the picks, the late swap. A stage built before the projection it should
    rest on is stale (amber; red when the projection moved PUBLISH_RED_MIN minutes ago or more and the stage never followed).
    The stages' times are the desk's job runner's (data/nba/jobs) and the capture table's; a script run from a terminal
    shows up through the table only (the snapshot), the rest reads "not run here".
    """
    proj_at = desk.pool_stamp[0] if desk.pool_stamp else None
    if isinstance(proj_at, str):
        try:
            proj_at = datetime.fromisoformat(proj_at)
        except ValueError:
            proj_at = None
    dg = desk.pool_stamp[2] if desk.pool_stamp else None
    jobs = runner.all()
    done = {}
    for j in jobs:
        if j.status == "done" and j.finished and j.name not in done:
            done[j.name] = datetime.fromtimestamp(j.finished)
    snap_at = None
    try:
        from sqlalchemy import text as _t
        v = desk.session.execute(_t("select max(captured_at) from nba_projection_capture where source = 'ours' and draft_group_id = :dg").bindparams(dg=dg)).scalar()
        snap_at = datetime.fromisoformat(str(v)) if v else None
    except Exception:   # noqa: BLE001
        snap_at = None
    stages = []
    worst = ""
    for key, label, names in CHAIN_STEPS:
        at = snap_at if key == "snapshot" else next((done[n] for n in sorted(names, key=lambda n: done.get(n) or datetime.min, reverse=True) if n in done), None)
        stale = bool(at is not None and proj_at is not None and at < proj_at - timedelta(seconds=2))
        level = ""
        if stale:
            level = "red" if (now - proj_at).total_seconds() / 60 >= PUBLISH_RED_MIN else "amber"
        if key == "lateswap" and at is None:
            continue                                            # only shown once a late swap has run
        stages.append(dict(key=key, label=label, at=at, stale=stale, level=level,
                           why=("built before the projection moved" if stale else ("current" if at is not None else "not run on this desk"))))
        if level == "red" or (level == "amber" and worst != "red"):
            worst = level
    return dict(projection_at=proj_at, stages=stages, level=worst,
                behind=[s["label"] for s in stages if s["stale"]], age=None if proj_at is None else (now - proj_at).total_seconds() / 60)


def _contests_ctx() -> dict:
    """The entries file's contests against the loaded slate: each contest's stored draft group (historical_contest_information),
    our entries in it, and whether it belongs to the slate loaded at the top (the sim skips the ones that do not)."""
    ent = _entries_info()
    dg = next((p.draft_group_id for p in desk.slate.players if p.draft_group_id), None)
    rows = []
    if ent.get("exists") and not ent.get("error"):
        try:
            from ivan.sports.nba.contest.export import read_entries
            from ivan.sports.nba.models import HistoricalContest
            e = read_entries(_entries_path())
            for (cid, name), g in e.groupby(["Contest ID", "Contest Name"]):
                c = desk.session.query(HistoricalContest).filter(HistoricalContest.contest_id == int(cid)).first()
                cdg = None if c is None else c.draft_group_id
                rows.append(dict(contest_id=int(cid), name=str(name).strip(), entries=int(len(g)), fee=None if c is None else c.entry_fee,
                                 field=None if c is None else c.total_entries, draft_group=cdg,
                                 match=("unknown" if cdg is None else ("ok" if dg is not None and int(cdg) == int(dg) else "other"))))
        except Exception as ex:   # noqa: BLE001
            ent = dict(ent, error=f"{type(ex).__name__}: {ex}")
    rows.sort(key=lambda r: (r["match"] != "other", -(r["fee"] or 0) * r["entries"]))
    from ivan.sports.nba.contest.export import contest_weights
    cw = contest_weights()
    for r in rows:
        r["weights"] = cw.get(str(r["contest_id"]), {})
    return dict(entries=ent, contests=rows, draft_group=dg, other=sum(1 for r in rows if r["match"] == "other"),
                unknown=sum(1 for r in rows if r["match"] == "unknown"))


@slate.post("/contest/{contest_id}/weights", response_class=HTMLResponse)
async def contest_weights_set(contest_id: int, request: Request):
    """One contest's chooser knobs from the contests section (= scripts/nba/contest_weights.py set); blank = the panel's value."""
    from ivan.sports.nba.contest.export import CONTEST_KNOBS, set_contest_weights
    form = await request.form()
    try:
        cur = set_contest_weights(contest_id, {k: form.get(k) for k in CONTEST_KNOBS if k in form})
    except ValueError as e:
        return HTMLResponse(f'<span class="bad">{html.escape(str(e))}</span>')
    return HTMLResponse('<span class="ok">saved</span>' if cur else '<span class="muted">panel</span>')


def _deadline(step: str, now: datetime) -> tuple[Optional[datetime], str]:
    """What the job must beat: the slate's lock, or for the late swap the next tip still ahead."""
    tips = sorted({p.gametime for p in desk.slate.players if p.gametime}) if desk.slate is not None else []
    if step == "lateswap":
        ahead = [t for t in tips if t > now]
        return (ahead[0] if ahead else None), "next tip"
    return (tips[0] if tips else None), "lock"


def _estimate(step: str, form: dict, now: Optional[datetime] = None) -> dict:
    """The job's time estimate for these knobs (ivan.sports.nba.slate.job_time) checked against the slate's deadline: {est, verdict, message,
    n_contests, deadline, label}. The contests count comes from the slate's entries file."""
    now = now or datetime.now()
    ent = _entries_info()
    n_contests = len(ent.get("contests") or {}) or None
    est = JT.estimate(step, form, n_contests, now=now)
    deadline, label = _deadline(step, now)
    verdict, message = JT.deadline_check(est, deadline, JT.MARGIN_MIN, label)
    return dict(est=est, verdict=verdict, message=message, n_contests=n_contests, deadline=deadline, label=label, step=step,
                margin=JT.MARGIN_MIN, fmt=JT.fmt)


@slate.get("/pipeline/estimate", response_class=HTMLResponse)
def pipeline_estimate(request: Request, step: str = "sim"):
    """The estimate under a step's knobs, re-read as the knobs change (the popover's hx-get sends them): how long, done when, against
    the slate's lock; red when the run would end inside the margin before lock (advice only: the run is never refused)."""
    if step not in JT.STEPS:
        return HTMLResponse("")
    knobs = {k: v for k, v in request.query_params.items() if k != "step"}
    with LOCK:
        return _render(request, "_nba_estimate.html", **_estimate(step, {**pipeline_form, **knobs}))


def _submit(step: str, form: dict) -> list:
    py = sys.executable
    jobs = []
    cfg = write_desk_config(form)
    now = datetime.now()
    ent = _entries_info(); n_contests = len(ent.get("contests") or {}) or None

    def meta(st):
        e = JT.estimate(st, form, n_contests, now=now)
        return dict(units=e["units"], n_contests=n_contests, estimate=round(e["seconds"]), upto=round(e["upto"]))
    n_jobs = max(1, min(MAX_JOBS, int(_field(form.get("jobs"), "jobs", int) or MAX_JOBS)))
    if step in ("generate", "all"):
        cmd = [py, str(SCRIPTS / "generate_lineups.py"), str(int(form["lineups"])), str(n_jobs), "-c", str(cfg), "--no-progress"] + (["--fresh"] if str(form.get("fresh", "on")) else [])
        jobs.append(_submit_job("generate", cmd, "generate", meta("generate")))
    if step in ("sim", "all"):
        jobs.append(_submit_job("sim", [py, str(SCRIPTS / "sim.py"), "--config", str(cfg), "-n", str(int(form["sims"])), "-c", str(int(form["field_cap"]))], "sim", meta("sim")))
    if step == "lateswap":
        source = "raw" if LIMITED else str(form.get("ls_source") or "auto")     # no DraftKings login here: the uploaded standings
        field = "each" if str(form.get("ls_field") or "shared") == "each" else "shared"
        cmd = [py, str(SCRIPTS / "lateswap.py"), "--source", source, "--field", field,
               "--candidates", str(int(_field(form.get("ls_candidates"), "candidates", int) or 10)),
               "--field-cap", str(int(_field(form.get("ls_field_cap"), "field cap", int) or 5000)),
               "--sims", str(int(_field(form.get("ls_sims"), "sims", int) or 1000))] + (["--live"] if form.get("ls_live") else [])
        jobs.append(_submit_job("lateswap", cmd, "lateswap", meta("lateswap")))
    if step == "fetch_standings":
        jobs.append(_submit_job("fetch_standings", [py, str(SCRIPTS / "fetch_standings.py")], "fetch_standings", meta("fetch_standings")))
    if step == "field":
        jobs.append(_submit_job("field", [py, str(SCRIPTS / "field_ownership.py")], "field", meta("field")))
    if step == "solve":
        # the optimal lineup in each of the World's worlds (field.optimal): the card's opt column
        worlds = int(_field(form.get("solve_worlds"), "worlds", int) or 100)
        jobs.append(_submit_job("solve", [py, str(SCRIPTS / "optimal.py"), "-n", str(worlds), "-j", str(n_jobs)], "solve", meta("solve")))
    if step in ("choose", "all"):
        ch = json.loads(cfg.read_text())["choose"]
        cmd = [py, str(SCRIPTS / "choose.py"), "--config", str(cfg), "--no-prompt", "--method", str(ch["method"]),
               "--cash-pct", "%g" % ch["cash_pct"], "--avg-roi-win", "%g" % ch["avg_roi_win"], "--diversity-lambda", "%g" % ch["diversity_lambda"],
               "--bankroll", "%g" % ch["bankroll"]] + _bankroll_flag(ch)
        from ivan.sports.nba.contest.export import contest_weights, contest_weights_json
        if contest_weights():                                     # the contests section's knobs win over the panel's for their contest
            cmd += ["--weights-json", str(contest_weights_json())]
        jobs.append(_submit_job("choose", cmd, "choose", meta("choose")))
    if step == "choose_slate":
        # the slate as one book: the two inputs are the entries file and the bankroll (ivan.core.slate_book); every contest is chosen
        # by the slate method whatever its own knobs say, so no --weights-json here
        ch = json.loads(cfg.read_text())["choose"]
        cmd = [py, str(SCRIPTS / "choose.py"), "--config", str(cfg), "--no-prompt", "--method", "slate"] + _bankroll_flag(ch)
        jobs.append(_submit_job("choose", cmd, "choose", meta("choose")))
    return jobs


def _bankroll_flag(ch: dict) -> list:
    """--bankroll-dollars B when the panel or the config names a figure; without it choose.py reads the bankroll from our results."""
    b = ch.get("bankroll_dollars")
    return ["--bankroll-dollars", "%g" % float(b)] if b else []


POOL_WRITERS = ("field", "sim", "solve")   # jobs that write the pool (every player's ownership) or the optimal file: the desk reloads the pool before the page


@slate.get("/pipeline/status", response_class=HTMLResponse)
def pipeline_status(request: Request):
    """The terminal: the running job's status and log, the desk's messages, the results. It polls while a job of this slate runs (a
    pipeline step, or the slate's refresh / pull / restore, which are jobs too), so nobody's typing in the form is overwritten. The
    poll that finds a job of this slate just done answers HX-Refresh instead, so the whole page (the board, the players table, the
    picks, the export) shows what the job wrote; a pool-writing job (POOL_WRITERS) has the desk reload the pool first (the stamp
    sees the new ownership, Desk.maybe_reload). A failed or cancelled job leaves the page as it is, with its log in this panel."""
    with LOCK:
        ctx = _pipeline_ctx()
        if ctx["just_finished"] and ctx["jobs"][0].status == "done":
            if ctx["jobs"][0].name in POOL_WRITERS:
                desk.maybe_reload()
            return Response(status_code=200, headers={"HX-Refresh": "true"})
        return _render(request, "_nba_pipeline_status.html", **ctx)


@slate.get("/pipeline", response_class=HTMLResponse)
def pipeline(request: Request):
    with LOCK:
        return _render(request, "_nba_pipeline.html", **_pipeline_ctx())


@slate.post("/pipeline/{step}", response_class=HTMLResponse)
async def pipeline_run(request: Request, step: str):
    """generate | sim | choose | choose_slate | all | lateswap | field. Generate, sim, late swap and all take the snapshot first (ingest.capture_pool:
    the capture rows the scorecard scores and the projections CSV; the only snapshot there is, scripts/nba/snapshot.py from a
    terminal), so the record is what the run was built on and the pool is what you see on the grid (2026-10-25: a sim run on a
    stale pool after a repaint was the late-swap mess); choose and field (the public field + ownership, scripts/nba/field_ownership.py)
    do not."""
    form = await request.form()
    if (b := _busy(request)) is not None:
        return b
    with LOCK:
        # only the knobs the request carries move (generate and sim send their own popover's knobs; a button without any,
        # Field + ownership, used to blank every knob); the checkboxes count only when the config form was sent (its cfg field)
        pipeline_form.update({k: str(form.get(k)) for k in PIPELINE_DEFAULTS if k in form and k not in ("fresh", "jam", "ls_live")})
        notes = clamp_form(pipeline_form)
        if notes:
            desk.flash.append("lowered to this desk's limits: " + ", ".join(notes))
        if form.get("cfg"):                                       # the whole knob form (scripts and older pages)
            pipeline_form["jam"] = "on" if form.get("jam") else ""
            pipeline_form["fresh"] = "on" if form.get("fresh") else ""
        elif form.get("cfg_fresh"):                               # generate's knobs (the popover on its button): its checkbox only
            pipeline_form["fresh"] = "on" if form.get("fresh") else ""
        if step == "lateswap":
            pipeline_form["ls_live"] = "on" if form.get("ls_live") else ""
        if step not in ("generate", "sim", "choose", "choose_slate", "all", "lateswap", "field", "solve"):
            desk.flash.append(f"unknown step {step}")
        elif _active():
            desk.flash.append("a job is already running on this slate; wait for it or cancel it")
        else:
            ms = desk.mapped_summary()
            if ms["n"] and ms["n_mapped"] < ms["n"] and step not in ("choose", "choose_slate"):
                desk.flash.append(f"heads up: {ms['n_mapped']} of {ms['n']} teams mapped and unchanged"
                                  + (f"; changed: {', '.join(ms['changed'])}" if ms["changed"] else "") + (f"; unmapped: {', '.join(ms['unmapped'])}" if ms["unmapped"] else ""))
            if step in ("generate", "sim", "lateswap", "all"):
                # the pool is the projection (every edit wrote its team); a snapshot records what this run was built on
                typed = _apply_typed_pins(str(form.get("pins") or ""))
                desk.write_local()
                try:
                    info = capture_pool(desk.session, log=lambda m: None)
                    desk.flash.append(f"snapshot of {info.players} players ({len(desk.overrides)} edits)" + (f", {typed} typed values applied first" if typed else "") + f"; queued {step}")
                    autopilot.touch("publish")
                except IngestError as e:
                    desk.flash.append(f"snapshot failed: {e}")
            try:
                # the estimate against the lock is advice, never a refusal: a run that would end inside the margin starts with a
                # warning (2026-11-05: the guard refused a 56 s sim at 19:58 for a 20:00 lock and its "run anyway" box was not
                # on the screen; the desk's user decides what to run)
                guard = _estimate(step, pipeline_form)
                if guard["verdict"] != "ok":
                    desk.flash.append("heads up: " + guard["message"])
                _submit(step, pipeline_form)
            except (TypeError, ValueError) as e:
                desk.flash.append(f"bad setting: {e}")
        return _render(request, "_nba_pipeline.html", **_pipeline_ctx())


@slate.post("/pipeline/cancel/{job_id}", response_class=HTMLResponse)
def pipeline_cancel(request: Request, job_id: str):
    with LOCK:
        runner.cancel(job_id)
        return _render(request, "_nba_pipeline.html", **_pipeline_ctx())


@slate.post("/entries", response_class=HTMLResponse)
async def entries_upload(request: Request, file: UploadFile = File(...)):
    """The DraftKings entries export, saved as the configured entries file."""
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD or not (file.filename or "").lower().endswith(".csv"):
        with LOCK:
            desk.flash.append("entries upload refused: a .csv under 5 MB, please")
        return Response(status_code=200, headers={"HX-Refresh": "true"})
    with LOCK:
        p = _entries_path(); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        cx = _contests_ctx()
        desk.flash.append(f"entries file saved: {file.filename} -> {p.name} ({len(data)} bytes)"
                          + (f"; {cx['other']} contest(s) belong to another slate than the loaded one: the sim skips them" if cx["other"] else ""))
    return Response(status_code=200, headers={"HX-Refresh": "true"})


@app.post("/fetch-upcoming")
def fetch_upcoming(request: Request):
    """The picker's Fetch upcoming slates button = scripts/nba/fetch_upcoming.py as a job (no slate: the picker shows it): every
    classic slate in the lobby not held here is loaded into its own directory, then every contest of those slates and each
    one's payout table are stored. One job at a time with the slates' jobs (the runner is the sport's)."""
    from urllib.parse import quote
    if CONSUMER:
        return RedirectResponse(auth.root_of(request) + "/?msg=" + quote("a consumer desk does not fetch DraftKings: the laptop does"), status_code=303)
    if runner.current() is not None or any(j.is_active for j in runner.all()):
        return RedirectResponse(auth.root_of(request) + "/?msg=" + quote("a job is running; the fetch waits for it: press again when it is done"), status_code=303)
    runner.submit("fetch_upcoming", [sys.executable, str(SCRIPTS / "fetch_upcoming.py")], meta=dict(step="fetch_upcoming", slate=None))
    return RedirectResponse(auth.root_of(request) + "/?msg=" + quote("fetching the upcoming slates, their contests and payouts"), status_code=303)


@app.post("/slate")
def switch_slate(request: Request, draft_group: int = Form(...), source: str = Form("lobby"), day: str = Form("")):
    """Load another slate (begin_switch): the picker's button and the slate page's fallback form; opening a slate's page starts
    the same load by itself. A lobby slate is fetched from DraftKings (the consumer asks the laptop for it), an archived one
    restored from its capture (nothing fetched)."""
    with LOCK:
        why = begin_switch(int(draft_group), source)
        if why:
            desk.flash.append(why)
    if day:
        try:
            return RedirectResponse(f"{auth.root_of(request)}/{date.fromisoformat(day).isoformat()}/{int(draft_group)}/", status_code=303)
        except ValueError:
            pass
    return RedirectResponse(auth.root_of(request) + "/desk/", status_code=303)      # the loaded slate's page once the load is done
