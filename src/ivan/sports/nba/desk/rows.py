"""
A team's rows and card: every player's minutes, rates, flags and inputs; the card's alerts.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional
import numpy as np
import pandas as pd
from ivan.sports.nba.names import normalize_name
from ivan.sports.nba.projection.live import override_of
from ivan.sports.nba.backtest.validation import market_points, recent_minutes, review_team

STAT_ORDER = ("points", "rebounds", "assists", "fg3m", "steals", "blocks", "turnovers")      # the grid's stat columns, left to right
STAT_LABELS = {"points": "pts", "rebounds": "reb", "assists": "ast", "fg3m": "3pm", "steals": "stl", "blocks": "blk", "turnovers": "tov"}
ALT_SPAN = 3.0                                                                               # alternates shown in the hover: within this many of the line, per book
HOVER_STATS = STAT_ORDER + ("minutes", "fpts")                                               # what a cell's hover charts: the stat columns, and the min and fpts cells
HOVER_LABELS = dict(STAT_LABELS, minutes="minutes", fpts="fantasy points")
VALUE_X = 5.0                                                                                # the fpts hover's 'reaches value' line: this many fantasy points per $1,000 of salary
STAT_GAP = 0.15                                                                              # a stat cell is amber when our projection sits this far (share) from the books' mean, at least 1


CHART_BINS = 16            # the stat chart's bars: a stat whose range is wider is binned (points in twos or threes)
HIST_CHOICES = (5, 10, 20, 0)  # the team page's "history" choice: his last this many games in every hover's chart and table (0 = this season)
HIST = {"n": 10}             # the choice in force, one for the process (the page's select: ivan.web.nba.team.history_games)
WITHOUT: dict = {}           # team -> the players (NBA keys) the page's "without" choice names: every hover's history and the played-game
                             # panel then read only the team's games none of them played (ivan.web.nba.team.history_without). A view
                             # setting, one for the process; no number the pipeline reads changes
CHART_MIN_GAMES = 5        # fewer games than this in the season and last season's are added to the history
CHART_YMAX = 0.5           # the y axis of every stat chart, whatever the stat or the player: 0 to this share, so heights compare from one
                           # hover to the next. A taller bar (blocks at 0 for a guard) is drawn to the top with its share written on it


def quantile_shares(q: Optional[list]) -> Optional[list]:
    """A player's fantasy points as the share of the worlds at each whole value, from the record's 101 quantiles (each gap between
    two neighbours holds 1% of the worlds, put at its midpoint): the shape stat_chart draws. The quantiles carry a hand fpts
    pin, so the chart does too. None without the quantiles."""
    if not isinstance(q, list) or len(q) < 2:
        return None
    mids = [max(0, int(round(0.5 * (float(a) + float(b))))) for a, b in zip(q[:-1], q[1:])]
    out = [0.0] * (max(mids) + 1)
    for m in mids:
        out[m] += 1.0 / len(mids)
    return [round(x, 4) for x in out]


def stat_chart(history: list, shares: Optional[list], line: Optional[float] = None, ymax: Optional[float] = CHART_YMAX) -> dict:
    """
    The stat hover's chart: the player's own games and our drawn distribution over the same bins. `history` = the stat in each
    game he played, `shares` = the World's share of worlds at each whole value (projection.worlds.stat_shares; None when the
    record has none). Whole values, binned in equal steps when the range passes CHART_BINS. Returns {bins: [{lo, hi, label,
    hist, ours}] (shares of games / of worlds), step, ymax (CHART_YMAX, one fixed axis, for the stat columns; `ymax` None fits it to the
    tallest bar in steps of 10%: the minutes and fantasy point charts, whose bins are wide), n_hist, hist_mean, ours_mean, line_at (the books' line as a
    position in bins from the left edge, None when off the chart), has_ours}.
    """
    h = [int(round(float(x))) for x in history if x is not None and not pd.isna(x)]
    p = [float(x) for x in (shares or [])]
    tail = 0.0
    while len(p) > 1 and tail + p[-1] < 0.01:                 # the last 1% of the worlds: a tail the eye cannot see that only widens the bins
        tail += p.pop()
    top = max([max(h) if h else 0, len(p) - 1, int(np.ceil(line)) if line is not None else 0, 1])
    step = int(np.ceil((top + 1) / CHART_BINS))
    n_bins = int(np.ceil((top + 1) / step))
    bins = []
    for k in range(n_bins):
        lo, hi = k * step, (k + 1) * step - 1
        bins.append(dict(lo=lo, hi=hi, label=str(lo) if step == 1 else f"{lo}-{hi}",
                         hist=(sum(1 for x in h if lo <= x <= hi) / len(h)) if h else 0.0, ours=float(sum(p[lo:hi + 1]))))
    if ymax is None:
        ymax = max(0.1, float(np.ceil(10 * max([max(b["hist"], b["ours"]) for b in bins] + [0.0]) - 1e-9)) / 10)
    tot = sum(p)
    return dict(bins=bins, step=step, ymax=ymax, n_hist=len(h), hist_mean=(sum(h) / len(h)) if h else None,
                ours_mean=(sum(i * x for i, x in enumerate(p)) / tot) if tot > 0 else None, has_ours=tot > 0,
                line_at=None if line is None else (float(line) + 0.5) / step)


def _split_props(rows: list, line) -> tuple[list, list, int]:
    """The hover's two parts from every (book, line) on file: the main lines by line, lowest first (one row each: posted, book, line,
    over, under; a row posted before the player's status moved is kept and flagged `stale`) and the alternates condensed to one row per
    book, the lines within ALT_SPAN of the consensus line (the median main line when there is none) with their over price, and how
    many more the book posts; stale alternates are left out. An alternate market prices overs only. Third: the stale count."""
    main = sorted((b for b in rows if not b["alt"]), key=lambda b: (float(b["line"]) if b.get("line") is not None else 0.0, str(b["book"])))
    alts = [b for b in rows if b["alt"] and not b.get("stale")]
    n_stale = sum(1 for b in rows if b.get("stale"))
    if not alts:
        return main, [], n_stale
    centre = float(line) if line is not None and not pd.isna(line) else (float(np.median([b["line"] for b in main])) if main else float(np.median([b["line"] for b in alts])))
    out = []
    for book in sorted({b["book"] for b in alts}):
        mine = sorted((b for b in alts if b["book"] == book), key=lambda b: b["line"])
        near = [b for b in mine if abs(b["line"] - centre) <= ALT_SPAN]
        out.append(dict(book=book, text=" · ".join(f"{b['line']:g} {b['over']}" for b in near), more=len(mine) - len(near), date=max((b["date"] or "") for b in mine)))
    return main, out, n_stale
from ivan.sports.nba.projection import rotation as ROT
from ivan.sports.nba.projection.book_minutes import book_minutes
from .state import MARKET_GAP, MINUTES_DEV, NEAR_TIP_MIN, ROTATION_MIN
from ivan.sports.nba import slates as S


class RowsMixin:
    def starters_of(self, team: str) -> Optional[set]:
        """Rotowire's lineup with the hand starter overrides applied; None when there is no lineup and no override."""
        base = self.slate.starters.get(team)
        ov = {normalize_name(p.name): override_of(self.overrides, normalize_name(p.name)).get("starter") for p in self.players(team)}
        ov = {n: v for n, v in ov.items() if v is not None}
        if base is None and not ov:
            return None
        out = set(base or ())
        for n, v in ov.items():
            (out.add if float(v) > 0 else out.discard)(n)
        return out

    def priced_total(self, team: str, name: str) -> Optional[float]:
        """A priced player's projected total as it stands (his book total): kept when only his minutes change."""
        ov = override_of(self.overrides, name)
        if ov.get("minutes") is not None and ov.get("fppm") is not None:
            return float(ov["minutes"]) * float(ov["fppm"])
        r = self.proj.get(team)
        if r is None or name not in r.index or not bool(r.loc[name].get("priced")):
            return None
        return float(r.loc[name, "fpts_mean"])

    def review(self, team: str) -> dict:
        """The rotation review (ivan.sports.nba.backtest.validation.review_team): provenance of every player's minutes and the flags."""
        if getattr(self, "_recent", None) is None or self._recent_stamp != self.pool_stamp:
            self._recent = recent_minutes(self.slate.box); self._recent_stamp = self.pool_stamp
        return review_team(self.slate, team, self.proj[team], self._recent, market_points(self.session), self.pins())

    def without_of(self, team: str) -> list:
        """The players the page's "without" choice names for the team (WITHOUT), as NBA keys."""
        return list(WITHOUT.get(team) or [])

    def games_without(self, team: str, names: Optional[list] = None) -> Optional[list]:
        """The team's games none of `names` (default: the page's "without" choice) played, newest first: [{game_id, date}]. A man
        counts as not playing when he has no minutes in the game's box score (out, not used, or not on the team yet). None when
        no one is named (no filter)."""
        names = [normalize_name(n) for n in (self.without_of(team) if names is None else names)]
        if not names:
            return None
        from ivan.sports.nba.projection import rotation as PROT
        return PROT.games_without(self.slate.box, team, names)

    def without_filter(self, name: str, games: list) -> list:
        """`games` (a player's recent list, newest first) cut to the games the team he is with now played without the men the
        page names for it (his games with an earlier team go too: other teammates). His own list is left whole when he is one
        of the men named (he played none of those games)."""
        if not games:
            return games
        team = games[0].get("team")
        sel = self.without_of(team)
        if not sel or normalize_name(name) in {normalize_name(x) for x in sel}:
            return games
        keep = {x["game_id"] for x in (self.games_without(team) or [])}
        return [g for g in games if g.get("team") == team and g.get("game_id") in keep]

    def without_card(self, team: str, rows: list) -> dict:
        """What the "without" picker shows: the team's players to choose from (the ones named first, then by usual minutes) and how
        many games match."""
        sel = self.without_of(team)
        games = self.games_without(team)
        opts = sorted(({"key": r["key"], "name": r["name"], "on": r["key"] in sel, "hist": r.get("hist_min") or 0.0} for r in rows),
                      key=lambda x: (not x["on"], -x["hist"]))
        known = {o["key"] for o in opts}
        opts = [{"key": k, "name": k.title(), "on": True, "hist": 0.0} for k in sel if k not in known] + opts
        return dict(names=[o["name"] for o in opts if o["on"]], sel=sel, options=opts, games=None if games is None else len(games))

    def recent_shaded(self, name: str) -> list[dict]:
        """The player's recent games (Desk.recent: his team's last games, played or not) with each game's context from his team's side that night (game_context): margin,
        shade ("g-blow" a blowout, "g-inj" a regular absent or a rotation player gone early, his own absence not counted) and why."""
        out = []
        n = HIST["n"]; today = datetime.now().date(); start = datetime(today.year if today.month >= 10 else today.year - 1, 10, 1).date().isoformat()
        mine = self.without_filter(name, self.recent.get(name, []))
        for g in (mine[:n] if n else [g for g in mine if g["date"] >= start]):
            c = self.game_context(g["team"]).get(g.get("game_id")) or {}
            others = [n for n in (c.get("absent") or []) if normalize_name(n) != normalize_name(name)]
            inj = bool(others or [n for n in (c.get("left_early") or []) if normalize_name(n) != normalize_name(name)])
            shade = " ".join(x for x, on in (("g-blow", c.get("not_close")), ("g-inj", inj)) if on)
            out.append(dict(g, margin=c.get("margin"), shade=shade, why=c.get("why", "") if shade else ""))
        return out

    def team_rows(self, team: str) -> list[dict]:
        proj, hist = self.proj[team], self.hist_only[team]
        review_flags = {r["name"]: r["flags"] for r in self.review(team)["rows"]}
        state = self.slate.state
        starters = self.starters_of(team)
        confirmed = self.slate.starters_confirmed.get(team, False)
        mk = self.market_means()
        sib = self.sibling_changes()
        elsewhere = {c["key"]: c for c in (sib["changes"] if sib else [])}
        rows = []
        for p in self.players(team):
            name = normalize_name(p.name)
            s = state.loc[name] if name in state.index else None
            r = proj.loc[name] if name in proj.index else None
            fringe = bool(r is not None and r.get("fringe", False))
            fr_p = None if not fringe else float(r.get("fringe_p") or 0.0); fr_min = None if not fringe else float(r.get("fringe_minutes") or 0.0)
            r = None if fringe else r                                   # a fringe row is "no minutes" on the card; its chance rides along
            h = hist.loc[name] if name in hist.index else None
            status = (p.status or "").upper()
            out = r is None
            nomin = out and name in ((self.rot.get(team) or {}).get("zero_minutes") or [])
            starter = None if starters is None else (name in starters)
            flags = []
            hist_min = float(s["min_ewm"]) * float(s.get("play_ewm", 1.0)) if s is not None else None
            if nomin:
                flags.append("no minutes in the rotation")
            elif out and status != "OUT":
                flags.append("scratched")
            if status == "OUT" and hist_min and hist_min >= ROTATION_MIN:
                flags.append(f"out, frees {hist_min:.0f} min")
            if status in ("Q", "GTD", "D") and hist_min and hist_min >= ROTATION_MIN:
                flags.append("questionable")
            if name in elsewhere and (elsewhere[name]["down"] or (hist_min and hist_min >= ROTATION_MIN)):
                flags.append(f"{elsewhere[name]['there']} on the {sib['label']} slate's pool, refreshed {sib['refreshed_at']:%H:%M} (here {elsewhere[name]['here']}): refresh this slate")
            if starter and s is not None and float(s["start_ewm"]) < 0.5:
                flags.append("new starter")
            if starter is False and s is not None and float(s["start_ewm"]) > 0.6 and not out:
                flags.append("benched")
            if r is not None and hist_min is not None and abs(float(r["minutes"]) - hist_min) >= MINUTES_DEV:
                flags.append(f"{float(r['minutes']) - hist_min:+.0f} min vs history")
            if r is not None and s is None:
                flags.append("no history")
            market = mk.get(name)
            if market and h is not None and s is not None and h["fpts_mean"] > 0:
                gap = market / float(h["fpts_mean"]) - 1
                if abs(gap) >= MARKET_GAP:
                    flags.append(f"market {gap:+.0%} vs history")
            if r is not None and not r.get("priced") and float(r["minutes"]) >= 20:
                flags.append("unpriced")
            if r is not None and not pd.isna(r.get("p_cut", np.nan)) and float(r["p_cut"]) >= 0.3 and float(r["minutes"]) >= 10:
                flags.append(f"cut-prone: {float(r['p_cut']):.0%} of nights under 8 min")
            if r is not None and r.get("minutes_p90") is not None and not pd.isna(r.get("minutes_p90")) and float(r["minutes_p90"]) > 48:
                flags.append(f"impossible band: p90 {float(r['minutes_p90']):.0f} min")
            if r is not None and not pd.isna(r.get("fpts_std", np.nan)) and float(r["fpts_mean"]) >= 8 and float(r["fpts_std"]) > 1.2 * float(r["fpts_mean"]):
                flags.append(f"distribution suspect: sd {float(r['fpts_std']):.0f} on a mean of {float(r['fpts_mean']):.0f}")
            flags += [f for f in review_flags.get(name, []) if not f.startswith(("questionable", "pinned"))]
            # the flags as cell colours: which column each one belongs to, and how loud
            cells = {"name": [], "min": [], "hist": [], "fpm": []}
            for f in flags:
                if f.startswith(("out", "scratched", "questionable")):
                    cells["name"].append(f)
                elif f.startswith(("new team", "no history")):
                    cells["hist"].append(f)
                elif f.startswith("market"):
                    cells["fpm"].append(f)
                else:
                    cells["min"].append(f)
            rotation = r is not None and float(r["minutes"]) >= ROTATION_MIN      # the deep bench's quirks are not worth a colour
            loud = {k: ("bad" if any(x.startswith(("dnp-prone", "deep bench", "out", "scratched", "impossible band", "distribution suspect")) for x in v)
                        else "warn" if v and (rotation or k == "name") else "") for k, v in cells.items()}
            sa = self.season.get(name, {})
            cur, last_season = sa.get("season"), sa.get("last")
            fpts = None if r is None else float(r["fpts_mean"])                       # the World's mean (a hand fpts pin over it)
            sd = None if r is None or pd.isna(r.get("fpts_std", np.nan)) else float(r["fpts_std"])
            fm = None if r is None else r.get("fpts_model", np.nan)
            fpts_model = None if r is None else (float(fm) if fm is not None and not pd.isna(fm) else fpts)
            plan = None if r is None else float(r["minutes"]) * float(r["fpm"])         # the mapping's total: minutes x fantasy points per minute
            fpl = None if r is None else r.get("fpts_played", np.nan)                  # his mean over the worlds he gets on the floor (after his level)
            fpts_played = None if fpl is None or pd.isna(fpl) else float(fpl)
            q = None if r is None else r.get("quantiles")
            q = q if isinstance(q, list) and len(q) == 101 else None
            min_sim = None if r is None or pd.isna(r.get("minutes_sim", np.nan)) else float(r["minutes_sim"])
            if fringe and name in proj.index and not pd.isna(proj.loc[name].get("minutes_sim", np.nan)):
                min_sim = float(proj.loc[name]["minutes_sim"])              # what the World drew for him across his play-worlds
            p_cut = None if r is None or pd.isna(r.get("p_cut", np.nan)) else float(r["p_cut"])
            # the share of the worlds he gets on the floor: his hand play chance, else what the last draw gave him (a zero-minute
            # man: the chance he gets his few minutes); None before a draw
            p_zero_now = None if r is None or pd.isna(r.get("p_zero", np.nan)) else float(r["p_zero"])
            if fringe:
                play = fr_p
            elif out:
                play = None
            elif override_of(self.overrides, name).get("play") is not None:
                play = min(1.0, max(0.0, float(override_of(self.overrides, name)["play"]) / 100.0))
            else:
                play = None if p_zero_now is None else 1.0 - p_zero_now
            p_zero = None if r is None or pd.isna(r.get("p_zero", np.nan)) else float(r["p_zero"])
            opt = self.optimal_of(p.id)
            ov = override_of(self.overrides, name)
            mk = self.market_rows.get(name, {})
            stats = []
            for st in STAT_ORDER:                                   # one entry per stat column, out or not (the cells must line up)
                m = mk.get(st, {}); pv = None if r is None else float(r[f"proj_{st}"]); mean = m.get("mean")
                sv = None if r is None or pd.isna(r.get(f"sim_{st}", np.nan)) else float(r[f"sim_{st}"])
                stats.append(dict(stat=st, label=STAT_LABELS[st], proj=pv, sim=sv, line=m.get("line"), mean=mean, books=m.get("books"), odds=m.get("odds"),
                                  priced=st in mk, basis=m.get("basis"),
                                  pinned=st in (list(r.get("stat_pinned") or []) if r is not None else []),
                                  gap=bool(r is not None and st in mk and mean and pv is not None and abs(pv - float(mean)) >= max(STAT_GAP * float(mean), 1.0))))
            bm = self.book_minutes_of(name) if not out else None
            rows.append(dict(id=p.id, name=p.name, key=name, salary=p.salary, pos=p.position, status=status if status != "NONE" else "", nomin=nomin,
                             book_min=None if bm is None else round(bm["minutes"], 1), book_src=None if bm is None else bm["source"],
                             book_by=None if bm is None else bm["by_stat"],
                             starter=("S" if starter else ("" if starter is not None else "?")),
                             confirmed=confirmed, out=out,
                             hist_min=hist_min, minutes=None if r is None else float(r["minutes"]),
                             min_p10=None if r is None or pd.isna(r.get("minutes_p10", np.nan)) else float(r["minutes_p10"]),
                             min_p90=None if r is None or pd.isna(r.get("minutes_p90", np.nan)) else float(r["minutes_p90"]),
                             pinned=ov.get("minutes") is not None, pin=ov.get("minutes"), starter_pin=ov.get("starter"),
                             fppm_pin=ov.get("fppm"), low_pin=ov.get("min_low"), high_pin=ov.get("min_high"), stats=stats,
                             fpts_pin=ov.get("fpts"), pub_pin=ov.get("pub"), fpts_model=fpts_model, fpts_plan=plan, fpts_played=fpts_played,
                             p10=None if q is None else q[10], p50=None if q is None else q[50], p90=None if q is None else q[90], min_sim=min_sim,
                             opt=opt.get("share"), opt_mean=bool(opt.get("in_mean")), p_cut=p_cut, **self.sit_of(r), play=play, play_pin=ov.get("play"), cap_pin=ov.get("cap"), cap=self.cap_of(r, ov), p_zero=p_zero, fringe=fringe, fringe_p=fr_p, fringe_minutes=fr_min,
                             minutes_sd=None if r is None or r.get("minutes_sd") is None or pd.isna(r.get("minutes_sd")) else float(r["minutes_sd"]),
                             layer=self._layer_of(name), local=dict(self.local_overrides.get(name, {})), published_pins=self._published_of(name),
                             fpts=fpts, sd=sd,
                             fpm=None if r is None else float(r["fpm"]),
                             season_games=cur["games"] if cur else 0, season_min=cur["minutes"] if cur else None, season_fpm=cur["fpm"] if cur else None,
                             last_games=last_season["games"] if last_season else 0, last_min=last_season["minutes"] if last_season else None,
                             last_fpm=last_season["fpm"] if last_season else None,
                             value=None if fpts is None or not p.salary else fpts / (p.salary / 1000.0),
                             own=None if p.ownership in (None, 0) else float(p.ownership), pub=getattr(p, "pub_fpts", None), pub_source=getattr(p, "pub_source", None),
                             hist_fpts=None if h is None else float(h["fpts_mean"]), market=market,
                             dk_avg=p.dk_avg_fpts, priced=bool(r is not None and r.get("priced")), recent=self.recent_shaded(name),
                             team=p.team, opp=p.opponent,
                             usage=None if r is None else float(r["usage_mult"]), flags=flags,
                             cells={k: " · ".join(v) for k, v in cells.items()}, loud=loud))
        # starters first, then the players who are out, then the rest of the bench; minutes descending within each group
        rows.sort(key=lambda x: (0 if (x["starter"] == "S" and not x["out"]) else (1 if x["out"] else 2), -(x["minutes"] or 0), -(x["salary"] or 0)))
        return rows

    def stat_hover(self, team: str, name: str, stat: str) -> dict:
        """A cell's hover (fetched when the cell is hovered): a chart of the player's own games against the distribution the World drew
        for tonight (stat_chart: his games played this season, last season's added when there are under CHART_MIN_GAMES; ours from the
        team's stored draw, the worlds every number on the card is the mean of), the books' line on it; beside it ours, the books'
        mean over the minutes it was priced at, the consensus line and prices, each book's main line (set-aside lines flagged
        stale), how many lines are set aside and when he was last downgraded. `stat` "minutes" and "fpts" (the min and fpts
        cells) chart the drawn minutes and fantasy points the same way, with what the draw says about them under `drawn`
        (minutes: the set number, the median, the 10-90 band, the share of worlds he plays and the share under 8 minutes; fpts:
        mean, sd, 10-50-90 and the share of worlds at VALUE_X points per $1,000) and no books."""
        r = self.proj.get(team)
        row = None if r is None or name not in r.index else r.loc[name]
        p = next((x for x in self.players(team) if normalize_name(x.name) == name), None)
        if stat in ("minutes", "fpts"):
            return self.draw_hover(name, stat, row, p)
        m = self.market_rows.get(name, {}).get(stat, {})
        pv = None if row is None else float(row[f"proj_{stat}"])
        main, alts, n_stale = _split_props(self.prop_rows_for(name, stat), m.get("line"))
        season, span = self.season_games(name)
        dist = None if r is None or name not in r.index or "stat_dist" not in r.columns else r.loc[name, "stat_dist"]
        chart = stat_chart(list(season[stat]) if stat in season.columns else [], dist.get(stat) if isinstance(dist, dict) else None, m.get("line"))
        chart.update(span=span, hist_min=float(season.minutes.mean()) if len(season) else None,
                     ours_min=None if r is None or name not in r.index else float(r.loc[name, "minutes"]))
        return dict(stat=stat, label=STAT_LABELS.get(stat, stat), short=STAT_LABELS.get(stat, stat), games=self.stat_games(name, stat),
                    proj=pv, mean=m.get("mean"), basis=m.get("basis"), line=m.get("line"), odds=m.get("odds"), chart=chart,
                    pin=self.local_overrides.get(name, {}).get(stat), published=(self._published_of(name) or {}).get(stat) if self._layer_of(name).get(stat) == "published" else None,
                    rows=main, alts=alts, stale=n_stale,
                    status_at=None if p is None or p.status_changed_at is None else p.status_changed_at.strftime("%H:%M"))

    @staticmethod
    def sit_of(row) -> dict:
        """The row's own sit numbers for the page: p_sit (tonight's chance he sits while available, projection.cuts.sit_probability),
        sit_ewm (his own recent rate of it) and sit_games (the available games behind it); None where the record has none."""
        num = lambda k: None if row is None or row.get(k) is None or pd.isna(row.get(k)) else float(row.get(k))   # noqa: E731
        return dict(p_sit=num("p_sit"), sit_ewm=num("sit_ewm"), sit_games=None if num("sit_games") is None else int(num("sit_games")))

    @staticmethod
    def cap_of(row, ov: dict) -> Optional[float]:
        """The most regulation minutes the draw lets him play tonight: the number typed in the max box, else the ceiling read from his
        minutes (gamesim.stints.minute_caps under config gamesim.minute_cap); None when he has no minutes or the ceiling is off."""
        if ov.get("cap") is not None:
            return float(ov["cap"])
        if row is None or pd.isna(row.get("minutes", np.nan)) or float(row["minutes"]) <= 0:
            return None
        from ivan.sports.nba.gamesim.stints import minute_caps
        from ivan.sports.nba.gamesim.world import minute_cap_setting
        caps = minute_caps([float(row["minutes"])], minute_cap_setting())
        return None if caps is None else float(caps[0])

    def book_minutes_of(self, name: str) -> Optional[dict]:
        """The minutes the books price him for tonight (projection.book_minutes: a minutes market, else his props over his own rates)."""
        st = self.slate.state
        return book_minutes({k: v.get("mean") for k, v in self.market_rows.get(name, {}).items()}, st.loc[name] if name in st.index else None, self.slate.hist.league_rates)

    def season_games(self, name: str) -> tuple:
        """The history the hovers' charts draw: the games he played among his team's last HIST["n"] ("last 10": the same games
        as the table under the chart, the ones he sat left out of the bars), or with the choice at 0 the games he played this season
        ("this season"; last season's are added when there are under CHART_MIN_GAMES: "this season and last")."""
        box = self.slate.box
        if HIST["n"]:
            mine = self.without_filter(name, self.recent.get(name, []))
            ids = {g["game_id"] for g in mine[:HIST["n"]] if g.get("played")}      # the table's games (his team's last n), the ones he played
            cut = len(mine) != len(self.recent.get(name, []))
            return box[(box.player_name == name) & box.game_id.astype(str).isin(ids) & box.played], f"of his team's last {HIST['n']}" + (" without the men named" if cut else "")
        mine = box[(box.player_name == name) & box.played]
        kept = self.without_filter(name, self.recent.get(name, []))
        if len(kept) != len(self.recent.get(name, [])):
            mine = mine[mine.game_id.astype(str).isin({g["game_id"] for g in kept})]
        today = datetime.now().date(); start = datetime(today.year if today.month >= 10 else today.year - 1, 10, 1).date()
        season = mine[mine.game_date >= start]
        span = "this season"
        if len(season) < CHART_MIN_GAMES and len(mine) > len(season):
            season = mine[mine.game_date >= datetime(start.year - 1, 10, 1).date()]; span = "this season and last"
        return season, span

    def stat_games(self, name: str, stat: str) -> list:
        """The player's recent games for a hover's table (recent_shaded: newest first, each with its context and why it is shaded)
        with `value`, what he put up in `stat` (a box score column) that game; None when he did not play."""
        box = self.slate.box
        if stat not in box.columns:
            return []
        mine = box[box.player_name == name]
        val = {str(g): float(v) for g, v in zip(mine.game_id, mine[stat]) if v is not None and not pd.isna(v)}
        return [dict(g, value=round(val[g["game_id"]], 1) if g.get("played") and g.get("game_id") in val else None) for g in self.recent_shaded(name)]

    def draw_hover(self, name: str, stat: str, row, p) -> dict:
        """stat_hover for the min and fpts cells: the drawn minutes (the record's minutes_dist) or fantasy points (its quantiles)
        over his own games, and the draw's numbers for the legend. No books: neither is priced."""
        num = lambda k: None if row is None or row.get(k) is None or pd.isna(row.get(k)) else float(row.get(k))   # noqa: E731
        season, span = self.season_games(name)
        if stat == "minutes":
            d = None if row is None else row.get("minutes_dist")
            shares = d if isinstance(d, list) and d else None
            pz = num("p_zero")
            drawn = dict(set=num("minutes"), med=num("minutes_med"), mean=num("minutes_sim"), p10=num("minutes_p10"), p90=num("minutes_p90"),
                         plays=None if pz is None else 1.0 - pz, under=None if shares is None else float(sum(shares[:8])), **self.sit_of(row))
            bm = self.book_minutes_of(name)
            drawn.update(book=None if bm is None else round(bm["minutes"], 1), book_src=None if bm is None else bm["source"], book_by=None if bm is None else bm["by_stat"])
            chart = stat_chart(list(season["minutes"]), shares, line=num("minutes"), ymax=None)      # the set minutes: the dashed line on the chart
            chart["line_label"] = None if num("minutes") is None else f"set {num('minutes'):g}"
            proj = None
        else:
            q = None if row is None else row.get("quantiles")
            q = q if isinstance(q, list) and len(q) == 101 else None
            sal = float(p.salary) if p is not None and p.salary else None
            need = None if sal is None else VALUE_X * sal / 1000.0
            drawn = dict(mean=num("fpts_mean"), sd=num("fpts_std"), p10=None if q is None else q[10], p50=None if q is None else q[50], p90=None if q is None else q[90],
                         need=need, value_x=VALUE_X, value=None if q is None or need is None else float(sum(1 for x in q[1:] if x >= need)) / 100.0)
            chart = stat_chart(list(season["dk_fpts"]), quantile_shares(q), ymax=None)
            proj = num("fpts_mean")
        chart.update(span=span, hist_min=float(season.minutes.mean()) if len(season) else None, ours_min=num("minutes"))
        return dict(stat=stat, label=HOVER_LABELS[stat], short="fpts", games=self.stat_games(name, "dk_fpts") if stat == "fpts" else [], proj=proj, mean=None, basis=None, line=num("minutes") if stat == "minutes" else None, odds=None, chart=chart, drawn=drawn,
                    pin=self.local_overrides.get(name, {}).get(stat), published=None, rows=[], alts=[], stale=0, status_at=None)

    def team_card(self, team: str, now: datetime) -> dict:
        rows = self.team_rows(team)
        tip = self.tip(team)
        mins_to_tip = (tip - now).total_seconds() / 60 if tip else None
        starters = self.starters_of(team)
        confirmed = self.slate.starters_confirmed.get(team, False)
        alerts = []
        for r in rows:
            for f in r["flags"]:
                if f.startswith("out, frees") or f == "scratched":
                    alerts.append(("bad", f"{r['name']}: {f}"))
                elif " slate's pool, refreshed " in f:                      # a status a fresher sibling slate knows: bad when it rules him out
                    alerts.append(("bad" if f.split(" on the ")[0] in ("OUT", "O", "IR", "SUSP") else "warn", f"{r['name']}: {f}"))
                elif f == "no minutes in the rotation":
                    if (r["hist_min"] or 0) >= ROTATION_MIN:
                        alerts.append(("warn", f"{r['name']}: {f} ({r['hist_min']:.0f} min history)"))
                elif f in ("new starter", "benched") or f.startswith("market"):
                    alerts.append(("warn", f"{r['name']}: {f}"))
                elif f == "questionable":
                    alerts.append(("warn", f"{r['name']}: questionable ({r['hist_min']:.0f} min)"))
                elif f.endswith("vs history") and r["minutes"] and r["minutes"] >= 12:
                    alerts.append(("info", f"{r['name']}: {f}"))
                elif f.startswith(("dnp-prone", "deep bench", "impossible band", "distribution suspect")):
                    alerts.append(("bad", f"{r['name']}: {f}"))
                elif f.startswith(("new team", "above recent", "market implies", "no history")) and r["minutes"] and r["minutes"] >= 10:
                    alerts.append(("warn", f"{r['name']}: {f}"))
        if starters is None:
            alerts.append(("warn" if (mins_to_tip is not None and mins_to_tip <= NEAR_TIP_MIN) else "info", "no lineup from Rotowire"))
        elif not confirmed and mins_to_tip is not None and mins_to_tip <= NEAR_TIP_MIN:
            alerts.append(("warn", "lineup still expected, not confirmed"))
        avail = [r for r in rows if not r["out"]]
        base_sum = sum((r["hist_min"] or 0) for r in avail)
        if abs(base_sum - 241) >= 25:
            alerts.append(("info", f"history minutes of the available roster sum to {base_sum:.0f} (team gets 241)"))
        rv = self.review(team)
        alerts += [(k, t) for k, t in rv["alerts"] if t.startswith("rotation depth")]
        unpriced = [r for r in avail if not r["priced"] and (r["minutes"] or 0) >= 20]
        if unpriced:
            alerts.append(("info", f"{len(unpriced)} rotation players unpriced"))
        score = sum({"bad": 10, "warn": 3, "info": 1}[k] for k, _ in alerts)
        team_fpts = float(self.proj[team]["fpts_mean"].sum()) if len(self.proj[team]) else 0.0
        plan_fpts = float((self.proj[team]["minutes"] * self.proj[team]["fpm"]).sum()) if len(self.proj[team]) else 0.0
        assigned = sum((r["minutes"] or 0) for r in avail)
        to_place = (241.0 - assigned) if any(r["pinned"] for r in rows) else 0.0
        if abs(to_place) < 1.5:
            to_place = 0.0
        return dict(team=team, opp=next((p.opponent for p in self.players(team)), ""), tip=tip, mins_to_tip=mins_to_tip,
                    assigned=assigned, to_place=to_place, rotation_drawn=ROT.drawn_path(team).exists(), rotation=self.rotation(team), mapped=self.mapped_state(team),
                    questions=self.questions(team, now), scenarios=self.scenario_list(team),
                    published=dict(grid=ROT.drawn_source(team), pins=sum(1 for r in rows if "published" in r.get("layer", {}).values()),
                                   own=sum(1 for r in rows if "local" in r.get("layer", {}).values()), consumer=S.published_pins() is not None or (S.is_consumer() and S.published_rotations_dir().is_dir())),
                    last_game=self.game_grid(team), notes=self.team_notes(team),
                    changes=((getattr(self, "changes", None) or {}).get("teams") or {}).get(team, []), changes_at=(getattr(self, "changes", None) or {}).get("at"),
                    locked=bool(mins_to_tip is not None and mins_to_tip < 0), alerts=alerts, score=score,
                    starters="confirmed" if confirmed else ("expected" if starters else "none"),
                    n_out=sum(1 for r in rows if r["out"]), n_pinned=sum(1 for r in rows if r["pinned"]),
                    team_fpts=team_fpts, plan_fpts=plan_fpts, trailing=self.slate.team_fpts.get(team), rows=rows, info={r["key"]: r for r in rows},
                    world=self.world.get(team) or {}, optimal=self.optimal_status(),
                    n_book=sum(1 for r in rows if r.get("book_min") is not None), hist_n=HIST["n"], hist_choices=HIST_CHOICES, without=self.without_card(team, rows))
