# src/ivan/core/draft.py
"""
Snake drafts into a large tournament (DraftKings Battle Royale): the numerics, no I/O and no sport.

A lobby of `lobby_size` drafts in snake order, each team filling the spec's seats (2 G, 2 F/C, 2 UTIL, 1 BENCH for NBA);
no salary. Every lobby's teams enter one tournament, so the same player is on many teams and a team is paid by its rank
among all of them. A team scores its best legal set of counted seats in each world (best 6 of 7: the bench seat is not
counted, so whoever scores least among those that can be left out is the bench that night).

    DraftSpec, Seat          the format: lobby size and the seats (count, the positions each takes, counted or not)
    Pool                     the players: names, seat mask, our mean, the public's number, the draws S (worlds x players)
    Contest                  the tournament a draft is in: entries, fee, the payout table by rank
    PickNoise                how a drafter sees the public number: the ownership field's noise (a provider's followers and
                             the rest), one view per drafter for the whole draft
    simulate(...)            the draft rolled forward in many lobbies at once: every other seat takes the best player by its
                             view that its roster can still seat, one seat (mine) the best by our mean
    team_scores(...)         rosters -> points per world (best legal counted set)
    build_field(...)         lobbies drafted by the pick model, scored in every world, read at the contest's real size: per
                             world the score each payout tier needs. What a team is paid is then a lookup (Field.value)
    rank_candidates(...)     each candidate taken at my next pick, the rest of the draft rolled forward (the same noise for
                             every candidate), my finished team's expected payout: the board's order

The pick model is the ownership field's noise applied to a draft, unchecked against real drafts until some are on file (the sport's draft records keep every pick for that), and the
ranking has no backtest: it is the contest sim's logic (payout by rank against a simulated field, over the same worlds
the lineups are simulated on) applied to a draft.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

NEG = -1e30


# ----------------------------------------------------------------------------- the format
@dataclass(frozen=True)
class Seat:
    name: str
    count: int
    positions: Optional[frozenset] = None      # None: anyone
    counted: bool = True                       # False: a bench seat (drafted, not in the score)


@dataclass(frozen=True)
class DraftSpec:
    lobby_size: int
    seats: Tuple[Seat, ...]

    @property
    def rounds(self) -> int:
        return sum(s.count for s in self.seats)

    @property
    def n_counted(self) -> int:
        return sum(s.count for s in self.seats if s.counted)

    @property
    def n_picks(self) -> int:
        return self.lobby_size * self.rounds

    def seat_of_pick(self, k: int) -> int:
        """Who is on the clock at pick k (0-based), 0-based seat: the order turns round every round."""
        r, i = divmod(int(k), self.lobby_size)
        return i if r % 2 == 0 else self.lobby_size - 1 - i

    def picks_of(self, seat: int) -> List[int]:
        return [k for k in range(self.n_picks) if self.seat_of_pick(k) == seat]

    def mask(self, positions: Iterable[str]) -> int:
        """The seats a player of these positions can sit in, as bits (seat i -> bit i)."""
        pos = {str(p).strip().upper() for p in positions if str(p).strip()}
        m = 0
        for i, s in enumerate(self.seats):
            if s.positions is None or (pos & s.positions):
                m |= 1 << i
        return m

    @classmethod
    def from_config(cls, d: dict) -> "DraftSpec":
        seats = tuple(Seat(name=str(s["name"]), count=int(s["count"]),
                           positions=None if not s.get("positions") else frozenset(str(p).upper() for p in s["positions"]),
                           counted=bool(s.get("counted", True))) for s in d["seats"])
        return cls(lobby_size=int(d.get("lobby_size", 6)), seats=seats)


class _Hall:
    """Whether a set of players (counted by seat mask) fits the seats: Hall's condition over every set of seat kinds T (the
    players who can sit only inside T are no more than T's seats). `counted_only` leaves the bench seats out."""

    def __init__(self, spec: DraftSpec, counted_only: bool):
        k = len(spec.seats)
        caps = [s.count if (s.counted or not counted_only) else 0 for s in spec.seats]
        n = 1 << k
        self.cap = np.array([sum(caps[i] for i in range(k) if t >> i & 1) for t in range(n)], dtype=np.int64)
        self.sub = np.array([[1 if (m & ~t) == 0 else 0 for t in range(n)] for m in range(n)], dtype=np.int64)    # [mask, T]: mask inside T
        self.n = n

    def fits(self, cnt: np.ndarray) -> np.ndarray:
        """cnt [..., masks] -> [...] bool."""
        return (cnt @ self.sub <= self.cap).all(-1)

    def can_add(self, cnt: np.ndarray) -> np.ndarray:
        """cnt [..., masks] -> [..., masks] bool: one more player of that mask still fits."""
        slack = self.cap - cnt @ self.sub
        return ((slack[..., None, :] >= 1) | (self.sub == 0)).all(-1)


@dataclass
class Pool:
    names: List[str]
    mask: np.ndarray                 # [P] seat bits (DraftSpec.mask)
    ours: np.ndarray                 # [P] our mean
    public: np.ndarray               # [P] what the other drafters rank by
    S: np.ndarray                    # [W, P] the draws
    meta: List[dict] = field(default_factory=list)       # per player: team, position, ... (the board's columns)

    def __len__(self) -> int:
        return len(self.names)

    def index(self) -> dict:
        return {n: i for i, n in enumerate(self.names)}


@dataclass(frozen=True)
class Contest:
    contest_id: int
    name: str
    entries: int
    fee: float
    tiers: Tuple[Tuple[int, int, float], ...]        # (first rank, last rank, prize), best first

    @property
    def paid(self) -> int:
        return max((t[1] for t in self.tiers), default=0)

    @property
    def prizes(self) -> float:
        return float(sum((t[1] - t[0] + 1) * t[2] for t in self.tiers))


# ----------------------------------------------------------------------------- the draft, many lobbies at once
def _start(spec: DraftSpec, pool: Pool, picks: Sequence[int], n: int, hall: _Hall):
    P = len(pool)
    avail = np.ones((n, P), dtype=bool)
    cnt = np.zeros((n, spec.lobby_size, hall.n), dtype=np.int64)
    rosters = np.full((n, spec.lobby_size, spec.rounds), -1, dtype=np.int64)
    for k, i in enumerate(picks):
        seat = spec.seat_of_pick(k)
        if i is not None and i >= 0:
            avail[:, i] = False
            cnt[:, seat, pool.mask[i]] += 1
            rosters[:, seat, k // spec.lobby_size] = i
    return avail, cnt, rosters


@dataclass(frozen=True)
class PickNoise:
    """
    How one drafter sees the public number: the ownership field's two groups (the sport's field sampler; NBA:
    ivan.sports.nba.field.model.simulate_field and its fitted file). A drafter is drawn once and keeps his view for the
    whole draft:
        follows a provider (share optimizer_share)   view_i = public_i x (1 + d_ki + sigma_personal x e_i), provider k one of
                                                     `providers`, d_k ~ N(0, sigma_provider) per player, shared by its followers
        on his own (the rest)                        view_i = public_i x (1 + sigma_casual x e_i)
    """
    optimizer_share: float = 0.5
    sigma_provider: float = 0.04
    sigma_personal: float = 0.06
    sigma_casual: float = 0.45
    providers: int = 3

    @classmethod
    def from_params(cls, d: dict) -> "PickNoise":
        base = cls()
        return cls(**{k: type(getattr(base, k))(d[k]) for k in ("optimizer_share", "sigma_provider", "sigma_personal", "sigma_casual", "providers")
                      if d.get(k) is not None})

    def provider_draw(self, P: int, rng: np.random.Generator) -> np.ndarray:
        """[providers, P]: each provider's lean on each player. Drawn once for a slate (the field and every rollout read the same)."""
        return (self.sigma_provider * rng.standard_normal((max(1, int(self.providers)), int(P)))).astype(np.float32)

    def views(self, public: np.ndarray, prov: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """[n, P] float32: n drafters' views of the public number."""
        P = len(public)
        e = rng.standard_normal((n, P), dtype=np.float32)
        follows = rng.random(n) < self.optimizer_share
        k = rng.integers(0, prov.shape[0], size=n)
        rel = np.where(follows[:, None], prov[k] + np.float32(self.sigma_personal) * e, np.float32(self.sigma_casual) * e)
        return (np.asarray(public, dtype=np.float32)[None, :] * (1.0 + rel)).astype(np.float32)


def simulate(spec: DraftSpec, pool: Pool, picks: Sequence[int], n: int, rng: np.random.Generator, *, noise: Optional[PickNoise] = None,
             prov: Optional[np.ndarray] = None, my_seat: Optional[int] = None, forced: Optional[np.ndarray] = None,
             forced_at: Optional[int] = None, until: Optional[int] = None, repeat: int = 1, skip: Optional[int] = None):
    """
    The draft from `picks` (player index per pick made so far, -1 = a player outside the pool) rolled forward in n lobbies.
    Every seat is a drafter with one view of the public number (PickNoise.views, drawn once per lobby and seat) who takes the
    best available player by it that his roster can still seat; `my_seat` takes the best by our mean instead. A seat's view
    is drawn fresh here: the picks it has already made in the real draft do not inform it. forced [n] at pick forced_at: that
    lobby's pick there is that player (he is held back from the seats before it). `repeat`: the views are drawn for
    n / repeat lobbies and repeated, so lobby i and i + n/repeat... share them (the same draft around every candidate). Stops
    before pick `until`; pick `skip` is not made (a hole). Returns (rosters [n, seats, rounds] with -1 for a hole, taken [n, P]: the pick each player went at,
    n_picks when he did not).
    """
    noise = noise or PickNoise()
    hall = _Hall(spec, counted_only=False)
    avail, cnt, rosters = _start(spec, pool, picks, n, hall)
    P = len(pool)
    taken = np.full((n, P), spec.n_picks, dtype=np.int64)
    rows = np.arange(n)
    repeat = max(1, int(repeat))
    base = n // repeat
    if forced is not None:
        forced = np.asarray(forced, dtype=np.int64)
        avail[rows, forced] = False                                   # nobody else takes him before the pick he is forced at
    if prov is None:
        prov = noise.provider_draw(P, rng)
    end = spec.n_picks if until is None else min(spec.n_picks, int(until))
    L = spec.lobby_size
    view = noise.views(pool.public, prov, base * L, rng).reshape(base, L, P) if end > len(picks) else None
    ours = np.asarray(pool.ours, dtype=np.float32)
    for k in range(len(picks), end):
        seat = spec.seat_of_pick(k)
        if k == skip:
            continue
        if forced is not None and k == forced_at:
            choice = forced.copy()
            ok = np.ones(n, dtype=bool)
        else:
            allowed = avail & hall.can_add(cnt[:, seat])[:, pool.mask]
            if seat == my_seat:
                u = np.broadcast_to(ours, (n, P))
            else:
                u = view[:, seat]
                if repeat > 1:
                    u = np.tile(u, (repeat, 1))
            u = np.where(allowed, u, NEG)
            choice = u.argmax(1)
            ok = allowed[rows, choice]
        r = rows[ok]; c = choice[ok]
        avail[r, c] = False
        cnt[r, seat, pool.mask[c]] += 1
        rosters[r, seat, k // spec.lobby_size] = c
        taken[r, c] = k
    return rosters, taken


# ----------------------------------------------------------------------------- scoring
def team_scores(spec: DraftSpec, pool: Pool, rosters: np.ndarray, chunk: int = 512) -> np.ndarray:
    """rosters [T, rounds] (player index, -1 = hole) -> [W, T] float32: per world the best total of a set that fits the counted
    seats (the players left out are the bench that world)."""
    rosters = np.asarray(rosters, dtype=np.int64)
    T, R = rosters.shape
    W, P = pool.S.shape
    hall = _Hall(spec, counted_only=True)
    drop = max(0, R - spec.n_counted)
    sets = [tuple(c) for c in combinations(range(R), drop)]
    S = np.concatenate([pool.S, np.zeros((W, 1), dtype=pool.S.dtype)], axis=1)      # column P: a hole scores 0
    mask = np.concatenate([np.asarray(pool.mask, dtype=np.int64), [0]])
    out = np.empty((W, T), dtype=np.float32)
    for a in range(0, T, chunk):
        ro = rosters[a:a + chunk]
        idx = np.where(ro >= 0, ro, P)
        X = S[:, idx]                                                 # [W, t, R]
        total = X.sum(-1)
        onehot = ((mask[idx][..., None] == np.arange(hall.n)) & (ro >= 0)[..., None]).astype(np.int64)     # [t, R, masks]
        cnt_all = onehot.sum(1)
        best = np.full(total.shape, -np.inf, dtype=np.float32)
        for d in sets:
            cnt = cnt_all - (onehot[:, list(d)].sum(1) if d else 0)
            fits = hall.fits(cnt)                                     # [t]
            sc = total - (X[:, :, list(d)].sum(-1) if d else 0.0)
            best = np.maximum(best, np.where(fits[None, :], sc, -np.inf))
        out[:, a:a + chunk] = np.where(np.isfinite(best), best, 0.0)
    return out


@dataclass
class Field:
    """The tournament as a lookup: thr [W, K] the score tier k needs in world w, step [K] what reaching it adds."""
    contest: Contest
    thr: np.ndarray
    step: np.ndarray
    cash: np.ndarray                 # [W] the score that cashes
    top: np.ndarray                  # [W] the score of the top 1%
    first: np.ndarray                # [W] the simulated field's best score
    p_first: float                   # the chance a team that beats the simulated field is first of the real one
    adp: np.ndarray                  # [P] mean pick in the simulated lobbies (n_picks when undrafted)
    drafted: np.ndarray              # [P] share of lobbies he was drafted in
    n_teams: int = 0
    noise: Optional[PickNoise] = None        # the drafters the field was drawn with, and their providers' leans: the rollouts
    prov: Optional[np.ndarray] = None        # of rank_candidates read the same

    def payout(self, scores: np.ndarray) -> np.ndarray:
        """scores [W, T] -> [W, T] float32: what each team is paid in each world."""
        pay = np.zeros(scores.shape, dtype=np.float32)
        for k, s in enumerate(self.step):                              # tier by tier: worlds x teams at a time, never x tiers
            if s:
                pay += np.float32(s) * (scores >= self.thr[:, k:k + 1])
        return pay

    def value(self, scores: np.ndarray) -> dict:
        """scores [W, T] -> per team: ev (dollars paid), cash, top (1%), first (chance of winning the contest), mean (points)."""
        return dict(ev=self.payout(scores).mean(0, dtype=np.float64), cash=(scores >= self.cash[:, None]).mean(0), top=(scores >= self.top[:, None]).mean(0),
                    first=(scores > self.first[:, None]).mean(0) * self.p_first, mean=scores.mean(0))


def build_field(spec: DraftSpec, pool: Pool, contest: Contest, rng: np.random.Generator, *, n_lobbies: int = 2000,
                noise: Optional[PickNoise] = None) -> Field:
    """Lobbies drafted by the pick model, every team scored in every world, read at the contest's size: a team with g simulated
    teams above it has about g x entries / teams above it in the contest. A tier finer than the simulated field (rank under
    entries / teams) is credited in proportion to a team that beats every simulated one."""
    noise = noise or PickNoise()
    prov = noise.provider_draw(len(pool), rng)
    rosters, taken = simulate(spec, pool, [], int(n_lobbies), rng, noise=noise, prov=prov)
    teams = rosters.reshape(-1, spec.rounds)
    F = teams.shape[0]
    desc = -np.sort(-team_scores(spec, pool, teams), axis=1)          # [W, F] best first
    N = max(1, int(contest.entries))

    def at(rank: float) -> Tuple[np.ndarray, float]:
        p = float(rank) * F / N                                       # the simulated teams that may be above
        j = int(np.clip(np.ceil(p) - 1, 0, F - 1))
        return desc[:, j], min(1.0, p)

    tiers = sorted(contest.tiers, key=lambda t: t[0])
    thr, step = [], []
    for i, (_lo, hi, prize) in enumerate(tiers):
        nxt = tiers[i + 1][2] if i + 1 < len(tiers) else 0.0
        col, w = at(hi)
        thr.append(col); step.append((float(prize) - float(nxt)) * w)
    if not thr:
        thr, step = [desc[:, 0]], [0.0]
    undrafted = taken >= spec.n_picks
    return Field(contest=contest, thr=np.stack(thr, axis=1).astype(np.float32), step=np.asarray(step, dtype=np.float64),
                 cash=at(max(1, contest.paid))[0], top=at(max(1.0, N / 100.0))[0], first=desc[:, 0], p_first=min(1.0, F / N),
                 adp=np.where(undrafted, spec.n_picks, taken).mean(0) + 1.0, drafted=1.0 - undrafted.mean(0), n_teams=F, noise=noise, prov=prov)


# ----------------------------------------------------------------------------- the board's order
def legal(spec: DraftSpec, pool: Pool, picks: Sequence[int], seat: int) -> np.ndarray:
    """[P] bool: available and the seat's roster can take him."""
    hall = _Hall(spec, counted_only=False)
    avail, cnt, _ = _start(spec, pool, picks, 1, hall)
    return avail[0] & hall.can_add(cnt[0, seat])[pool.mask]


def next_pick_of(spec: DraftSpec, seat: int, k: int) -> Optional[int]:
    """The seat's first pick at or after pick k; None when it has none left."""
    return next((j for j in spec.picks_of(seat) if j >= k), None)


def rank_candidates(spec: DraftSpec, pool: Pool, picks: Sequence[int], my_seat: int, fld: Field, rng: np.random.Generator, *,
                    n_cand: int = 24, rollouts: int = 48, gone_lobbies: int = 256) -> dict:
    """
    Each candidate taken at my next pick (now, when I am on the clock), the rest of the draft rolled forward `rollouts` times with
    the same noise for every candidate, my finished team valued against the field. Returns
        at          the pick I am valuing (None: my roster is full)
        cand        [C] player indices, best first
        ev, cash, top, first, mean   [C] the finished team's value (Field.value), averaged over the rollouts
        gap, gap_se [C] ev minus the best candidate's, and its standard error over the worlds (paired world by world; the
                    payouts are top-heavy, so a few worlds carry most of an ev: a gap within two standard errors is
                    not a difference these draws can tell)
        gone_next   [P] the chance each player is taken before that pick (0 when I am on the clock)
        gone_after  [P] the chance he is taken before my pick after it, when I do not take him
    """
    k0 = len(picks)
    at = next_pick_of(spec, my_seat, k0)
    P = len(pool)
    out = dict(at=at, cand=np.zeros(0, dtype=np.int64), gone_next=np.zeros(P), gone_after=np.zeros(P))
    if at is None:
        return out
    ok = legal(spec, pool, picks, my_seat)
    if not ok.any():
        return out
    by_ours = np.argsort(-np.where(ok, pool.ours, NEG))[:n_cand]
    by_pub = np.argsort(-np.where(ok, pool.public, NEG))[:max(4, n_cand // 4)]
    cand = np.array([i for i in dict.fromkeys(list(by_ours) + list(by_pub)) if ok[i]], dtype=np.int64)
    C, R = len(cand), int(rollouts)
    rosters, _ = simulate(spec, pool, picks, C * R, rng, noise=fld.noise, prov=fld.prov, my_seat=my_seat, forced=np.repeat(cand, R), forced_at=at, repeat=C)
    scores = team_scores(spec, pool, rosters[:, my_seat])
    v = fld.value(scores)
    res = {key: np.asarray(val).reshape(C, R).mean(1) for key, val in v.items()}
    W = scores.shape[0]
    pw = fld.payout(scores).reshape(W, C, R).mean(2)                  # [W, C]: each candidate's pay per world, over the shared rollouts
    d = pw - pw[:, [int(res["ev"].argmax())]]                         # paired with the best candidate world by world
    res["gap"] = d.mean(0, dtype=np.float64)
    res["gap_se"] = d.std(0, ddof=1) / np.sqrt(W) if W > 1 else np.zeros(C)
    order = np.argsort(-res["ev"])
    out.update(cand=cand[order], **{key: val[order] for key, val in res.items()})
    # who is gone by my picks: the draft with my pick at `at` left unmade, so every player has an honest chance of coming back
    after = next_pick_of(spec, my_seat, at + 1)
    _, taken = simulate(spec, pool, picks, int(gone_lobbies), rng, noise=fld.noise, prov=fld.prov, my_seat=my_seat, until=after, skip=at)
    out["gone_next"] = (taken < at).mean(0)
    out["gone_after"] = (taken < (after if after is not None else spec.n_picks)).mean(0)
    return out


def seating(spec: DraftSpec, masks: Sequence[int]) -> Tuple[List[Optional[str]], bool]:
    """A team's players (seat masks, in pick order) put into seats for display: (seat name per player, whether all were
    seated). Earlier picks take the narrower seats first; a player no free seat takes gets None (the config's seats and
    DraftKings disagree about him)."""
    free = [s.count for s in spec.seats]
    out: List[Optional[str]] = [None] * len(masks)

    def place(order: List[int], j: int) -> bool:
        if j == len(order):
            return True
        i = order[j]
        for s in range(len(spec.seats)):                              # the config lists the seats narrow to wide (G, F/C, UTIL, BENCH)
            if (int(masks[i]) >> s) & 1 and free[s] > 0:
                free[s] -= 1; out[i] = spec.seats[s].name
                if place(order, j + 1):
                    return True
                free[s] += 1; out[i] = None
        return False

    order = list(range(len(masks)))
    if place(order, 0):
        return out, True
    for i in order:                                                   # no full seating: seat whom we can, in pick order
        for s in range(len(spec.seats)):
            if (int(masks[i]) >> s) & 1 and free[s] > 0:
                free[s] -= 1; out[i] = spec.seats[s].name
                break
    return out, False


def roster_value(spec: DraftSpec, pool: Pool, roster: Sequence[int], fld: Field) -> dict:
    """One finished (or partial) team against the field: Field.value's numbers as floats."""
    r = np.full((1, spec.rounds), -1, dtype=np.int64)
    r[0, :len(roster)] = [i if i is not None else -1 for i in roster][:spec.rounds]
    return {k: float(v[0]) for k, v in fld.value(team_scores(spec, pool, r)).items()}
