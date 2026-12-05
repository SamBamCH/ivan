# src/ivan/core/draft.py
"""
Snake drafts into a large tournament (DraftKings Battle Royale): the numerics, no I/O and no sport.

A lobby of `lobby_size` drafts in snake order, each team filling the spec's seats (2 G, 2 F/C, 2 UTIL, 1 BENCH for NBA);
no salary. Every lobby's teams enter one tournament, so the same player is on many teams and a team is paid by its rank
among all of them. A team scores its best legal set of counted seats in each world (best 6 of 7: the bench seat is not
counted, so whoever scores least among those that can be left out is the bench that night).

    DraftSpec, Seat          the format: lobby size and the seats (count, the positions each takes, counted or not)
    Pool                     the players: names, seat mask, our mean, the public's number, the draws S (worlds x players), and
                             the room's list (`pos`: the position each player has on the list the drafters see, DraftKings'
                             ADP; `pos_before`: the list the pods that drafted before some news went by)
    Contest                  the tournament a draft is in: entries, fee, the payout table by rank
    PickModel                how a drafter picks: from the room's list, P(take i) ~ position_i ^ (-1 / tau) among the players
                             his roster can still seat (tight at the top of the list, loose down it). pick_loglik fits tau
                             to recorded drafts
    simulate(...)            the draft rolled forward in many lobbies at once: every other seat by the pick model, one seat
                             (mine) the best by our mean
    team_scores(...)         rosters -> points per world (best legal counted set)
    build_field(...)         pods drafted by the pick model (a share of them on the earlier list), scored in every world: the
                             contest's other teams as a sample. A team with a share p of that sample above it has
                             Binomial(entries - 1, p) teams above it in the contest; its pay is the prize table averaged
                             over that rank (Field.payout), a tie sharing the places it covers
    rank_candidates(...)     each candidate taken at my next pick, the rest of the draft rolled forward (the same noise for
                             every candidate), my finished team's expected payout: the board's order
    book_value(...)          the same teams as one book with the teams I already hold: what a team adds in certain dollars
    new_dollars(...)         what a team is paid above what the best of my teams is already paid in the same world
    big_nights(...)          per player, how my teams do in the worlds of his big nights against all worlds
                             (log utility on a bankroll), so a team that wins in the worlds my others win in is worth less

The ranking has no backtest: it is the contest sim's logic (payout by rank against a simulated field, over the same worlds
the lineups are simulated on) applied to a draft. The pick model's one number is fitted to the drafts on file.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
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

    def room_mask(self, position: str) -> int:
        """The seats a player can sit in by the draft room's own position for him (one a player: an NBA room's "G" or
        "F/C", an NFL room's "WR"): the seat of that name, and every seat that takes it read as slate positions (the open
        seats; a FLEX that takes WR)."""
        pos = str(position or "").strip().upper()
        m = self.mask(pos.split("/"))
        for i, s in enumerate(self.seats):
            if s.name.upper() == pos:
                m |= 1 << i
        return m

    @classmethod
    def from_config(cls, d: dict) -> "DraftSpec":
        seats = tuple(Seat(name=str(s["name"]), count=int(s["count"]),
                           positions=None if not s.get("positions") else frozenset(str(p).upper() for p in s["positions"]),
                           counted=bool(s.get("counted", True))) for s in d["seats"])
        return cls(lobby_size=int(d.get("lobby_size", 6)), seats=seats)

    def sized(self, lobby: Optional[int]) -> "DraftSpec":
        """The same seats in a lobby of `lobby` teams (None or 0: this one)."""
        return self if not lobby or int(lobby) == self.lobby_size else replace(self, lobby_size=int(lobby))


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
    adp: Optional[np.ndarray] = None                     # [P] the room's own list as read (DraftKings' ADP), nan = not on it
    pos: Optional[np.ndarray] = None                     # [P] his position on the list drafters see now (inf: cannot be drafted
                                                         # now); None: list_positions(public, adp)
    pos_before: Optional[np.ndarray] = None              # [P] the list the pods that drafted before the news went by; None: pos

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
    lobby: int = 0                                   # the teams in each of its drafts (0: the format's own lobby_size)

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


def list_positions(public: np.ndarray, adp: Optional[np.ndarray] = None) -> np.ndarray:
    """[P] the room's list as positions (1 = first): the ADP where a player has one; the players without one follow the last
    of those, in the public number's order. No ADP at all: the public number's order."""
    public = np.asarray(public, dtype=float)
    P = len(public)
    adp = np.full(P, np.nan) if adp is None else np.asarray(adp, dtype=float)
    has = np.isfinite(adp) & (adp > 0)
    pos = np.empty(P, dtype=float)
    pos[has] = adp[has]
    rest = np.where(~has)[0]
    order = rest[np.argsort(-public[rest], kind="stable")]
    pos[order] = (float(adp[has].max()) if has.any() else 0.0) + 1.0 + np.arange(len(order))
    return pos


def pool_pos(pool: "Pool", before: bool = False) -> np.ndarray:
    """The list a drafter sees: now, or (before) as the pods that drafted before the news saw it."""
    if before and pool.pos_before is not None:
        return np.asarray(pool.pos_before, dtype=float)
    return np.asarray(pool.pos, dtype=float) if pool.pos is not None else list_positions(pool.public, pool.adp)


@dataclass(frozen=True)
class PickModel:
    """
    How a drafter picks. The room shows one list (DraftKings sorts it by ADP) and a drafter takes from near its top: among
    the players his roster can still seat, P(take i) ~ position_i ^ (-1 / tau). Drawn fresh at every pick (a Gumbel on
    -log(position) / tau). The noise is in the log of the position, so the first picks are nearly fixed (the second on the
    list ahead of the first: odds 2 ^ (-1 / tau), 1 time in 11 at tau 0.3) and the last rounds are loose (the 40th ahead
    of the 36th: 2 times in 5). tau 0: the list exactly.
    """
    tau: float = 0.3

    def utility(self, pos: np.ndarray) -> np.ndarray:
        pos = np.asarray(pos, dtype=float)
        u = -np.log(np.maximum(np.where(np.isfinite(pos), pos, 1.0), 0.5)) / max(float(self.tau), 1e-6)
        return np.where(np.isfinite(pos), u, NEG).astype(np.float64)


def simulate(spec: DraftSpec, pool: Pool, picks: Sequence[int], n: int, rng: np.random.Generator, *, model: Optional[PickModel] = None,
             pos: Optional[np.ndarray] = None, my_seat: Optional[int] = None, forced: Optional[np.ndarray] = None,
             forced_at: Optional[int] = None, until: Optional[int] = None, repeat: int = 1, skip: Optional[int] = None,
             mine: Optional[np.ndarray] = None):
    """
    The draft from `picks` (player index per pick made so far, -1 = a player outside the pool) rolled forward in n lobbies.
    Every seat picks by the pick model off the list `pos` (default: the pool's list now) among the players his roster can
    still seat. `my_seat` does not: it takes the highest of `mine` [P] (default: our mean) among the players that still fit
    a starting seat of his roster, and the bench only once nothing does (my_order: the board's own order). forced [n] at
    pick forced_at: that lobby's pick there is that player (he is held back from the seats before it). `repeat`: the noise
    is drawn for n / repeat lobbies and repeated, so lobby i and i + n/repeat... share it (the same draft around every
    candidate). Stops before pick `until`; pick `skip` is not made (a hole). Returns (rosters [n, seats, rounds] with -1 for
    a hole, taken [n, P]: the pick each player went at, n_picks when he did not).
    """
    model = model or PickModel()
    hall = _Hall(spec, counted_only=False)
    starts = _Hall(spec, counted_only=True)
    avail, cnt, rosters = _start(spec, pool, picks, n, hall)
    P = len(pool)
    taken = np.full((n, P), spec.n_picks, dtype=np.int64)
    rows = np.arange(n)
    repeat = max(1, int(repeat))
    base = n // repeat
    pos = pool_pos(pool) if pos is None else np.asarray(pos, dtype=float)
    on = np.isfinite(pos)                                             # who can be drafted at all on this list
    util = model.utility(pos).astype(np.float32)
    if forced is not None:
        forced = np.asarray(forced, dtype=np.int64)
        avail[rows, forced] = False                                   # nobody else takes him before the pick he is forced at
    end = spec.n_picks if until is None else min(spec.n_picks, int(until))
    ours = np.asarray(pool.ours if mine is None else mine, dtype=np.float32)
    exact = float(model.tau) <= 0.0
    for k in range(len(picks), end):
        seat = spec.seat_of_pick(k)
        if k == skip:
            continue
        if forced is not None and k == forced_at:
            choice = forced.copy()
            ok = np.ones(n, dtype=bool)
        else:
            allowed = avail & on[None, :] & hall.can_add(cnt[:, seat])[:, pool.mask]
            if seat == my_seat:
                start = allowed & starts.can_add(cnt[:, seat])[:, pool.mask]      # a starting seat while one is open for somebody left
                allowed = np.where(start.any(1, keepdims=True), start, allowed)
                u = np.broadcast_to(ours, (n, P))
            elif exact:
                u = np.broadcast_to(-pos.astype(np.float32), (n, P))
            else:
                g = rng.gumbel(size=(base, P)).astype(np.float32)
                u = util[None, :] + (np.tile(g, (repeat, 1)) if repeat > 1 else g)
            u = np.where(allowed, u, NEG)
            choice = u.argmax(1)
            ok = allowed[rows, choice]
        r = rows[ok]; c = choice[ok]
        avail[r, c] = False
        cnt[r, seat, pool.mask[c]] += 1
        rosters[r, seat, k // spec.lobby_size] = c
        taken[r, c] = k
    return rosters, taken


def pick_one(spec: DraftSpec, pool: Pool, picks: Sequence[int], seat: int, model: PickModel, rng: np.random.Generator) -> int:
    """One pick of the pick model for the seat on the clock (a mock draft's other seats). -1: nobody it can take."""
    pos = pool_pos(pool)
    ok = legal(spec, pool, picks, seat)
    if not ok.any():
        return -1
    u = model.utility(pos) + (rng.gumbel(size=len(pool)) if model.tau > 0 else -1e-9 * pos)
    return int(np.where(ok, u, NEG).argmax())


def pick_loglik(spec: DraftSpec, pool: Pool, picks: Sequence[int], taus: Sequence[float], skip_seat: Optional[int] = None,
                pos: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """The recorded picks of one draft under the pick model, for each tau: (sum of log P(the pick made | the players that seat
    could take) [len(taus)], the picks counted). `skip_seat`: a seat left out (mine: I do not draft off the list). A pick
    outside the pool (-1) is not counted."""
    pos = pool_pos(pool) if pos is None else np.asarray(pos, dtype=float)
    base = -np.log(np.maximum(np.where(np.isfinite(pos), pos, 1.0), 0.5))
    taus = np.asarray(list(taus), dtype=float)
    ll = np.zeros(len(taus)); n = 0
    for k, i in enumerate(picks):
        seat = spec.seat_of_pick(k)
        if i is None or i < 0 or seat == skip_seat or not np.isfinite(pos[i]):
            continue
        ok = legal(spec, pool, picks[:k], seat)
        if not ok[i]:
            continue
        u = base[None, ok] / taus[:, None]
        m = u.max(1, keepdims=True)
        ll += base[i] / taus - (m[:, 0] + np.log(np.exp(u - m).sum(1)))
        n += 1
    return ll, n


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
    """
    The contest's other teams as a sample: asc [W, F] the simulated teams' scores in each world, lowest first. A team with g
    of the F above it has rank 1 + Binomial(entries - 1, (g + 0.5) / (F + 1)) in the contest; the tables below are that
    rank's expected prize and chances, by g. A team level with t simulated teams shares the places g .. g + t (the table
    averaged over them: DraftKings splits tied places).
    """
    contest: Contest
    asc: np.ndarray                  # [W, F] float32, each world sorted, to 0.01
    pay: np.ndarray                  # [F + 1] expected prize with g simulated teams above
    even: np.ndarray                 # [F + 1] the same off the even table (even_tiers: the top places share their prizes)
    p_cash: np.ndarray               # [F + 1] chance of a paid place
    p_top: np.ndarray                # [F + 1] chance of the top 1%
    p_win: np.ndarray                # [F + 1] chance of the top 0.1%: the places that hold most of the money
    p_first: np.ndarray              # [F + 1] chance of first
    cash: np.ndarray                 # [W] about the score that cashes
    first: np.ndarray                # [W] about the score that wins
    adp: np.ndarray                  # [P] mean pick in the simulated pods (n_picks + 1 when undrafted)
    drafted: np.ndarray              # [P] share of pods he was drafted in
    own: np.ndarray                  # [P] share of the contest's teams that hold him (drafted / lobby size)
    n_teams: int = 0
    distinct: int = 0                # different teams among them
    before: float = 0.0              # the share of the pods drafted on the earlier list
    model: Optional[PickModel] = None

    def above(self, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """scores [W, T] -> (hi, lo) [W, T]: the simulated teams strictly above, and above or level."""
        sc = np.round(np.asarray(scores, dtype=np.float32), 2)
        F = self.asc.shape[1]
        hi = np.empty(sc.shape, dtype=np.int64); lo = np.empty(sc.shape, dtype=np.int64)
        for w in range(sc.shape[0]):
            hi[w] = F - np.searchsorted(self.asc[w], sc[w], side="right")
            lo[w] = F - np.searchsorted(self.asc[w], sc[w], side="left")
        return hi, lo

    @staticmethod
    def _read(table: np.ndarray, hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
        cum = np.concatenate([[0.0], np.cumsum(table, dtype=np.float64)])
        return (cum[lo + 1] - cum[hi]) / (lo - hi + 1)

    def payout(self, scores: np.ndarray, even: bool = False) -> np.ndarray:
        """scores [W, T] -> [W, T] float32: what each team is paid in each world (expected over its rank in the contest), off
        the contest's prize table or (even) the even one."""
        return self._read(self.even if even else self.pay, *self.above(scores)).astype(np.float32)

    def value(self, scores: np.ndarray) -> dict:
        """scores [W, T] -> per team: ev (dollars paid), even (dollars off the even table), cash, top (1%), first (chance of
        winning the contest), mean (points)."""
        hi, lo = self.above(scores)
        return dict(ev=self._read(self.pay, hi, lo).mean(0), even=self._read(self.even, hi, lo).mean(0), cash=self._read(self.p_cash, hi, lo).mean(0),
                    top=self._read(self.p_top, hi, lo).mean(0), win=self._read(self.p_win, hi, lo).mean(0), first=self._read(self.p_first, hi, lo).mean(0), mean=np.asarray(scores).mean(0))


TOP_SHARE = 0.01                     # the top of a contest: the "top 1%" chance
WIN_SHARE = 0.001                    # the places that hold most of the money: the "win" chance (top 0.1%)
EVEN_BANDS = (TOP_SHARE,)            # the even table's bands: the places of each share their prizes (even_tiers)


def _bands(shares) -> Tuple[float, ...]:
    return tuple(sorted(float(x) for x in (shares if isinstance(shares, (tuple, list)) else (shares,))))


def even_tiers(contest: Contest, shares=EVEN_BANDS) -> Tuple[Tuple[int, int, float], ...]:
    """The contest's prize table with its top places paid alike in bands: `shares` are shares of the entries, lowest first
    ((0.001, 0.01): the top 0.1% of places share their prizes, the rest of the top 1% share theirs), every place under the
    last band its own prize. The same dollars are paid out, to the same bands; who within a band takes which place is
    left out. A team's expected pay off this table moves with how often it reaches each band, which the worlds can tell
    when a band is reached often enough; off the real table most of it is first place, a handful of worlds
    (rank_candidates)."""
    N = max(1, int(contest.entries))
    out, lo = [], 1
    for share in _bands(shares):
        hi = max(lo, int(round(share * N)))
        if hi < lo or lo > N:
            continue
        total = sum((min(b, hi) - max(a, lo) + 1) * float(prize) for a, b, prize in contest.tiers if a <= hi and b >= lo)
        out.append((lo, hi, total / (hi - lo + 1)))
        lo = hi + 1
    return tuple(out) + tuple((max(a, lo), b, float(prize)) for a, b, prize in contest.tiers if b >= lo)


def rank_tables(contest: Contest, F: int, shares=EVEN_BANDS) -> dict:
    """By g = 0..F simulated teams above: the expected prize (off the contest's table, and off the even one), and the chances
    of a paid place, the top 1%, the top 0.1% (win) and first, when the rank in the contest is
    1 + Binomial(entries - 1, (g + 0.5) / (F + 1))."""
    from scipy.stats import binom
    N = max(1, int(contest.entries))
    K = 6                                                              # the share above is somewhere in its cell: averaged over it, so a
    p = ((np.arange(F + 1)[:, None] + (np.arange(K) + 0.5) / K) / (F + 1.0))       # table coarser than the contest still pays out the prizes
    seen: dict = {}

    def within(rank: float) -> np.ndarray:                              # P(rank in the contest <= rank)
        r = int(np.floor(rank))
        if r not in seen:
            seen[r] = binom.cdf(r - 1, N - 1, p).mean(1) if r >= 1 else np.zeros(F + 1)
        return seen[r]

    def table(tiers) -> np.ndarray:
        pay = np.zeros(F + 1)
        for lo, hi, prize in tiers:
            pay += float(prize) * (within(min(hi, N)) - within(lo - 1))
        return pay

    return dict(pay=table(contest.tiers), even=table(even_tiers(contest, shares)), p_cash=within(min(max(1, contest.paid), N)),
                p_top=within(max(1.0, round(N * TOP_SHARE))), p_win=within(max(1.0, round(N * WIN_SHARE))), p_first=within(1))


def build_field(spec: DraftSpec, pool: Pool, contest: Contest, rng: np.random.Generator, *, n_lobbies: int = 2000,
                model: Optional[PickModel] = None, before: float = 0.0, shares=EVEN_BANDS) -> Field:
    """Pods drafted by the pick model from an empty board, every team scored in every world. `before`: the share of the
    contest's pods that drafted before the news, on the pool's earlier list (pos_before: a player ruled out since can be on
    those teams and on no other; a player the news moved up is where he was)."""
    model = model or PickModel()
    n = int(n_lobbies)
    before = float(np.clip(before, 0.0, 1.0)) if pool.pos_before is not None else 0.0
    n_before = int(round(n * before))
    parts = []
    if n_before:
        parts.append(simulate(spec, pool, [], n_before, rng, model=model, pos=pool_pos(pool, before=True)))
    if n - n_before:
        parts.append(simulate(spec, pool, [], n - n_before, rng, model=model))
    rosters = np.concatenate([r for r, _ in parts]); taken = np.concatenate([t for _, t in parts])
    teams = rosters.reshape(-1, spec.rounds)
    F = teams.shape[0]
    asc = np.sort(np.round(team_scores(spec, pool, teams), 2), axis=1)
    N = max(1, int(contest.entries))

    def line(rank: float) -> np.ndarray:                               # about the score of that rank in the contest
        return asc[:, F - 1 - int(np.clip(np.ceil(float(rank) * F / N) - 1, 0, F - 1))]

    undrafted = taken >= spec.n_picks
    drafted = 1.0 - undrafted.mean(0)
    return Field(contest=contest, asc=asc, **rank_tables(contest, F, shares), cash=line(max(1, contest.paid)), first=line(1),
                 adp=np.where(undrafted, spec.n_picks, taken).mean(0) + 1.0, drafted=drafted, own=drafted / spec.lobby_size, n_teams=F,
                 distinct=len({tuple(t) for t in np.sort(teams, axis=1).tolist()}), before=before if n_before else 0.0, model=model)


# ----------------------------------------------------------------------------- the board's order
def legal(spec: DraftSpec, pool: Pool, picks: Sequence[int], seat: int) -> np.ndarray:
    """[P] bool: available, on the list now and the seat's roster can take him."""
    hall = _Hall(spec, counted_only=False)
    avail, cnt, _ = _start(spec, pool, picks, 1, hall)
    return avail[0] & np.isfinite(pool_pos(pool)) & hall.can_add(cnt[0, seat])[pool.mask]


def next_pick_of(spec: DraftSpec, seat: int, k: int) -> Optional[int]:
    """The seat's first pick at or after pick k; None when it has none left."""
    return next((j for j in spec.picks_of(seat) if j >= k), None)


def my_order(pool: Pool, cand: Sequence[int], value: Sequence[float]) -> np.ndarray:
    """[P] what my later picks go by in a rollout: the candidates in the order of their value (highest first), then every
    other player by our mean. Higher is taken first."""
    P = len(pool)
    cand = np.asarray(cand, dtype=np.int64)
    first = cand[np.argsort(-np.asarray(value, dtype=float), kind="stable")]
    rest = np.setdiff1d(np.arange(P), first)
    rest = rest[np.argsort(-np.asarray(pool.ours, dtype=float)[rest], kind="stable")]
    out = np.empty(P, dtype=np.float32)
    out[np.concatenate([first, rest])] = -np.arange(P, dtype=np.float32)
    return out


def rank_candidates(spec: DraftSpec, pool: Pool, picks: Sequence[int], my_seat: int, fld: Field, rng: np.random.Generator, *,
                    n_cand: int = 24, rollouts: int = 48, gone_lobbies: int = 256, plan: bool = True, by: str = "even") -> dict:
    """
    Each candidate taken at my next pick (now, when I am on the clock), the rest of the draft rolled forward `rollouts` times with
    the same noise for every candidate, my finished team valued against the field. The candidates are the next `n_cand`
    players of the room's list that my roster can seat: the ones the room is about to take, at every position. (The best by
    our mean were mostly quarterbacks, and a player far down the list is still there at a later turn.)

    The candidates are ordered by `by`: "even", the team's expected pay off the even table (even_tiers), unless asked for
    "ev" (the real table), "top", "cash" or "mean". My later picks in a rollout (`plan`) go by that order too, not by our
    mean: the candidates are valued once with my later picks by our mean, and again with my later picks taking the highest
    of that first order still there (my_order), a starting seat before the bench. So a candidate's value holds what I can
    still get after him: a player the room leaves until my next turn is on my team in the rollouts of everybody I could take
    first, and taking him now is worth more than taking another only by what would be gone otherwise. plan False: the first
    valuation alone.

    Returns
        at          the pick I am valuing (None: my roster is full)
        cand        [C] player indices, best first
        ev, even, cash, top, win, first, mean   [C] the finished team's value (Field.value), averaged over the rollouts
        gap, gap_se [C] even minus the best candidate's, and its standard error over the worlds (paired world by world: a
                    gap within two standard errors is not a difference these draws can tell)
        pay         [W, C] each candidate's pay off the even table in each world (over the rollouts): what book_value reads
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
    after = next_pick_of(spec, my_seat, at + 1)
    cand = np.argsort(np.where(ok, pool_pos(pool), np.inf), kind="stable")[:n_cand]            # the next off the room's list: who is going now
    cand = cand[ok[cand]].astype(np.int64)
    C, R = len(cand), int(rollouts)
    W = pool.S.shape[0]
    state = rng.bit_generator.state

    def value(mine=None) -> dict:
        """Each candidate's finished team over the same C x R rollouts, my later picks by `mine`."""
        rng.bit_generator.state = state                               # the same room around both valuations
        rosters, _ = simulate(spec, pool, picks, C * R, rng, model=fld.model, my_seat=my_seat, forced=np.repeat(cand, R), forced_at=at, repeat=C, mine=mine)
        scores = team_scores(spec, pool, rosters[:, my_seat])
        hi, lo = fld.above(scores)
        v = dict(ev=fld._read(fld.pay, hi, lo).mean(0), cash=fld._read(fld.p_cash, hi, lo).mean(0), top=fld._read(fld.p_top, hi, lo).mean(0),
                 win=fld._read(fld.p_win, hi, lo).mean(0), first=fld._read(fld.p_first, hi, lo).mean(0), mean=scores.mean(0))
        res = {key: np.asarray(val).reshape(C, R).mean(1) for key, val in v.items()}
        res["pay"] = fld._read(fld.even, hi, lo).reshape(W, C, R).mean(2)        # [W, C]: each candidate's pay per world, over the shared rollouts
        res["even"] = res["pay"].mean(0)
        return res

    res = value()
    if plan and after is not None:
        res = value(mine=my_order(pool, cand, res[by]))
    pw = res.pop("pay")
    order = np.argsort(-res[by], kind="stable")
    d = pw - pw[:, [int(res["even"].argmax())]]                       # paired with the best candidate world by world
    res["gap"] = d.mean(0, dtype=np.float64)
    res["gap_se"] = d.std(0, ddof=1) / np.sqrt(W) if W > 1 else np.zeros(C)
    out.update(cand=cand[order], pay=pw[:, order], **{key: val[order] for key, val in res.items()})
    # who is gone by my picks: the draft with my pick at `at` left unmade, so every player has an honest chance of coming back
    _, taken = simulate(spec, pool, picks, int(gone_lobbies), rng, model=fld.model, my_seat=my_seat, until=after, skip=at)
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


def roster_pay(spec: DraftSpec, pool: Pool, roster: Sequence[int], fld: Field, even: bool = False) -> np.ndarray:
    """[W] what one team is paid in each world (even: off the even table)."""
    r = np.full((1, spec.rounds), -1, dtype=np.int64)
    r[0, :len(roster)] = [i if i is not None else -1 for i in roster][:spec.rounds]
    return fld.payout(team_scores(spec, pool, r), even=even)[:, 0].astype(np.float64)


def book_value(pay: np.ndarray, book: Optional[np.ndarray], fees: float, fee: float, bankroll: float) -> np.ndarray:
    """
    What each candidate team is worth beside the teams I already hold, in certain dollars. pay [W, C] the candidates' pay per
    world, book [W] what my other teams are paid in each world (None: none), fees what those cost, fee this team's, bankroll
    in dollars. Utility is the mean over the worlds of log(bankroll + what the night nets); a team's value is the certain
    amount that moves it as much as holding the team does, plus its fee back, so it reads beside the expected pay: equal to
    it for a bankroll far above the prizes, below it the more of its pay comes in worlds the book already wins in.
    """
    pay = np.asarray(pay, dtype=np.float64)
    W = pay.shape[0]
    book = np.zeros(W) if book is None else np.asarray(book, dtype=np.float64)[:W]
    B = float(bankroll)
    floor = 0.01 * B                                                   # the fees are never the whole bankroll here; a guard
    u0 = np.log(np.maximum(B + book - fees, floor)).mean()
    u1 = np.log(np.maximum(B + book[:, None] + pay - fees - fee, floor)).mean(0)
    return B * (np.exp(u1 - np.log(B)) - np.exp(u0 - np.log(B))) + float(fee)


# ----------------------------------------------------------------------------- coverage: the worlds my teams already win in
def new_dollars(pay: np.ndarray, have: Optional[np.ndarray]) -> np.ndarray:
    """[C] what each candidate team is paid above what I already have in the same world, on average. pay [W, C] the
    candidates' pay per world, have [W] what the best of the teams I hold is paid in each world (None: no team, so all of a
    team's pay is new). A team that wins where a team of mine already wins as much adds nothing there."""
    pay = np.asarray(pay, dtype=np.float64)
    if have is None:
        return pay.mean(0)
    return np.maximum(pay - np.asarray(have, dtype=np.float64)[:pay.shape[0], None], 0.0).mean(0)


def big_nights(S: np.ndarray, have: np.ndarray, top: float = 0.1) -> np.ndarray:
    """[P] per player, what `have` [W] averages over his big nights (the `top` share of the worlds he scores most in),
    divided by what it averages over all worlds: 1 = my teams do as well on his big night as on any other, above 1 = his big
    night is one my teams win in (they hold him, a teammate or his game), under 1 = my teams lose when he goes off. All ones
    when `have` pays nothing anywhere."""
    S = np.asarray(S); have = np.asarray(have, dtype=np.float64)[:S.shape[0]]
    W, P = S.shape
    base = float(have.mean())
    if base <= 0 or P == 0:
        return np.ones(P)
    k = max(1, int(round(float(top) * W)))
    best = np.argpartition(-S, k - 1, axis=0)[:k]                      # [k, P] each player's k best worlds
    return have[best].mean(0) / base
