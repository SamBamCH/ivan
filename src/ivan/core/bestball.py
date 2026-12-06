"""Best ball over rounds: a drafted team scored round by round on its best legal starters, and a tournament where a team
must win its pod each round to play the next (DraftKings' Playoff Best Ball). Sport-agnostic numerics beside core.draft:
that module drafts the teams (simulate) and holds the seats (DraftSpec); this one scores them over several rounds and
values a team in the tournament.

The worlds here are whole runs of the schedule: S [W, G, P] is every player's points in each of the G game weeks of
world w, 0 where he does not play (his team is out, or on a bye). Who is still playing is in the worlds, not here.

    round_scores(spec, mask, S, rosters, rounds)   [W, R, T] each team's best-ball score in each round
    survive(X, pod)                                [W, R, F] the chance each field team is still in at each round
    final_table(tiers, size)                       the expected prize of the final by the share of finalists above
    value(Y, X, alive, tour, first)                a team's chance to reach each round, to win, and its expected prize

The field is a sample of the tournament's teams (pods drafted by the pick model). Round 1 is played in the pod a team
was drafted in; later rounds draw pods at random from the teams still in, so a team advances when it beats pod - 1
draws from them: with a share q of them below it, q ** (pod - 1). The final is one contest: a team with a share p of
the finalists above it places 1 + Binomial(size - 1, p), p read as (above + 0.5) / (n + 1) of the n finalists the sample
holds in that world (12,000 field teams leave about 55: the best of them is a top 1% finalist, not the winner; the sample
cannot tell places inside that). Wild cards (unfilled pods topped up by score) are left out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from . import draft as D


@dataclass(frozen=True)
class Tournament:
    pod: int                                          # teams in a pod of every round but the last; one advances
    rounds: int                                       # rounds in all, the last one contest
    final_size: int                                   # teams in the last round
    tiers: Tuple[Tuple[int, int, float], ...]         # the last round's prizes: (first place, last place, prize)
    reach: Tuple[float, ...] = ()                     # [rounds] what a team is paid for getting into each round (round 1: 0)
    fee: float = 0.0

    @property
    def entries(self) -> int:
        return int(self.final_size) * int(self.pod) ** (int(self.rounds) - 1)


def _nested(spec: D.DraftSpec) -> bool:
    sets = [s.positions for s in spec.seats if s.counted]
    return all(a is None or b is None or a <= b or b <= a or not (a & b) for i, a in enumerate(sets) for b in sets[i + 1:])


def round_scores(spec: D.DraftSpec, mask: np.ndarray, S: np.ndarray, rosters: np.ndarray, rounds: Optional[Sequence[int]] = None,
                 chunk: int = 256) -> np.ndarray:
    """rosters [T, picks] (player index, -1 = hole), S [W, G, P], mask [P] (the seats a player can sit in: DraftSpec.mask)
    -> [W, R, T] float32. Each game week the team starts its highest scorers that fit the counted seats (the narrowest
    seats filled first, which is the best lineup when the seats' positions are nested or apart: QB, RB, WR, TE and a FLEX
    of three of them); a seat nobody on the team can fill scores 0. `rounds` [G]: the round each game week belongs to
    (default: its own), a round's score the sum of its weeks."""
    if not _nested(spec):
        raise ValueError("round_scores: the counted seats' positions must be nested or apart")
    rosters = np.asarray(rosters, dtype=np.int64)
    W, G, P = S.shape
    T, K = rosters.shape
    rounds = np.arange(G) if rounds is None else np.asarray(rounds, dtype=np.int64)
    seats = sorted(((len(s.positions) if s.positions is not None else 10 ** 6, i, s.count) for i, s in enumerate(spec.seats) if s.counted))
    Sx = np.concatenate([S, np.zeros((W, G, 1), dtype=S.dtype)], axis=2)
    mx = np.concatenate([np.asarray(mask, dtype=np.int64), [0]])
    out = np.zeros((W, int(rounds.max()) + 1, T), dtype=np.float32)
    for a in range(0, T, chunk):
        idx = np.where(rosters[a:a + chunk] >= 0, rosters[a:a + chunk], P)          # [t, K]
        can = mx[idx]                                                              # [t, K] seat bits
        for g in range(G):
            X = Sx[:, g][:, idx].astype(np.float32)                                # [W, t, K]
            free = np.ones(X.shape, dtype=bool)
            tot = np.zeros(X.shape[:2], dtype=np.float32)
            for _, i, count in seats:
                ok = (can >> i & 1).astype(bool)[None]
                for _ in range(count):
                    v = np.where(free & ok, X, -np.inf)
                    j = v.argmax(-1)
                    best = np.take_along_axis(v, j[..., None], -1)[..., 0]
                    has = np.isfinite(best)
                    tot += np.where(has, best, 0.0)
                    np.put_along_axis(free, j[..., None], ~has[..., None] & np.take_along_axis(free, j[..., None], -1), -1)
            out[:, rounds[g], a:a + chunk] += tot
    return out


def _below(x: np.ndarray, wgt: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The weighted share of x [F] (weights wgt) under each of y [...]; ties count half."""
    o = np.argsort(x, kind="stable")
    xs, cw = x[o], np.concatenate([[0.0], np.cumsum(wgt[o], dtype=np.float64)])
    tot = cw[-1]
    if tot <= 0:
        return np.ones(np.shape(y))
    return 0.5 * (cw[np.searchsorted(xs, y, side="left")] + cw[np.searchsorted(xs, y, side="right")]) / tot


def survive(X: np.ndarray, pod: int) -> np.ndarray:
    """X [W, R, F] the field's round scores, the teams of a drafted pod side by side (F a multiple of pod) -> alive [W, R, F]:
    the chance each team is in at each round. Round 1 is won in the pod it was drafted in; each later round against pod - 1
    draws from the other teams still in."""
    W, R, F = X.shape
    alive = np.zeros((W, R, F), dtype=np.float64)
    alive[:, 0] = 1.0
    if R > 1:
        first = X[:, 0].reshape(W, F // pod, pod)
        won = np.zeros(first.shape)
        np.put_along_axis(won, first.argmax(-1)[..., None], 1.0, -1)
        alive[:, 1] = won.reshape(W, F)
    for r in range(1, R - 1):
        for w in range(W):
            a = alive[w, r]
            tot = a.sum()
            q = np.clip((_below(X[w, r], a, X[w, r]) * tot - 0.5 * a) / np.maximum(tot - a, 1e-12), 0.0, 1.0)       # among the others
            nxt = a * q ** (pod - 1)
            alive[w, r + 1] = nxt * (tot / pod / max(nxt.sum(), 1e-300))             # one of every pod goes on
    return alive


def final_table(tiers: Sequence[Tuple[int, int, float]], size: int, grid: int = 4001) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p, prize, first): on a grid of p, the share of the other finalists above a team, its expected prize and its chance
    of first when its place is 1 + Binomial(size - 1, p)."""
    from scipy.stats import binom
    p = np.linspace(0.0, 1.0, grid) ** 3                               # fine near 0, where the money is
    n = max(0, int(size) - 1)
    prize = np.zeros(grid)
    for lo, hi, amount in tiers:
        prize += float(amount) * (binom.cdf(hi - 1, n, p) - binom.cdf(lo - 2, n, p))
    return p, prize, binom.pmf(0, n, p)


def value(Y: np.ndarray, X: np.ndarray, alive: np.ndarray, tour: Tournament, first: Optional[np.ndarray] = None) -> dict:
    """Y [W, R, M] my teams' round scores; X, alive: the field's (survive); first [W, M]: the best round-1 score of the
    other teams of my own pod (the room I drafted in; None: pod - 1 draws from the field) ->
        reach [R, M] the chance to be in at each round · win [M] first in the last round
        pay   [W, M] the expected prize in each world (the last round's table and what reaching each round pays)
        ev    [M]"""
    W, R, M = Y.shape
    pod = int(tour.pod)
    into = np.ones((W, R, M))                                          # the chance to be in at round r, world by world
    if R > 1:
        if first is not None:
            into[:, 1] = (Y[:, 0] > first) + 0.5 * (Y[:, 0] == first)
        else:
            into[:, 1] = np.stack([_below(X[w, 0], alive[w, 0], Y[w, 0]) for w in range(W)]) ** (pod - 1)
    for r in range(1, R - 1):
        q = np.stack([_below(X[w, r], alive[w, r], Y[w, r]) for w in range(W)])
        into[:, r + 1] = into[:, r] * q ** (pod - 1)
    grid, prize, top = final_table(tour.tiers, tour.final_size)
    above = 1.0 - np.stack([_below(X[w, R - 1], alive[w, R - 1], Y[w, R - 1]) for w in range(W)])
    fin = alive[:, R - 1]
    n = (fin.sum(1) ** 2 / np.maximum((fin ** 2).sum(1), 1e-300))[:, None]      # the finalists the sample holds in each world
    above = (above * n + 0.5) / (n + 1.0)                              # a team over all n of them is in the top 1 / (n + 1), not first
    reach = tuple(tour.reach) + (0.0,) * (R - len(tour.reach))
    pay = into[:, R - 1] * np.interp(above, grid, prize) + sum(into[:, r] * float(reach[r]) for r in range(1, R))
    return dict(reach=into.mean(0), win=(into[:, R - 1] * np.interp(above, grid, top)).mean(0), pay=pay, ev=pay.mean(0))
