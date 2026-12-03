"""
Player fantasy-point samples for lineup generation and contest simulation.

generate_player_samples() is the one draw the field, the contest sim and the chooser read: the slate's games simulated
minute by minute by the game simulation (ivan.sports.nba.gamesim.world.World: the script's possessions, the rotation under
fouls and garbage time, the five on the floor sharing them, makes and misses, rebounds, steals and blocks on both sides),
so every player's fantasy points in world w come from the same game. Each player's samples are scaled to his level
(projection.worlds.level_ratio: a hand fpts pin as typed, else the World's mean pulled toward the public projection by config
projection.public_weight; the level read over the worlds he plays under config gamesim.level_basis = played), the numbers
the desk shows. Locked players from ProjectionSnapshot are
independent Normals (they have no game left to simulate).
"""
from __future__ import annotations

from datetime import datetime, timedelta, date
from typing import Dict, Optional

import numpy as np
from sqlalchemy.orm import Session

from ivan.sports.nba.models import ProjectionSnapshot

WORLD_CAP = 2000     # worlds drawn at most per call; a larger request resamples them (the generator asks for thousands of jittered worlds)


def generate_player_samples(
    session: Session,
    n_samples: int = 1000,
    randomness: float = 1.0,
    seed: Optional[int] = None,
    snapshot_date: Optional[date] = None,
    include_active_players: bool = True,
    name_to_id: Optional[Dict[str, int]] = None,
    **_ignored,
) -> Dict[int, np.ndarray]:
    """
    Returns player_id -> np.ndarray(n_samples,) of DK fantasy points.

    randomness scales each player's spread around his mean (0 = deterministic, 1 = the game's). Up to WORLD_CAP worlds are
    simulated; a larger n_samples reuses them (worlds are exchangeable, and the generator jitters each one anyway).
    """
    rng = np.random.default_rng(seed)
    randomness = float(np.clip(randomness, 0.0, 1.0))
    samples: Dict[int, np.ndarray] = {}

    if include_active_players:
        from ivan.sports.nba.gamesim.world import World
        n_world = int(min(n_samples, WORLD_CAP))
        world = World.draw(session, n=n_world, seed=None if seed is None else int(rng.integers(0, 2**31 - 1)))
        idx = np.arange(n_world) if n_world == n_samples else rng.integers(0, n_world, size=int(n_samples))
        # each player's level, as the projection shows it (ingest._draw_games): a hand fpts pin, else the World's mean pulled toward
        # the public projection (config projection.public_weight); his samples scale to it, the shape of his night stays
        from ivan.sports.nba.projection import worlds as WS
        pins, pubs = WS.fpts_levels(session)
        weight = WS.public_weight(); nights = WS.all_nights_pubs(session)
        name_of = dict(zip(world.pids, world.names))
        mins = (getattr(world, "stats", None) or {}).get("minutes")           # the worlds he plays are the ones with minutes; without them, the ones he scores in
        mins_of = {int(pid): mins[:, j] for j, pid in enumerate(world.pids)} if mins is not None else {}
        for pid, x in world.to_player_samples().items():
            x = x * WS.level_ratio(name_of.get(pid, ""), x, mins_of.get(int(pid)), pins, pubs, weight, all_nights=nights)
            x = x[idx]
            if randomness < 1.0:
                mu = float(x.mean())
                x = mu + randomness * (x - mu)
            samples[int(pid)] = np.clip(x, 0.0, None)

    if snapshot_date is not None:
        day_start = datetime(snapshot_date.year, snapshot_date.month, snapshot_date.day)
        snaps = (session.query(ProjectionSnapshot)
                 .filter(ProjectionSnapshot.snapshot_date >= day_start,
                         ProjectionSnapshot.snapshot_date < day_start + timedelta(days=1),
                         ProjectionSnapshot.fpts_mean.isnot(None), ProjectionSnapshot.fpts_std.isnot(None)).all())
        for snap in snaps:
            pid = getattr(snap, "id", None)
            if pid is None or int(pid) in samples:
                continue
            x = rng.normal(float(snap.fpts_mean), float(snap.fpts_std) * randomness, n_samples)
            samples[int(pid)] = np.clip(x, 0, None)
    return samples
