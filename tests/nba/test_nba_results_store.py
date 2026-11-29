"""Every candidate's sim results as arrays beside the run (ivan.sports.nba.contest.results), and the chooser reading them."""
from datetime import datetime

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ivan.sports.nba.contest import choose as CH
from ivan.sports.nba.contest import results as RS
from ivan.sports.nba.models import ContestSimReport, HistoricalContest, Lineup, LineupSimulationResult, NBABase, NBAPlayer

COMBOS = [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 10], [9, 2, 3, 4, 5, 6, 7, 8], [1, 2, 10, 4, 5, 6, 7, 8], [9, 2, 3, 4, 8, 6, 7, 10], [1, 2, 3, 4, 5, 9, 7, 8]]


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 't.sqlite'}", future=True)
    NBABase.metadata.create_all(engine)
    s = sessionmaker(bind=engine)()
    gt = datetime(2026, 11, 28, 19, 0)
    for pid in range(1, 11):
        s.add(NBAPlayer(id=pid, name=f"player {pid}", team="BOS" if pid % 2 else "NYK", opponent="NYK" if pid % 2 else "BOS", position="PG",
                        roster_slot_id=1, gametime=gt, salary=5000, fpts_mean=25.0, fpts_std=8.0, minutes_proj=30.0))
    s.add(HistoricalContest(contest_id=100, draft_group_id=1, name="Double Up", date=gt, entry_fee=10.0, contest_type="Classic", total_entries=1000, multi_entry=20))
    for i, combo in enumerate(COMBOS):
        s.add(Lineup(id=10 + i, player_ids_list=combo))
    s.commit()
    return s


def run(session, run_dir, worlds=40, seed=0, fee=10.0):
    rng = np.random.default_rng(seed)
    ids = [10 + i for i in range(len(COMBOS))]
    fpts = rng.normal(250, 20, size=(len(ids), worlds)).astype(np.float32)
    pay = np.where(fpts > 255, 2 * fee, 0.0).astype(np.float32)
    RS.write_scores(run_dir, ids, fpts); RS.write_results(run_dir, 100, ids, pay, fee)
    row = session.get(ContestSimReport, 100)
    rep = {"seed": 7, "contest": {"id": 100, "name": "Double Up", "draw": "slate"}, "results": {"dir": str(run_dir), "run": run_dir.name, "candidates": len(ids), "worlds": worlds}}
    if row is None:
        session.add(ContestSimReport(contest_id=100, contest_name="Double Up", report=rep))
    else:
        row.report = rep
    session.commit()
    return ids, fpts, pay


def test_every_candidate_is_read_back_and_a_subset_in_the_stores_order(session, tmp_path):
    ids, fpts, pay = run(session, tmp_path / "sim" / "20261128-120000")
    res = RS.load(session, 100)
    assert res.source == "arrays" and list(res.lineup_ids) == ids and res.fee == 10.0
    assert np.array_equal(res.payout, pay) and np.array_equal(res.fpts, fpts)
    assert np.allclose(res.roi, (pay - 10.0) / 10.0)
    sub = RS.load(session, 100, [15, 11])
    assert list(sub.lineup_ids) == [11, 15] and np.array_equal(sub.fpts, fpts[[1, 5]]) and np.array_equal(sub.payout, pay[[1, 5]])
    tr = RS.traces(session, 100, [12])
    assert set(tr) == {12} and np.allclose(tr[12], (pay[2] - 10.0) / 10.0)
    assert np.array_equal(RS.traces(session, 100, [12], "fpts")[12], fpts[2])
    assert RS.load(session, 999) is None
    assert RS.count(session) == len(ids)


def test_a_new_run_drops_the_arrays_of_the_runs_before_it(session, tmp_path):
    old, new = tmp_path / "sim" / "20261128-120000", tmp_path / "sim" / "20261128-130000"
    run(session, old); (old / "draw.npz").write_bytes(b"kept")
    assert RS.clear_old(new) == 2
    assert not RS.results_path(old, 100).exists() and not (old / RS.SCORES_FILE).exists() and (old / "draw.npz").exists()
    assert RS.load(session, 100) is None                                   # the report still names the old run: nothing to read, not a wrong read
    run(session, new, seed=1)
    assert RS.load(session, 100).source == "arrays"
    assert RS.clear_old(tmp_path / "replay" / "run1") == 0                 # not a slate's sim directory: nothing beside it is touched
    assert RS.clear_old(tmp_path / "fresh" / "output" / "sim" / "run1") == 0   # a slate's first run: the sim directory is not there yet


def test_a_run_before_the_arrays_is_read_from_the_table(session):
    roi = np.array([1.0, -1.0, 1.0, -1.0])
    session.add(LineupSimulationResult(lineup_id=10, contest_id=100, contest_name="Double Up", fpts=[260.0, 240.0, 270.0, 230.0], payout=(10.0 * (1 + roi)).tolist(), roi=roi.tolist(), rank=[1, 2, 1, 2]))
    session.commit()
    res = RS.load(session, 100)
    assert res.source == "table" and list(res.lineup_ids) == [10] and res.fee == pytest.approx(10.0) and np.allclose(res.roi, roi)
    assert RS.count(session) == 1


def test_the_chooser_sees_every_candidate_and_reports_the_sims_own_roi_beside_its_estimate(session, tmp_path):
    ids, fpts, pay = run(session, tmp_path / "sim" / "20261128-120000", worlds=60)
    res, n_results, n_after, n_valid, missing = CH._candidates(session, 100, roi_filter=False)
    assert n_results == len(ids) == n_valid and list(res.lineup_ids) == ids and missing == []
    session.query(Lineup).filter(Lineup.id == 15).delete(); session.commit()          # a lineup gone from the table is no candidate
    assert list(CH._candidates(session, 100, roi_filter=False)[0].lineup_ids) == ids[:5]
    out = CH.choose_slate(session, [{"contest_id": 100, "contest_name": "Double Up", "entries": 2, "fee": 10.0}], {"bankroll_dollars": 500.0, "roi_estimate": "swing", "swing": 0.25})
    picks = out["picks"][100]; st = out["stats"][100]
    assert len(picks) == 2 and st["book"]["shrinkage"]["estimate"] == "swing"
    raw = {i: float(((p - 10.0) / 10.0).mean()) for i, p in zip(ids, pay)}
    for lid in picks:
        assert st["by_lineup"][lid]["avg_roi_raw"] == pytest.approx(raw[lid], abs=1e-6)
    assert st["chosen_roi_raw"] == pytest.approx(np.mean([raw[l] for l in picks]), abs=1e-6)
