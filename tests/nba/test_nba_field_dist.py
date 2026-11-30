"""The backtest's field distributions (ivan.sports.nba.backtest.field_dist): a contest's real field against the field the sim drew."""
import json

import numpy as np
import pandas as pd

from ivan.sports.nba.backtest import field_dist as FD

IDS = list(range(101, 113))                      # twelve players, eight per lineup
PLAYERS = {i: dict(name=f"P{i}", team="AAA" if k < 6 else "BBB", salary=4000 + 500 * k, proj=20.0 + 2 * k, act=10.0 + k) for k, i in enumerate(IDS)}


def _fields():
    real = dict(lineups=np.array([IDS[:8], IDS[4:12]]), copies=np.array([3, 1]), points=np.array([250.0, 300.0]))
    pred = dict(lineups=np.array([IDS[:8], IDS[2:10]]), copies=np.array([1, 1]))
    return real, pred


def test_histogram_counts_every_entry_and_keeps_the_tails_in_the_end_bins():
    a = np.array([10.0, 20.0, 1000.0]); wa = np.array([3.0, 1.0, 0.004])       # the far value is under the tail share: beyond the last bin
    b = np.array([10.0, 30.0]); wb = np.array([1.0, 1.0])
    h = FD.histogram("points", a, wa, b, wb, 10.0)
    assert [x["label"] for x in h["bins"]] == ["10", "20", "≥30"]
    assert abs(sum(x["real"] for x in h["bins"]) - 1) < 1e-9 and abs(sum(x["pred"] for x in h["bins"]) - 1) < 1e-9
    assert abs(h["bins"][0]["real"] - 3 / 4.004) < 1e-9 and h["bins"][2]["pred"] == 0.5 and h["bins"][2]["real"] > 0
    assert abs(h["gap"] - 0.5 * sum(abs(x["real"] - x["pred"]) for x in h["bins"])) < 1e-12


def test_histogram_widens_the_step_until_the_bins_fit():
    a = np.arange(0.0, 1000.0); w = np.ones(1000)
    h = FD.histogram("points", a, w, a, w, 5.0)
    assert len(h["bins"]) <= FD.MAX_BINS and h["gap"] == 0.0
    assert FD.histogram("points", a, w, a, w, 5.0, mark=500.0)["mark_at"] is not None


def test_compare_measures_both_fields_with_the_same_numbers():
    real, pred = _fields()
    out = FD.compare(real, pred, PLAYERS, cash_line=260.0)
    by = {c["key"]: c for c in out["charts"]}
    assert list(by) == ["salary", "proj", "own", "points", "copies", "team"]
    assert out["real_entries"] == 4 and out["pred_entries"] == 2 and out["real_unique"] == 2
    sal = lambda ids: sum(PLAYERS[i]["salary"] for i in ids)   # noqa: E731
    assert abs(by["salary"]["real"]["mean"] - (3 * sal(IDS[:8]) + sal(IDS[4:12])) / 4) < 1e-6          # copies weigh
    assert abs(by["salary"]["pred"]["mean"] - (sal(IDS[:8]) + sal(IDS[2:10])) / 2) < 1e-6
    # the predicted field's lineups are scored with what the players did; the real field keeps DraftKings' points
    assert abs(by["points"]["pred"]["mean"] - (sum(PLAYERS[i]["act"] for i in IDS[:8]) + sum(PLAYERS[i]["act"] for i in IDS[2:10])) / 2) < 1e-6
    assert by["points"]["real"]["mean"] == 262.5 and by["points"]["mark"] == 260.0
    # summed ownership uses the REAL field's ownership for both: 101 is in 3 of the 4 real entries
    own = {i: 100.0 * ((3 if i in IDS[:8] else 0) + (1 if i in IDS[4:12] else 0)) / 4 for i in IDS}
    assert abs(by["own"]["pred"]["mean"] - (sum(own[i] for i in IDS[:8]) + sum(own[i] for i in IDS[2:10])) / 2) < 1e-6
    # copies at one size (2 entries each): the predicted field has no duplicate
    assert by["copies"]["entries"] == 2 and by["copies"]["pred_dup"] == 0.0 and by["copies"]["pred_max"] == 1
    # most from one team: real 6 of AAA (x3) and 6 of BBB (x1); predicted 6 and 4
    assert by["team"]["bins"][-1]["real"] == 1.0 and by["team"]["bins"][-1]["pred"] == 0.5 and by["team"]["bins"][3]["pred"] == 0.5
    miss = {m["name"]: m for m in out["misses"]}
    assert miss["P111"]["real"] == 25.0 and miss["P111"]["pred"] == 0.0 and miss["P111"]["diff"] == -25.0
    assert out["unscored"] == [] and out["unprojected"] == []


def test_a_player_without_points_or_a_row_counts_zero_and_is_named():
    real, pred = _fields()
    players = {i: p for i, p in PLAYERS.items() if i != 103}
    players[104] = dict(PLAYERS[104], act=None)
    out = FD.compare(real, pred, players)
    assert out["unscored"] == ["103", "P104"] and "103" in out["unprojected"]


def test_resized_keeps_the_entry_count():
    c = FD._resized(np.array([50, 30, 20]), 40, np.random.default_rng(0))
    assert c.sum() == 40 and FD._resized(np.array([2, 1]), 9, np.random.default_rng(0)).tolist() == [2, 1]


def test_fields_are_read_from_the_derived_folder_and_the_newest_sim_run(tmp_path):
    d = tmp_path / "derived" / "9"; d.mkdir(parents=True)
    pd.DataFrame([dict(copies=3, points=250.0, best_rank=1, salary=40000, salary_left=10000, **{f"p{j + 1}": IDS[j] for j in range(8)})]).to_parquet(d / "lineups.parquet", index=False)
    (d / "players.csv").write_text("name,id,fpts\nP101,101,12.5\n")
    meta = dict(contest_id=9, name="Test", entries=3, entries_matched=3, unique=1, short_entries=0, locked_entries=0, final=True, max_copies=3, capture_id=7)
    (d / "field.json").write_text(json.dumps(meta))
    real = FD.real_field(9, tmp_path / "derived")
    assert real["lineups"].shape == (1, 8) and real["copies"].tolist() == [3] and real["meta"]["name"] == "Test"
    (d / "field.json").write_text(json.dumps(dict(meta, final=False, locked_entries=3)))
    assert FD.real_field(9, tmp_path / "derived") is None                     # a mid-slate export is not a field
    sim = tmp_path / "sim"
    for stamp, first in (("20261101-120000", 101), ("20261101-130000", 102)):
        (sim / stamp).mkdir(parents=True)
        np.savez_compressed(sim / stamp / "contest_9.npz", lineup_players=np.array([[first] + IDS[2:9]]), dupes=np.array([2], dtype=np.int32))
        (sim / stamp / "contest_9.json").write_text(json.dumps(dict(n_sims=500, sampler=dict(optimizer_share=0.45))))
    f = FD.sim_field(1, 9, sim)
    assert f["stamp"] == "20261101-130000" and f["lineups"][0, 0] == 102 and f["copies"].tolist() == [2] and f["meta"]["n_sims"] == 500
    assert FD.sim_field(1, 8, sim) is None and FD.sim_field(1, 9, tmp_path / "none") is None
    out = FD.contest_field_dist(None, 1, 9, derived_dir=tmp_path / "derived", sim_root=sim)
    assert not out["ok"] and "real field" in out["why"]


def test_format_text_prints_every_chart():
    real, pred = _fields()
    out = dict(FD.compare(real, pred, PLAYERS, cash_line=260.0), ok=True, name="Test", contest_id=9, run="20261101-130000", worlds=500, sampler={})
    txt = FD.format_text(out)
    for label in FD.LABELS.values():
        assert label in txt
    assert "the real cash line: 260" in txt and FD.format_text(dict(ok=False, why="nope")) == "nope"
