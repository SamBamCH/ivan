"""The NFL desk's Slate book step names the ROI estimate its keep-shape box asks for (web.nfl.pipeline)."""
from ivan.web.nfl import pipeline as P


def test_slate_book_runs_scaled_unless_the_box_is_cleared(monkeypatch):
    monkeypatch.setattr(P, "entries_summary", lambda: {"contests": []})
    on = P._build_choose_slate({"keep_shape": "on"})[0]
    off = P._build_choose_slate({})[0]
    assert on[on.index("--roi-estimate") + 1] == "scaled" and off[off.index("--roi-estimate") + 1] == "shrunk"
    assert "--bankroll-dollars" not in on
    step = P.STEP_BY_KEY["choose_slate"]
    assert [f.name for f in step.fields] == ["bankroll_dollars", "keep_shape"] and step.fields[1].default is True
    assert P.DEFAULT_WEIGHTS["roi_estimate"] == "scaled"          # the Choose button's weights file default
