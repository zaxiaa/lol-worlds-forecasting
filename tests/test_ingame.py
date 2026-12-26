"""Leakage boundaries, serving monotonicity, and real Streamlit chart rendering."""
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lolworlds import data, ingame


@pytest.fixture
def work_dir():
    # pytest's Windows 0700 temp directories are unreadable in the managed sandbox.
    # Use normal inherited workspace ACLs and an isolated directory per test.
    base = Path(__file__).resolve().parents[1] / ".tmp-test"
    base.mkdir(exist_ok=True)
    path = base / f"ingame-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == base.resolve()
        shutil.rmtree(path)


@pytest.mark.parametrize("variant", ["pro", "both"])
def test_splits_are_game_disjoint_and_use_boundaries(variant):
    games = pd.DataFrame({
        "game_id": ["old", "may", "june", "july", "august", "worlds", "soloq:current"],
        "date": pd.to_datetime(["2024-12-01", "2026-05-31", "2026-06-01", "2026-07-31",
                                "2026-08-01", "2026-10-20", "2026-10-29"]),
        "domain_pro": [1, 1, 1, 1, 1, 1, 0],
    })
    frames = games.loc[games.index.repeat(3)].reset_index(drop=True)
    tr, va, te = ingame.split(frames, variant=variant)
    sets = [set(frames.loc[m, "game_id"]) for m in (tr, va, te)]
    assert sets[0] == {"old", "may"} | ({"soloq:current"} if variant == "both" else set())
    assert sets[1] == {"june", "july"}
    assert sets[2] == {"august", "worlds"}
    assert not (sets[0] & sets[1] or sets[1] & sets[2] or sets[0] & sets[2])
    frames.loc[len(frames)] = ["may", pd.Timestamp("2026-08-01"), 1]
    with pytest.raises(AssertionError, match="two splits"):
        ingame.split(frames, variant=variant)


def _join_inputs(work_dir):
    index = pd.DataFrame({"esports_game_id": ["123456789012345678"], "start": ["2026-05-31T23:00:00Z"],
                          "number": [2], "blue": ["Team Secret Whales"], "red": ["LOS"], "league": ["worlds"]})
    index.to_csv(work_dir / "index.csv", index=False)
    games = pd.DataFrame({"game_id": ["chain-a"], "date": pd.to_datetime(["2026-06-01"]),
                          "game_number": [2], "team_name_b": ["LÃ˜S"], "team_name_r": ["Team Secret Whales"],
                          "y": [1], "result": ["blue"], "winner": ["LÃ˜S"]})
    roles = ("top", "jungle", "mid", "bottom", "support")
    frame = {"esports_game_id": index.esports_game_id.iloc[0], "minute": 1.}
    for side in ("b", "r"):
        for i, role in enumerate(roles, start=1):
            frame[f"{side}_{role}_champ"] = f"champ-{side}-{i}"
            games[f"pick{i}_{side}"] = f"champ-{side}-{i}"
        for field in ("gold", "kills", "towers", "inhibs", "barons", "dragons", "cs", "levels"):
            frame[f"{side}_{field}"] = 0
    return index, games, pd.DataFrame([frame])


def test_outcome_join_never_matches_on_results_and_verifies_sides(work_dir):
    index, games, frames = _join_inputs(work_dir)
    expected = ingame.match_pro_index(index, games)
    # Identical metadata and arbitrary contradictory results must give identical identities.
    changed = games.assign(y=0, result="red", winner="unrelated", gold_at_end=999999)
    assert ingame.match_pro_index(index, changed) == expected
    assert ingame.match_pro_index(index, games.drop(columns=["y", "result", "winner"])) == expected
    first = ingame.pro_frame_outcomes(work_dir, root=work_dir, games=games, frame_data=frames)
    second = ingame.pro_frame_outcomes(work_dir, root=work_dir, games=changed, frame_data=frames)
    key = index.esports_game_id.iloc[0]
    a, b = first[key], second[key]
    assert a["game_id"] == b["game_id"] == "chain-a"
    assert a["blue_win"] == 1 and b["blue_win"] == 0
    assert a["index_reversed"] and not a["reversed"]  # draft metadata corrects erroneous schedule sides
    assert a["orientation_source"] == "draft_champions" and a["day_offset"] == 1
    out = ingame.pro_frames(work_dir, first, {"chain-a": 0.75}, frame_data=frames)
    assert out.iloc[0].prior_logit == .75 and out.iloc[0].date == pd.Timestamp("2026-06-01")
    # Actual reversed frame rosters must flip both the outcome and the rating logit.
    flipped = frames.rename(columns={f"{s}_{r}_champ": f"{'r' if s == 'b' else 'b'}_{r}_champ"
                                     for s in ("b", "r") for r in ("top", "jungle", "mid", "bottom", "support")})
    reverse = ingame.pro_frame_outcomes(work_dir, root=work_dir, games=games, frame_data=flipped)
    out = ingame.pro_frames(work_dir, reverse, {"chain-a": .75}, frame_data=flipped)
    assert out.iloc[0].blue_win == 0 and out.iloc[0].prior_logit == -.75


def test_ambiguous_metadata_match_is_rejected(work_dir):
    index, games, _ = _join_inputs(work_dir)
    duplicate = pd.concat([games, games.assign(game_id="another")], ignore_index=True)
    assert ingame.match_pro_index(index, duplicate) == {}


def test_more_gold_never_reduces_served_tvlogit_probability(work_dir, monkeypatch):
    rng = np.random.default_rng(21)
    rows = pd.DataFrame(rng.normal(size=(1800, len(ingame.FEATURES))), columns=ingame.FEATURES)
    rows["gold_diff"] *= 4000
    rows["minute"] = rng.integers(1, 46, len(rows))
    rows["domain_pro"] = rng.integers(0, 2, len(rows))
    rows["domain"] = np.where(rows.domain_pro == 1, "pro_frames", "soloq")
    p = 1 / (1 + np.exp(-rows.gold_diff / 2500 - rows.prior_logit / 3))
    rows["blue_win"] = rng.binomial(1, p)
    rows.loc[rows.domain_pro == 0, "prior_logit"] = np.nan  # actual mixed-domain missingness
    train, valid = rows.iloc[:1400], rows.iloc[1400:]
    model = ingame.fit_model(train, valid)
    assert isinstance(model, ingame.TimeVaryingLogit)
    assert model.C == min(model.tuning, key=lambda r: r["validation_logloss"])["C"]
    assert {r["C"] for r in model.tuning} == set(ingame.C_GRID)
    assert ingame.check_gold_monotonicity(model, valid)["passed"]
    before = ingame.predict(model, valid)
    model.save_model(work_dir / "ingame_wp.json", {"variant": "both"})
    model, metadata = ingame.load_model(work_dir)
    assert metadata["variant"] == "both"
    np.testing.assert_allclose(ingame.predict(model, valid, metadata), before, rtol=0, atol=0)
    default_root = work_dir / "reports" / "models"
    default_root.mkdir(parents=True)
    model.save_model(default_root / "ingame_wp.json", metadata)
    monkeypatch.setattr(data, "ROOT", work_dir)
    default_model, default_metadata = ingame.load_model()
    np.testing.assert_allclose(ingame.predict(default_model, valid, default_metadata), before, rtol=0, atol=0)
    spans = []
    for i in range(20):
        state = valid.iloc[[i]].copy()
        grid = pd.concat([state] * 81, ignore_index=True)
        grid["gold_diff"] = np.linspace(-20000, 20000, len(grid))
        grid["minute"] = ingame.KNOTS[i % len(ingame.KNOTS)]
        p = ingame.predict(model, grid, metadata)
        assert np.all(np.diff(p) >= -1e-12)
        spans.append(p[-1] - p[0])
    assert max(spans) > .2  # avoid a vacuous check on a constant model


def test_hat_design_and_exact_contributions():
    minutes = np.r_[-5., ingame.KNOTS, 12.5, 70.]
    basis = ingame.time_basis(minutes)
    np.testing.assert_allclose(basis.sum(axis=1), 1)
    np.testing.assert_array_equal(basis[1:10], np.eye(9))
    np.testing.assert_array_equal(basis[0], basis[1])
    np.testing.assert_array_equal(basis[-1], basis[9])
    np.testing.assert_array_equal(basis[-2], [0, 0, .5, .5, 0, 0, 0, 0, 0])
    rows = pd.DataFrame({f: np.arange(1., len(minutes)+1) for f in ingame.TV_FEATURES})
    rows["minute"] = minutes
    rows["gold_diff"] *= 1000
    rows["cs_diff"] *= 10
    n_coefs = (1 + len(ingame.TV_FEATURES)) * len(ingame.KNOTS)
    model = ingame.TimeVaryingLogit(np.arange(float(n_coefs)) / 100, .25, .01)
    contributions = ingame.feature_contributions(model, rows)
    expected = .25 + basis @ model.coef[:9] + contributions.sum(axis=1)
    np.testing.assert_allclose(model.decision_function(rows), expected)
    curves = ingame.coefficient_curves(model)
    for i, f in enumerate(ingame.TV_FEATURES):
        np.testing.assert_allclose(contributions[:, i],
                                   np.interp(minutes, ingame.KNOTS, curves["features"][f]) * np.arange(1., len(minutes)+1))
    report = ingame.importance_by_bucket(model, rows.iloc[1:])
    bucket = ingame.buckets(rows.minute.iloc[1:])
    for end in set(bucket):
        np.testing.assert_allclose(list(report[ingame.bucket_label(end)]["mean_abs_contribution"].values()),
                                   np.abs(contributions[1:][bucket == end]).mean(axis=0))


def test_only_truly_unavailable_prior_is_zero_and_snapshots_are_rejected():
    rows = pd.DataFrame([{**{f: 1. for f in ingame.TV_FEATURES}, "minute": 10.,
                          "domain": "soloq", "blue_win": 1}])
    rows["prior_logit"] = np.nan
    assert (ingame.design(rows)[:, -len(ingame.KNOTS):] == 0).all()
    with pytest.raises(ValueError, match="Only solo queue"):
        ingame.design(rows.assign(domain="pro_frames"))
    with pytest.raises(ValueError, match="All state fields"):
        ingame.design(rows.assign(tower_diff=np.nan))
    with pytest.raises(ValueError, match="frame rows only"):
        ingame.fit_model(rows.assign(domain="pro_snapshot"), rows)


def test_negative_unconstrained_gold_is_refit_before_selection():
    rng = np.random.default_rng(42)
    rows = pd.DataFrame({f: np.zeros(800) for f in ingame.TV_FEATURES})
    rows["minute"] = rng.integers(1, 61, len(rows))
    rows["gold_diff"] = rng.normal(0, 3000, len(rows))
    rows["blue_win"] = (rows.gold_diff < 0).astype(int)
    model = ingame.fit_model(rows.iloc[:600], rows.iloc[600:], c_grid=(.003,))
    assert model.gold_bound_refit and min(model.unconstrained_gold) < 0
    check = ingame.check_gold_monotonicity(model, rows.iloc[600:])
    assert check["nonnegative_at_every_knot"] and "correlated" in check["explanation"]


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_dashboard_renders_ingame_charts_under_apptest(work_dir, monkeypatch, mode):
    import tempfile
    # AppTest creates a module-level TemporaryDirectory. Give it inherited ACLs,
    # too; the constructor's default 0700 is unreadable in this Windows sandbox.
    def workspace_temp(suffix=None, prefix=None, dir=None):
        path = work_dir / f"streamlit-{uuid.uuid4().hex}"
        path.mkdir()
        return str(path)
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "mkdtemp", workspace_temp)
        from streamlit.testing.v1 import AppTest
    reports = work_dir / "reports"
    reports.mkdir()
    snap = "2026-10-29"
    monkeypatch.setattr(data, "ROOT", work_dir)
    monkeypatch.setattr(data, "latest_snapshot", lambda: work_dir / snap)
    monkeypatch.setenv("LOLWORLDS_THEME", mode)
    report = {"default_variant": "both", "calibration": [{"n": 10, "pred": .2, "actual": .3}],
              "importance_by_minute": {"(0, 5]": {"n": 10, "mean_abs_contribution": {f: .1 for f in ingame.TV_FEATURES}},
                                       "(5, 10]": {"n": 10, "mean_abs_contribution": {f: .2 for f in ingame.TV_FEATURES}}},
              "importance_interpretation": "Gold matters.", "solo_queue_caveat": ingame.SOLOQ_CAVEAT}
    game = {"date": snap, "blue": "Blue", "red": "Red", "winner": "Blue", "blue_win": 1,
            "league": "worlds", "frames": [{"minute": 1, "p_blue": .4}, {"minute": 2, "p_blue": .6}]}
    curves = {"variant": "both", "games": [{**game, "game_id": "a", "esports_game_id": "one"},
                                            {**game, "game_id": "b", "esports_game_id": "two"}]}
    (reports / f"ingame_{snap}.json").write_text(json.dumps(report))
    (reports / f"ingame_curves_{snap}.json").write_text(json.dumps(curves))
    app = AppTest.from_file(str(Path(ingame.__file__).with_name("dashboard.py"))).run(timeout=30)
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 3
    app.selectbox[0].select("b").run(timeout=30)
    assert not app.exception and len(app.dataframe) == 3
