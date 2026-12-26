"""Draft-end availability, time-ordered stacking and paired game uncertainty."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from lolworlds import ingame
from lolworlds.draft import early
from lolworlds.draft.sequence import GameDraft, ROLES


def fixtures():
    champions = [f"champ{i}" for i in range(10)]
    drafts = []
    for i in range(5):
        date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=i)
        # Games 1 and 2 deliberately share a timestamp.
        if i == 2:
            date = pd.Timestamp("2026-01-02")
        actions = [(team, "pick", c) for team, picks in (("a", champions[:5]), ("b", champions[5:]))
                   for c in picks]
        players = {t: dict(zip(ROLES, [f"{t}-{r}" for r in ROLES])) for t in ("a", "b")}
        roles = {t: dict(zip(picks, ROLES)) for t, picks in (("a", champions[:5]), ("b", champions[5:]))}
        drafts.append(GameDraft(str(i), date, "LCK", "26.1", "a", "b", "a", i % 2,
                                actions, players, roles, (str(i),)))
    games = pd.DataFrame({"game_id": [g.game_id for g in drafts], "y": [g.y_first for g in drafts],
                          "golddiffat10_b": np.arange(5)*100., "golddiffat15_b": np.arange(5)*200.})
    elo = dict.fromkeys(games.game_id, .2)
    duration = dict(zip(games.game_id, [1700., 2200., 2200., 1700., 2200.]))
    return champions, drafts, games, elo, duration


def test_current_and_future_outcomes_gold_and_realized_roles_cannot_change_features():
    champions, drafts, games, elo, durations = fixtures()
    before, scale_before = early.build_frame(drafts, champions, elo, games, durations)
    changed = deepcopy(drafts)
    for g in changed[1:]:
        g.y_first = 1 - g.y_first
        g.roles = {"a": {}, "b": {}}
    changed_games = games.copy()
    changed_games.loc[1:, ["y", "golddiffat10_b", "golddiffat15_b"]] = 999
    changed_durations = {**durations, **{str(i): 1700. for i in range(1, 5)}}
    after, scale_after = early.build_frame(changed, champions, elo, changed_games, changed_durations)
    # Both equal-time games see only game 0, including when game 1 was changed.
    pd.testing.assert_frame_equal(before.loc[:2, early.EARLY_FEATURES], after.loc[:2, early.EARLY_FEATURES])
    pd.testing.assert_frame_equal(scale_before.iloc[:3], scale_after.iloc[:3])
    assert not np.allclose(before.loc[4, early.EARLY_FEATURES].astype(float),
                           after.loc[4, early.EARLY_FEATURES].astype(float))
    assert scale_before.scaling_diff.iloc[-1] != scale_after.scaling_diff.iloc[-1]


def test_future_drafts_do_not_change_previous_champion_statistics():
    champions, drafts, games, elo, durations = fixtures()
    before, scores = early.build_frame(drafts[:3], champions, elo, games, durations)
    changed = deepcopy(drafts)
    changed[3].actions.reverse()
    changed[4].players = {}
    after, later_scores = early.build_frame(changed, champions, elo, games, durations)
    pd.testing.assert_frame_equal(before, after.iloc[:3])
    pd.testing.assert_frame_equal(scores, later_scores.iloc[:3])


def test_scaling_prior_shrinkage_duration_cutoffs_and_sign():
    champions, drafts, *_ = fixtures()
    store = early.ScalingStore(champions)
    now = early._days(drafts[0].date)
    assert store.difference(champions[:5], champions[5:], now) == 0
    g = drafts[0]
    g.y_first = 1
    store.update(g, 2000.)  # excluded middle interval
    np.testing.assert_array_equal(store.scores(now), 0)
    store.update(g, 2100.)
    np.testing.assert_allclose(store.scores(now)[:5], 11/21 - .5)
    score = store.difference(champions[:5], champions[5:], now)
    assert score > 0
    assert store.difference(champions[5:], champions[:5], now) == -score
    assert 0 < store.difference(champions[:5], champions[5:], now+180) < score
    frames = pd.DataFrame({"game_id": ["0", "0"], "reversed": [False, True]})
    out = early.attach_scaling(frames, pd.DataFrame({"game_id": ["0"], "scaling_diff": [score]}))
    np.testing.assert_allclose(out.scaling_diff, [score, -score])


def test_exact_split_boundaries_and_disjoint_games():
    rows = pd.DataFrame({"game_id": ["a", "b", "c", "d"],
                         "date": pd.to_datetime(["2026-04-30", "2026-05-01", "2026-07-31", "2026-08-01"])})
    tr, va, te = early.split(rows)
    assert rows.loc[tr, "game_id"].tolist() == ["a"]
    assert rows.loc[va, "game_id"].tolist() == ["b", "c"]
    assert rows.loc[te, "game_id"].tolist() == ["d"]
    rows.loc[3, "game_id"] = "a"
    with pytest.raises(ValueError, match="two early-model splits"):
        early.split(rows)


def synthetic_frame():
    rng = np.random.default_rng(771)
    dates = pd.date_range("2025-01-01", "2026-10-20", freq="D")
    n = len(dates)
    df = pd.DataFrame(rng.normal(size=(n, len(early.EARLY_FEATURES))), columns=early.EARLY_FEATURES)
    df["date"], df["game_id"], df["series_id"] = dates, [str(i) for i in range(n)], [str(i//3) for i in range(n)]
    df["y"] = rng.binomial(1, 1/(1+np.exp(-df.elo)))
    df["gold10"] = df.elo*400 + df.lane*200 + rng.normal(0, 800, n)
    df["gold15"] = df.elo*700 + df.lane*400 + rng.normal(0, 1000, n)
    return df


def test_temporal_stage1_predictions_never_fit_their_own_or_later_targets():
    frame = synthetic_frame()
    train = frame.loc[early.split(frame)[0]]
    before, audits = early.temporal_predictions(train, early.EARLY_FEATURES, "gold10", 1000.)
    assert all(a["train_max"] < a["predict_min"] for a in audits)
    changed = train.copy()
    changed.loc[changed.date >= "2026-01-01", "gold10"] += 1e8
    after, _ = early.temporal_predictions(changed, early.EARLY_FEATURES, "gold10", 1000.)
    pd.testing.assert_series_equal(before.loc[train.date < "2026-04-01"], after.loc[train.date < "2026-04-01"])
    assert before.loc[train.date < "2025-07-01"].isna().all()
    assert before.loc[train.date >= "2025-07-01"].notna().all()


def test_stage1_fit_and_standardization_exclude_validation_and_test():
    frame = synthetic_frame()
    tr, va, te = early.split(frame)
    model, alpha, _ = early.fit_regression(frame.loc[tr], frame.loc[va], early.EARLY_FEATURES, "gold10")
    assert model[-1].alpha == alpha
    np.testing.assert_allclose(model[0].mean_, frame.loc[tr, early.EARLY_FEATURES].mean())
    changed = frame.copy()
    changed.loc[te, "gold10"] = 1e10
    other, other_alpha, _ = early.fit_regression(changed.loc[tr], changed.loc[va], early.EARLY_FEATURES, "gold10")
    assert alpha == other_alpha
    np.testing.assert_allclose(model.predict(frame.loc[te, early.EARLY_FEATURES]),
                               other.predict(frame.loc[te, early.EARLY_FEATURES]))


def test_paired_bootstrap_keeps_frames_inside_games():
    y, base, candidate = np.array([1, 1, 0, 0]), np.full(4, .5), np.array([.7, .7, .3, .3])
    result = early.bootstrap_delta(y, base, candidate, ["a", "a", "b", "b"], n_bootstrap=100)
    assert result["clusters"] == 2 and result["ci95"][0] > 0
    same = early.bootstrap_delta(y, base, base, ["a", "a", "b", "b"], n_bootstrap=100)
    assert same["gain"] == 0 and same["ci95"] == [0., 0.]
    reverse = early.bootstrap_delta(y, candidate, base, ["a", "a", "b", "b"], n_bootstrap=100)
    assert reverse["gain"] == -result["gain"]


def test_scaling_extension_is_opt_in_and_gold_monotone():
    rng = np.random.default_rng(61)
    frame = pd.DataFrame({f: rng.normal(size=500) for f in ingame.TV_FEATURES})
    frame["gold_diff"] *= 2000
    frame["minute"] = rng.integers(1, 46, len(frame))
    frame["scaling_diff"] = rng.normal(0, .1, len(frame))
    frame["blue_win"] = rng.binomial(1, 1/(1+np.exp(-frame.gold_diff/2500)))
    basic, extension = ingame.design(frame), ingame.design(frame, scaling=True)
    np.testing.assert_array_equal(extension[:, :-2], basic)
    np.testing.assert_allclose(extension[:, -1], frame.scaling_diff/.1 * frame.minute/30)
    model = ingame.fit_model(frame.iloc[:400], frame.iloc[400:], c_grid=(.003,), scaling=True)
    assert model.scaling
    assert ingame.check_gold_monotonicity(model, frame.iloc[400:])["passed"]
    contributions = ingame.feature_contributions(model, frame)
    expected = model.intercept + ingame.time_basis(frame.minute) @ model.coef[:len(ingame.KNOTS)] + contributions.sum(axis=1)
    np.testing.assert_allclose(model.decision_function(frame), expected)
    assert "scaling" in ingame.coefficient_curves(model)
    assert "scaling_x_minute" in next(iter(ingame.importance_by_bucket(model, frame).values()))["mean_abs_contribution"]
    default = ingame.fit_model(frame.iloc[:400], frame.iloc[400:], c_grid=(.003,))
    assert not default.scaling and len(default.coef) == basic.shape[1]


def test_evaluation_reports_cis_and_selects_on_validation():
    report = early.evaluate_early(synthetic_frame(), n_bootstrap=100)
    candidates = report["two_stage"]["candidates"]
    assert report["two_stage"]["selected"] == min(candidates, key=lambda name: candidates[name]["validation_logloss"])
    for target in ("gold10", "gold15"):
        result = report["regression"][target]
        assert result["ratings"]["n"] == result["draft"]["n"]
        assert set(result["improvement"]) == {"r2", "mae"}


def test_test_labels_cannot_select_stage1_or_stage2_models():
    frame = synthetic_frame()
    before = early.evaluate_early(frame, n_bootstrap=100)
    changed = frame.copy()
    test = early.split(changed)[2]
    changed.loc[test, "y"] = 1 - changed.loc[test, "y"]
    changed.loc[test, ["gold10", "gold15"]] += 100000
    after = early.evaluate_early(changed, n_bootstrap=100)
    assert before["two_stage"]["selected"] == after["two_stage"]["selected"]
    for target in ("gold10", "gold15"):
        for name in ("ratings", "draft"):
            assert before["regression"][target][name]["tuning"] == after["regression"][target][name]["tuning"]
    for name in before["two_stage"]["candidates"]:
        assert before["two_stage"]["candidates"][name]["tuning"] == after["two_stage"]["candidates"][name]["tuning"]
