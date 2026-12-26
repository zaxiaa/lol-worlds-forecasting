"""Regression tests for information timing and series-level inference."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lolworlds.draft.features import FeatureStore, _days
from lolworlds.draft.pool_depth import (
    build_depth_frame, design_matrix, fit_logit, quintile_table,
    series_bootstrap_weights, team_depth,
)
from lolworlds.draft.sequence import GameDraft, ROLES


CHAMPIONS = [f"{team}_{role}_{version}" for team in ("F", "S") for role in ROLES for version in (0, 1)]


def game(gid, date, version=0, number=1, locked=None, series="series", blue="F", winner=1):
    players = {team: {role: f"{team}_{role}_player" for role in ROLES} for team in ("F", "S")}
    roles = {team: {f"{team}_{role}_{version}": role for role in ROLES} for team in ("F", "S")}
    actions = [(team, "pick", champ) for team, champs in roles.items() for champ in champs]
    return GameDraft(gid, pd.Timestamp(date), "LCK", "test", "F", "S", blue, winner,
                     actions, players, roles, (series,), number, set(locked or ()))


def test_locked_comfort_champions_reduce_both_depth_measures():
    store = FeatureStore(CHAMPIONS)
    g = game("history", "2024-12-31")
    now = _days(g.date)
    for role, name in g.players["F"].items():
        counts = np.zeros(store.C)
        counts[store.idx[f"F_{role}_0"]] = 4
        counts[store.idx[f"F_{role}_1"]] = 2
        store.player_champ.add(name, now, counts)
        store.player_games.add(name, now, 6)
    unlocked = team_depth(store, g.players["F"], set(), now)
    locked = {f"F_{role}_0" for role in ROLES}
    restricted = team_depth(store, g.players["F"], locked, now)
    assert unlocked.remaining_share == 1
    assert unlocked.available_count == 2  # includes exact >=2 boundary
    assert restricted.remaining_share == pytest.approx(2 / 6)
    assert restricted.available_count == 1
    assert restricted.min_history == 6
    # Reading a restricted pool must not mutate the stored player counts.
    assert team_depth(store, g.players["F"], set(), now) == unlocked
    exhausted = team_depth(store, g.players["F"], set(CHAMPIONS), now)
    assert exhausted.remaining_share == 0
    assert exhausted.available_count == 0


def test_depth_decays_at_the_current_game_time():
    store = FeatureStore(CHAMPIONS)
    g = game("history", "2024-12-31")
    now = _days(g.date)
    for role, name in g.players["F"].items():
        counts = np.zeros(store.C)
        counts[store.idx[f"F_{role}_0"]] = 3
        counts[store.idx[f"F_{role}_1"]] = 1
        store.player_champ.add(name, now, counts)
        store.player_games.add(name, now, 4)
    locked = {f"F_{role}_0" for role in ROLES}
    assert team_depth(store, g.players["F"], set(), now).available_count == 1
    later = team_depth(store, g.players["F"], locked, now + 120)
    assert later.remaining_share == pytest.approx(.25)
    assert later.available_count == 0
    assert later.min_history == pytest.approx(2)


def test_features_use_pregame_state_and_ignore_current_and_future_results():
    history = game("history", "2024-12-31", series="warmup")
    current = game("current", "2025-01-01", version=1, number=2,
                   locked={"F_top_0"})
    later = game("later", "2025-01-02", version=1, number=3)
    elo = {"current": .3, "later": -.2}
    original = build_depth_frame([history, current, later], CHAMPIONS, elo).set_index("game_id")
    # Alter every label and played-champion field of the current game. Its
    # starting roster and known prior locks remain the same.
    changed = replace(current, y_first=0, actions=history.actions, roles=history.roles)
    future_changed = replace(later, y_first=0, actions=[], roles={})
    alternative = build_depth_frame([future_changed, changed, history], CHAMPIONS, elo).set_index("game_id")
    feature_cols = ["share_diff", "count_diff", "first_share", "second_share",
                    "first_count", "second_count", "min_history"]
    pd.testing.assert_series_equal(original.loc["current", feature_cols],
                                   alternative.loc["current", feature_cols])
    assert original.loc["current", "first_share"] == pytest.approx(.8)
    assert original.loc["current", "second_share"] == 1
    # Exactly one past game per player, decayed by one day: not two games.
    assert original.loc["current", "min_history"] == pytest.approx(0.5 ** (1 / 120))
    assert original.loc["later", "min_history"] > original.loc["current", "min_history"]
    prefix = build_depth_frame([history, current], CHAMPIONS, elo).set_index("game_id")
    pd.testing.assert_series_equal(original.loc["current", feature_cols], prefix.loc["current", feature_cols])


def test_equal_timestamp_games_do_not_update_one_anothers_features():
    history = game("history", "2024-12-31", series="warmup")
    a = game("a", "2025-01-01", version=1, number=1)
    b = game("b", "2025-01-01", version=1, number=2, locked={"F_top_0"})
    frame = build_depth_frame([history, a, b], CHAMPIONS, {"a": 0, "b": 0}).set_index("game_id")
    assert frame.loc["a", "min_history"] == frame.loc["b", "min_history"]
    assert frame.loc["b", "first_share"] == pytest.approx(.8)
    assert frame.loc["b", "ambiguous_series_time"]
    assert not frame.loc["b", "usable"]


def test_current_violation_does_not_retroactively_select_games():
    history = game("history", "2024-12-31", series="warmup")
    a = game("a", "2025-01-01")
    b = game("b", "2025-01-01 01:00", number=2, locked={"F_top_0"})
    c = game("c", "2025-01-01 02:00", number=3, version=1)
    frame = build_depth_frame([history, a, b, c], CHAMPIONS, {g.game_id: 0 for g in [a, b, c]})
    assert frame.current_repeat.tolist() == [False, True, False]
    assert frame.prior_violation.tolist() == [False, False, True]
    assert frame.usable.all()


def test_rating_is_flipped_when_first_pick_is_red():
    history = game("history", "2024-12-31", series="warmup")
    g = game("red", "2025-01-01", blue="S")
    row = build_depth_frame([history, g], CHAMPIONS, {"red": .7}).iloc[0]
    assert row.rating_logit == -.7
    assert row.first_blue == 0


def test_missing_history_is_excluded_not_imputed_as_zero_depth():
    g = game("new", "2025-01-01")
    frame = build_depth_frame([g], CHAMPIONS, {"new": 0})
    assert pd.isna(frame.share_diff.iloc[0])
    assert not frame.usable.iloc[0]
    store = FeatureStore(CHAMPIONS)
    missing_role = {k: v for k, v in g.players["F"].items() if k != "sup"}
    assert np.isnan(team_depth(store, missing_role, set(), _days(g.date)).remaining_share)


def test_bootstrap_draws_whole_series_and_preserves_game_weights():
    series_ids = ["a", "a", "a", "b", "c", "c"]
    weights = series_bootstrap_weights(series_ids, np.random.default_rng(8))
    assert weights[0] == weights[1] == weights[2]
    assert weights[4] == weights[5]
    assert weights[0] + weights[3] + weights[4] == 3  # three series draws
    np.testing.assert_array_equal(weights, series_bootstrap_weights(series_ids, np.random.default_rng(8)))


def test_interaction_includes_stage_main_effect_and_fixed_units():
    frame = pd.DataFrame({"rating_logit": [.2, -.2], "first_blue": [1, 0],
                          "share_diff": [.1, .2], "game_in_series": [2, 5]})
    x, names = design_matrix(frame, "share", "interaction")
    assert names[-3:] == ["share_diff", "game_minus_2", "share_diff_x_game_minus_2"]
    np.testing.assert_allclose(x[:, -3:], [[1, 0, 0], [2, 3, 6]])


def test_unidentified_side_is_omitted_and_cluster_weighting_matches_duplication():
    x = np.column_stack([np.ones(8), np.tile([-1., 1.], 4), np.ones(8)])
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    weights = np.array([2, 2, 1, 1, 3, 3, 1, 1])
    fit = fit_logit(x, y, weights)
    duplicated = np.repeat(np.arange(len(y)), weights)
    repeated = fit_logit(x[duplicated], y[duplicated])
    assert fit.omitted == (2,)
    assert fit.coef[2] == 0
    np.testing.assert_allclose(fit.coef, repeated.coef, atol=1e-7)


def test_game_one_share_placebo_is_tied_not_artificial_quintiles():
    history = game("history", "2024-12-31", series="warmup")
    a = game("a", "2025-01-01")
    b = game("b", "2025-01-01 01:00", number=2)
    frame = build_depth_frame([history, a, b], CHAMPIONS, {"a": 0, "b": 0})
    baseline = fit_logit(np.ones((4, 1)), np.array([0, 0, 1, 1]))
    # The rating design has three columns; supply its equivalent intercept-only fit.
    baseline.coef = np.array([baseline.coef[0], 0., 0.])
    table = quintile_table(frame, baseline)
    placebo = table[(table.metric == "share") & (table.group == "Game 1 placebo")]
    assert placebo.bin.tolist() == ["All (tied)"]
    assert placebo["min"].tolist() == [0.0]
    assert placebo["max"].tolist() == [0.0]


def test_count_difference_is_on_exact_grid_so_equal_depths_stay_tied(monkeypatch):
    from lolworlds.draft import pool_depth

    # Both are mathematically 0.2, but raw float subtraction differs.
    values = iter([2.4, 2.2, 2.2, 2.0])
    monkeypatch.setattr(pool_depth, "team_depth", lambda *args: pool_depth.TeamDepth(1., next(values), 10.))
    a = game("a", "2025-01-01")
    b = game("b", "2025-01-02", number=2)
    frame = build_depth_frame([a, b], CHAMPIONS, {"a": 0, "b": 0})
    assert frame.count_diff.tolist() == [.2, .2]
