from dataclasses import replace
from math import erf, sqrt

import numpy as np
import pandas as pd
import pytest

from lolworlds.backtest_bt import intl_series, metrics
from lolworlds.cli import _intl_series
from lolworlds.ratings_bt import BTParams, DynamicBT, series_probability, tune
from lolworlds.series import p_series
from lolworlds.tournament import Simulator, Team


def games(rows):
    """Rows are (date, blue, red, league, outcome)."""
    g = pd.DataFrame(rows, columns=["date", "team_id_b", "team_id_r", "league", "y"])
    g["date"] = pd.to_datetime(g.date, format="mixed")
    g["year"] = g.date.dt.year
    g["game_id"] = [f"game_{i}" for i in range(len(g))]
    g["cross_league"] = g.league == "WLDs"
    return g


def frozen_params(**kwargs):
    return replace(BTParams(), team_process_var=0, league_process_var=0,
                   team_season_var=0, league_season_var=0, **kwargs)


def test_walk_forward_has_no_lookahead_even_in_memberships():
    g = games([
        ("2024-01-01", "A", "A2", "L1", 1),
        ("2024-01-02", "B", "B2", "L2", 1),
        ("2024-02-01", "A", "B", "WLDs", 1),
        ("2024-02-02", "A", "A2", "L1", 0),
        ("2024-02-03", "B", "B2", "L2", 1),
    ])
    original = g.copy(deep=True)
    altered = g.copy()
    altered.loc[3:, "y"] = 1 - altered.loc[3:, "y"]
    altered.loc[3:, "team_id_r"] = "new_future_team"
    altered.loc[3:, "league"] = "new_future_league"
    result = DynamicBT().run(g)
    pd.testing.assert_frame_equal(result.iloc[:3], DynamicBT().run(altered).iloc[:3])
    pd.testing.assert_frame_equal(result.iloc[:3], DynamicBT().run(g.iloc[:3]))
    # Even the result of the predicted game cannot affect its pre-game columns.
    altered = g.copy()
    altered.loc[2, "y"] = 0
    cols = ["p_blue", "mean_b", "mean_r", "var_b", "var_r", "cov_br", "diff_mean", "diff_var"]
    np.testing.assert_array_equal(result.loc[2, cols], DynamicBT().run(altered).loc[2, cols])
    pd.testing.assert_frame_equal(g, original)


def test_variances_shrink_with_games_but_domestic_results_do_not_identify_league():
    g = games([("2024-01-01", "A", "B", "L1", i % 2) for i in range(100)])
    model = DynamicBT(frozen_params(side=0))
    trace = model.run(g)
    assert trace.posterior_var_b.iloc[-1] < trace.var_b.iloc[0]
    assert trace.diff_var.iloc[-1] < trace.diff_var.iloc[0] / 10
    assert (trace.posterior_var_b <= trace.var_b + 1e-12).all()
    assert model.league_cov[0, 0] == pytest.approx(model.params.league_prior_var)


def test_time_diffusion_and_season_inflation_preserve_mean():
    g = games([("2024-12-31", "A", "B", "L1", 1)])
    p = BTParams(team_process_var=0.002, league_process_var=0.0003,
                 team_season_var=0.2, league_season_var=0.1)
    model = DynamicBT(p)
    model.run(g)
    mean, variance = model.strength("A"), model.strength_variance("A")
    model.advance_to("2025-01-10")
    assert model.strength("A") == pytest.approx(mean)
    assert model.strength_variance("A") == pytest.approx(variance + 10 * (0.002 + 0.0003) + 0.2 + 0.1)
    with pytest.raises(ValueError, match="backwards"):
        model.advance_to("2024-01-01")
    # Inflation also reaches idle teams through the simulator API.
    means, cov = model.posterior(["A", "B"])
    assert cov[0, 0] == pytest.approx(model.strength_variance("A"))
    assert means[0] == pytest.approx(mean)


def test_cross_league_result_updates_shared_means_and_covariance():
    g = games([
        ("2024-01-01", "A", "A2", "L1", 1),
        ("2024-01-01", "B", "B2", "L2", 1),
        ("2024-01-01", "A", "B", "WLDs", 1),
    ])
    p = frozen_params(side=0)
    before = DynamicBT(p)
    before.run(g.iloc[:2])
    after = DynamicBT(p)
    after.run(g)
    assert after.strength("A2") > before.strength("A2")
    assert after.strength("B2") < before.strength("B2")
    assert after.league_cov[0, 1] > 0
    gap = np.array([1, -1])
    assert gap @ after.league_cov @ gap < gap @ before.league_cov @ gap
    assert after.loading[after.team_index["A"]] != 0
    ids = ["A", "A2", "B", "B2"]
    means, cov = after.posterior(ids)
    assert np.linalg.eigvalsh(cov).min() > 0
    assert cov[0, 1] > 0
    # Projection must retain the exact tilted marginal moments, despite dropping
    # conditional correlations. Here equal-strength participants give z=0.
    prior, C = before.posterior(ids)
    v = C[0, 0] + C[2, 2] - 2 * C[0, 2]
    c = C[:, 0] - C[:, 2]
    np.testing.assert_allclose(means, prior + c * sqrt(2 / np.pi) / sqrt(1 + v))
    np.testing.assert_allclose(np.diag(cov), np.diag(C) - c**2 * (2 / np.pi) / (1 + v))


def test_predictive_probability_integrates_prior_variance():
    p = frozen_params(side=0.5)
    model = DynamicBT(p)
    trace = model.run(games([("2024-01-01", "A", "B", "L1", 1)]))
    expected = 0.5 * (1 + erf(p.side / sqrt(2 * (1 + 2 * p.team_prior_var))))
    assert trace.p_blue.iloc[0] == pytest.approx(expected)
    assert trace.diff_var.iloc[0] == pytest.approx(2 * p.team_prior_var)
    assert model.p_blue("A", "A") == pytest.approx(0.5 * (1 + erf(p.side / sqrt(2))))


def test_series_cohort_and_first_game_posterior_match_existing_definitions():
    g = games([
        ("2024-01-01", "A", "A2", "L1", 1),
        ("2024-01-02", "B", "B2", "L2", 1),
        ("2025-01-01 10:00", "A", "B", "WLDs", 1),
        ("2025-01-01 11:00", "B", "A", "WLDs", 1),
        ("2025-01-01 12:00", "A", "B", "WLDs", 1),
    ])
    trace = DynamicBT().run(g)
    series = intl_series(g, trace)
    reference = _intl_series(g, np.full(len(g), 0.5), 0)
    cols = ["team_a", "team_b", "start", "best_of", "y"]
    pd.testing.assert_frame_equal(series[cols], reference[cols])
    assert series.bt_var.iloc[0] == pytest.approx(trace.diff_var.iloc[2])
    assert series.d.iloc[0] == pytest.approx(trace.diff_mean.iloc[2])
    changed = g.copy()
    changed.loc[3:, "y"] = 1 - changed.loc[3:, "y"]
    changed_series = intl_series(changed, DynamicBT().run(changed))
    np.testing.assert_array_equal(series[["d", "bt_var"]], changed_series[["d", "bt_var"]])


def test_series_integration_shares_strength_across_games():
    assert series_probability([0], [1.5], [5], 0.1)[0] == pytest.approx(0.5)
    p = DynamicBT(BTParams(side=0.1)).conditional_neutral(np.array([0.7]))[0]
    assert series_probability([0.7], [0], [5], 0.1)[0] == pytest.approx(p_series(p, 5))
    integrated = series_probability([0.7], [0.8], [5], 0.1)[0]
    from scipy.special import ndtr
    marginal = 0.5 * (ndtr((0.7 + 0.1) / sqrt(1.8)) + ndtr((0.7 - 0.1) / sqrt(1.8)))
    assert abs(integrated - p_series(marginal, 5)) > 0.01
    assert integrated == pytest.approx(series_probability([0.7], [0.8], [5], 0.1, quadrature=100)[0], abs=1e-5)


def test_simulator_posterior_runs_and_preserves_shared_covariance():
    names = [f"T{i}" for i in range(16)]
    teams = [Team(n, n, f"L{i // 4}") for i, n in enumerate(names)]
    g = games([("2024-01-01", names[i], names[i + 1], f"L{i // 4}", 1) for i in range(0, 16, 2)])
    model = DynamicBT()
    model.run(g)
    sim = Simulator(model, teams, seed=1, posterior=True)
    _, cov = model.posterior(names)
    assert cov[0, 2] > 0
    np.testing.assert_allclose(sim.posterior_factor @ sim.posterior_factor.T, cov, atol=1e-12)
    prob = sim._p_matrix()
    np.testing.assert_allclose(prob + prob.T, 1)
    result = sim.run([], n=30)
    assert result.knockouts.sum() == pytest.approx(8)
    assert result.champion.sum() == pytest.approx(1)
    assert result["swiss_3-0"].sum() == pytest.approx(2)
    # extra_sd arguments have no influence in the explicit posterior path.
    other = Simulator(model, teams, team_sd=999, league_sd=999, seed=1, posterior=True)
    np.testing.assert_array_equal(prob, other._p_matrix())


def test_tuning_cannot_use_test_outcomes_or_membership():
    g = games([
        ("2024-01-01", "A", "A2", "L1", 1),
        ("2024-01-02", "B", "B2", "L2", 1),
        ("2024-02-01", "A", "B", "WLDs", 1),
        ("2025-01-01", "A", "B", "WLDs", 0),
    ])
    p, grid = tune(g, candidates=0)
    changed = g.copy()
    changed.loc[3, ["team_id_b", "team_id_r", "league", "y"]] = ["X", "Y", "L3", 1]
    p2, grid2 = tune(changed, candidates=0)
    assert p == p2
    pd.testing.assert_frame_equal(grid, grid2)


def test_bad_source_ids_are_finite_and_self_games_supply_no_evidence():
    g = games([("2024-01-01", "A", "A", "L1", 1), ("2024-01-02", None, None, "L1", 0)])
    g["team_name_b"] = ["A", "UnknownOne"]
    g["team_name_r"] = ["A", "UnknownTwo"]
    model = DynamicBT()
    trace = model.run(g)
    assert np.isfinite(trace.to_numpy()).all()
    assert trace.diff_var.iloc[0] == 0
    assert trace.posterior_var_b.iloc[0] == trace.var_b.iloc[0]
    assert len(model.team_index) == 3


def test_reliability_accounts_for_every_prediction_including_endpoints():
    result = metrics([0, 0, 1, 1], [0, 0.2, 0.9, 1])
    assert sum(b["n"] for b in result["reliability"]) == 4
    assert result["accuracy"] == 1
    assert result["brier"] == pytest.approx((0.04 + 0.01) / 4)


def test_unsorted_games_are_rejected():
    g = games([("2024-02-01", "A", "B", "L1", 1), ("2024-01-01", "A", "B", "L1", 0)])
    with pytest.raises(ValueError, match="chronological"):
        DynamicBT().run(g)
