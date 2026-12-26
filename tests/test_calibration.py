"""Cutoff, identity, pairing and gate regressions for the frozen experiment."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from lolworlds import calibration as experiment
from lolworlds import backtest_rolling, data
from lolworlds.ratings import Params, RegionElo


def history():
    rows = []
    for year in range(2014, 2022):
        for event, month in enumerate((5, 10)):
            sequence = [("LCK", "A", "C", 1), ("LPL", "B", "D", 0),
                        ("MSI", "A", "B", (year+event) % 2),
                        ("MSI", "B", "A", 0), ("MSI", "A", "B", 1)]
            for i, (league, blue, red, y) in enumerate(sequence):
                rows.append(dict(game_id=f"{year}_{event}_{i}",
                                 date=pd.Timestamp(year, month, 1)+pd.Timedelta(hours=i),
                                 year=year, game_number=max(1, i-1), league=league,
                                 team_id_b=blue, team_id_r=red, team_name_b=blue, team_name_r=red,
                                 y=y, cross_league=league == "MSI"))
    return pd.DataFrame(rows)


def test_all_fitted_calibrations_and_choices_exclude_test_year(monkeypatch, tmp_path):
    cutoff = pd.Timestamp("2020-01-01")
    calls = []
    original_weighted = experiment.weighted_calibration
    original_sd = experiment.choose_sd

    def tune(g, val, grid):
        assert (g.date < cutoff).all()
        assert set(g.loc[val, "year"]) == {2018, 2019}
        calls.append("tune")
        p = Params(k=12, k_league=16, side=30, regress=.75)
        return p, pd.DataFrame([{**asdict(p), "logloss": .6}])

    def weighted(games, end, half):
        assert (games.date < cutoff).all()
        assert (games.date < pd.Timestamp(end)).all()
        calls.append("weighted")
        return original_weighted(games, end, half)

    def sd(model, series, fit, grid=experiment.SDS):
        assert (series.start < cutoff).all()
        calls.append("sd")
        return original_sd(model, series, fit, grid)

    monkeypatch.setattr(experiment, "tune", tune)
    monkeypatch.setattr(experiment, "weighted_calibration", weighted)
    monkeypatch.setattr(experiment, "choose_sd", sd)
    original = experiment.fit_year(history(), 2020, cache_dir=tmp_path/"original")
    changed = history()
    future = changed.year >= 2020
    changed.loc[future, "y"] = 1-changed.loc[future, "y"]
    changed.loc[future, "team_id_b"] = "FUTURE"
    changed.loc[future, "league"] = "LPL"
    changed.loc[future, "cross_league"] = False
    # Use a different directory: invariance must hold without cache reuse.
    mutated = experiment.fit_year(changed, 2020, cache_dir=tmp_path/"changed")
    assert original["fits"] == mutated["fits"]
    assert original["params"] == mutated["params"]
    assert original["audit"] == mutated["audit"]
    assert set(original["fits"]) == set(experiment.NAMES)
    assert calls.count("weighted") >= 12 and calls.count("sd") == 8
    n = len(calls)
    assert experiment.fit_year(changed, 2020, cache_dir=tmp_path/"original") == original
    assert len(calls) == n


def test_baseline_predictions_are_byte_identical_to_existing_rolling():
    g = history()
    params = Params(k=12, k_league=16, side=30, regress=.75)
    fit = {"params": asdict(params), "calibration": [-.03, .86], "extra_sd": 150}
    expected = backtest_rolling.predict_year(g, 2020, {"region_elo": fit})["region_elo"]
    actual = experiment.predict_year(g, 2020,
        {"params": asdict(params), "fits": {"baseline": fit}})["baseline"]
    for cohort, old in (("games", "games_intl"), ("series", "series_intl")):
        ids, y, p = expected[old]
        assert actual[cohort]["ids"] == ids
        np.testing.assert_array_equal(actual[cohort]["y"], y)
        np.testing.assert_array_equal(actual[cohort]["p"], p)


def test_default_fit_reproduces_latest_snapshot_report():
    from lolworlds.cli import fit_model
    snapshot = data.RAW/"2026-10-31"
    report_path = data.ROOT/"reports/backtest_2026-10-31.json"
    if not snapshot.exists() or not report_path.exists():
        pytest.skip("Offline latest snapshot/report unavailable")
    expected = json.loads(report_path.read_text())
    _, _, actual, _ = fit_model(snapshot, verbose=False, retune=False)
    assert actual == expected


def test_trace_and_identity_options_preserve_production_probabilities():
    g = history()
    params = Params()
    model, games, series = experiment.features(g, params)
    ordinary = RegionElo(params)
    expected = ordinary.run(g)
    np.testing.assert_array_equal(expected[g.cross_league], games.raw)
    assert model.team == ordinary.team and model.league == ordinary.league
    fit = {"calibration": [.02, .9], "extra_sd": 100}
    identity = {**fit, "series_slope": 1., "league_factor": 1.}
    np.testing.assert_array_equal(experiment.game_prob(games, fit), experiment.game_prob(games, identity))
    np.testing.assert_array_equal(experiment.series_prob(model, series, fit), experiment.series_prob(model, series, identity))
    assert experiment.weighted_calibration(games, "2022-01-01", None) == experiment.weighted_calibration(games, "2030-01-01", None)


def test_bootstrap_keeps_whole_series_and_year_strata():
    item = {"cluster": ["a", "a", "b", "c", "d", "d"], "year": [2020]*3+[2021]*3}
    weights = experiment.bootstrap_weights(item, 100)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    np.testing.assert_array_equal(weights[:, 4], weights[:, 5])
    np.testing.assert_array_equal(weights[:, 0]+weights[:, 2], np.full(100, 2))
    np.testing.assert_array_equal(weights[:, 3]+weights[:, 4], np.full(100, 2))
    g = history().query("cross_league")
    labels = experiment.cluster_labels(g)
    assert labels.nunique() == len(data.series_from_games(g))
    assert labels.groupby(labels).size().eq(3).all()


def test_adoption_requires_ci_game_guard_and_every_leave_year_out():
    name = "series_slope"
    def row(gain):
        return {"series": {name: {"gain": {"value": gain}, "n": 10}}}
    pooled = {"series": {name: {"gain": {"value": .02, "ci95": [.01, .03], "ci98_75": [.001, .04]}}},
              "games": {name: {"gain": {"value": 0., "ci95": [0., 0.]}}}}
    assert experiment.adoption(pooled, {"2020": row(.01), "2021": row(.03)}, name)["adopt"]
    assert not experiment.adoption(pooled, {"2020": row(-.01), "2021": row(.05)}, name)["adopt"]
    pooled["games"][name]["gain"]["ci95"] = [-.02, -.01]
    assert not experiment.adoption(pooled, {"2020": row(.01), "2021": row(.03)}, name)["adopt"]
    pooled["games"][name]["gain"]["ci95"] = [0., 0.]
    pooled["series"][name]["gain"]["ci95"] = [-.01, .03]
    assert not experiment.adoption(pooled, {"2020": row(.01), "2021": row(.03)}, name)["adopt"]


def test_diagnostic_reports_separation_and_matches_logistic_fit():
    from sklearn.linear_model import LogisticRegression
    p = np.linspace(.05, .95, 60)
    y = np.random.default_rng(1).binomial(1, p)
    item = {"p": p.tolist(), "y": y.tolist()}
    diagnostic = experiment.calibration_diagnostic(item)
    lr = LogisticRegression(C=1e10, tol=1e-10).fit(np.log(p/(1-p))[:, None], y)
    np.testing.assert_allclose([diagnostic["intercept"], diagnostic["slope"]],
                               [lr.intercept_[0], lr.coef_[0, 0]], atol=1e-5)
    separated = experiment.calibration_diagnostic({"p": [.1, .9], "y": [0, 1]}, np.ones((2, 2)))
    assert separated["slope"] is None and separated["bootstrap_invalid"] == 2
