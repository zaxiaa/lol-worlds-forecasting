from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import pytest

from lolworlds import backtest_rolling as br
from lolworlds.ratings import Params


def history():
    rows = []
    for year in range(2017, 2022):
        games = [("LCK", "A", "C", 1), ("LPL", "B", "D", 0),
                 ("MSI", "A", "B", 1), ("MSI", "A", "B", 0), ("MSI", "A", "B", 1)]
        for i, (league, a, b, y) in enumerate(games):
            rows.append(dict(game_id=f"{year}_{i}", date=pd.Timestamp(f"{year}-05-01")+pd.Timedelta(hours=i),
                             year=year, game_number=max(1, i-1), league=league,
                             team_id_b=a, team_id_r=b, team_name_b=a, team_name_r=b,
                             y=y, cross_league=league == "MSI"))
    return pd.DataFrame(rows)


def test_every_tuning_and_calibration_input_is_before_test_year(monkeypatch, tmp_path):
    seen = []
    def tune(g, val, grid):
        assert (g.date < pd.Timestamp("2020-01-01")).all()
        assert set(g.loc[val, "year"]) == {2018, 2019}
        seen.append(len(g))
        params = Params(**{k: values[0] for k, values in grid.items()})
        return params, pd.DataFrame([{**asdict(params), "logloss": .6}])
    monkeypatch.setattr(br, "tune", tune)
    with np.errstate(over="ignore"):
        fitted = br.fit_year(history(), 2020, cache_dir=tmp_path)
    assert len(seen) > 5
    assert fitted["audit"]["validation_years"] == [2018, 2019]
    assert fitted["audit"]["n_on_or_after_cutoff_used"] == 0
    # Future results cannot affect the fit/cache, even when all are changed.
    changed = history()
    changed.loc[changed.year >= 2020, "y"] = 0
    n_calls = len(seen)
    assert br.fit_year(changed, 2020, cache_dir=tmp_path) == fitted
    assert len(seen) == n_calls


def test_gate_requires_both_international_cis_and_all_game_guard():
    def pool(game, series, all_games):
        return {c: {"mov": {"log_loss_gain_vs_region_elo": {"value": (v[0]+v[1])/2, "ci95": v}}}
                for c, v in zip(br.COHORTS, (game, series, all_games))}
    assert br.adoption(pool([.01, .02], [.01, .02], [-.01, .01]), "mov")["adopt"]
    assert not br.adoption(pool([.01, .02], [-.01, .02], [-.01, .01]), "mov")["adopt"]
    assert not br.adoption(pool([.01, .02], [.01, .02], [-.02, -.01]), "mov")["adopt"]


def test_bootstrap_pairing_and_metrics():
    y = np.array([0, 1, 0, 1])
    predictions = {v: {c: (["a", "b", "c", "d"], y, np.full(4, .5)) for c in br.COHORTS}
                   for v in br.VARIANTS}
    result = br.summarize(predictions, draws=100)
    for c in br.COHORTS:
        assert result[c]["mov"]["log_loss_gain_vs_region_elo"] == {"value": 0., "ci95": [0., 0.]}
        assert result[c]["mov"]["brier"]["value"] == .25


def test_default_fit_reproduces_current_committed_report():
    from lolworlds import cli, data
    snap = data.RAW/"2026-10-30T0939"
    path = data.ROOT/"reports/backtest_2026-10-30T0939.json"
    if not snap.exists() or not path.exists():
        pytest.skip("Offline current snapshot/report unavailable")
    expected = json.loads(path.read_text(encoding="utf-8"))
    _, _, actual, _ = cli.fit_model(snap, verbose=False, retune=False)
    assert actual == expected
