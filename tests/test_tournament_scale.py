from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from lolworlds import cli, tournament_scale as ts
from lolworlds.ratings import Params, RegionElo
from lolworlds.tournament import Simulator, Team


def legacy_inputs():
    teams = [Team(f"T{i}", f"T{i}", f"R{i % 4}") for i in range(16)]
    model = RegionElo(
        Params(side=30), team={t.team_id: float(20*i - 150) for i, t in enumerate(teams)},
        league={f"R{i}": float(30*i - 45) for i in range(4)},
        team_league={t.team_id: t.region for t in teams}, calib=(-.03, .92))
    return model, teams


@pytest.mark.parametrize("kwargs", [{}, {"tournament_scale": 1.0}])
def test_scale_one_is_bit_identical_to_original_simulator(kwargs):
    # Captured from the unmodified simulator before adding tournament_scale.
    # Full 16-team Swiss + knockout run, nonzero team AND shared league noise.
    expected = np.array([
        [0.125, 0.03125, 0.0078125, 0, 0.015625],
        [0.265625, 0.03125, 0.0078125, 0, 0.046875],
        [0.625, 0.3515625, 0.125, 0.0390625, 0.09375],
        [0.765625, 0.4296875, 0.234375, 0.109375, 0.2890625],
        [0.6015625, 0.34375, 0.15625, 0.046875, 0.1953125],
        [0.640625, 0.3515625, 0.2109375, 0.109375, 0.2265625],
        [0.7890625, 0.53125, 0.328125, 0.1953125, 0.2421875],
        [0.890625, 0.6953125, 0.46875, 0.328125, 0.3125],
        [0.1640625, 0.03125, 0.0078125, 0.0078125, 0.03125],
        [0.46875, 0.1953125, 0.078125, 0.03125, 0.0546875],
        [0.21875, 0.015625, 0, 0, 0.0390625],
        [0.375, 0.1015625, 0.03125, 0.015625, 0.046875],
        [0.484375, 0.1796875, 0.078125, 0.03125, 0.078125],
        [0.5390625, 0.234375, 0.0625, 0.0078125, 0.1015625],
        [0.40625, 0.140625, 0.0546875, 0.03125, 0.09375],
        [0.640625, 0.3359375, 0.1484375, 0.046875, 0.1328125],
    ])
    model, teams = legacy_inputs()
    actual = Simulator(model, teams, 75, 60, seed=1729, **kwargs).run([], n=128).sort_index()
    assert list(actual.columns) == ["knockouts", "semis", "final", "champion", "swiss_3-0"]
    assert list(actual.index) == sorted(t.name for t in teams)
    assert actual.to_numpy().tobytes() == expected.tobytes()


def test_scale_multiplies_both_sources_of_noise():
    model, teams = legacy_inputs()
    scaled = Simulator(model, teams, 75, 60, seed=42, tournament_scale=2.5).run([], n=128)
    equivalent = Simulator(model, teams, 187.5, 150, seed=42).run([], n=128)
    assert scaled.equals(equivalent)
    assert not scaled.equals(Simulator(model, teams, 75, 60, seed=42).run([], n=128))


@pytest.mark.parametrize("scale", [0, 0.999, -1, float("nan"), float("inf"), -float("inf")])
def test_invalid_scale_rejected(scale):
    with pytest.raises(ValueError, match="finite and >= 1"):
        Simulator(*legacy_inputs(), tournament_scale=scale)


def selection_scores():
    # Each year's preferred scale differs; neither checkpoint may be ignored.
    losses = {2023: {1.: (.1, .3), 2.: (.2, .1)},
              2024: {1.: (.1, .1), 2.: (.2, .2)},
              2025: {1.: (.4, .4), 2.: (.1, .1)}}
    return {year: {scale: {cp: {"n_teams": 16, "rps": loss}
                          for cp, loss in zip(ts.bt.CHECKPOINTS, pair)}
                   for scale, pair in rows.items()} for year, rows in losses.items()}


def test_loyo_selector_receives_only_other_years(monkeypatch):
    original = ts.select_scale
    calls = []

    def spy(training):
        calls.append(set(training))
        return original(training)

    monkeypatch.setattr(ts, "select_scale", spy)
    folds = ts.select_loyo(selection_scores())
    assert calls == [{2024, 2025}, {2023, 2025}, {2023, 2024}]
    assert folds[2023]["selected_scale"] == 2
    assert folds[2024]["selected_scale"] == 2
    assert folds[2025]["selected_scale"] == 1


@pytest.mark.parametrize("held_out", [2023, 2024, 2025])
def test_held_out_scores_cannot_affect_its_selection(held_out):
    scores = selection_scores()
    expected = ts.select_loyo(scores)[held_out]
    altered = deepcopy(scores)
    # Even an adversarial held-out result cannot change its own selected scale
    # or training objectives. Other folds are allowed to respond to this year.
    for scale, rows in altered[held_out].items():
        for metrics in rows.values():
            metrics["rps"] = 0 if scale != expected["selected_scale"] else 1000
    assert ts.select_loyo(altered)[held_out] == expected


def test_equal_checkpoint_weights_and_smallest_scale_tie_break():
    rows = {2023: {2.: {"pre_swiss": {"n_teams": 16, "rps": .3},
                       "pre_knockout": {"n_teams": 16, "rps": .1}},
                   1.: {"pre_swiss": {"n_teams": 16, "rps": .1},
                       "pre_knockout": {"n_teams": 16, "rps": .3}}}}
    scale, objectives = ts.select_scale(rows)
    assert scale == 1
    assert objectives == {1.: .2, 2.: .2}


@pytest.mark.parametrize("configured,override,expected", [(3., None, 3.), (3., 2., 2.), (None, None, 1.)])
def test_forecast_uses_config_and_cli_override(monkeypatch, configured, override, expected):
    model, teams = legacy_inputs()
    cfg = {"league": "WLDs", "main_event_start": "2026-10-23",
           "teams": [{"name": t.name, "region": t.region} for t in teams]}
    if configured is not None:
        cfg["tournament_scale"] = configured
    forecast_dir = Path("test-tournament-scale")
    writes = {}
    original_read = Path.read_text

    def read_config(path, **kwargs):
        return yaml.safe_dump(cfg) if path == forecast_dir / "worlds.yaml" else original_read(path, **kwargs)

    def capture_report(path, text, **kwargs):
        writes[path] = text
        return len(text)

    monkeypatch.setattr(Path, "read_text", read_config)
    games = pd.DataFrame({"league": pd.Series(dtype=str), "date": pd.Series(dtype="datetime64[ns]"),
                          "team_id_b": pd.Series(dtype=str), "team_id_r": pd.Series(dtype=str)})
    from lolworlds import forecast
    monkeypatch.setattr(forecast.storage, "get_store", lambda: SimpleNamespace(
        write_text=lambda path, text, message: capture_report(path, text)))
    monkeypatch.setattr(cli, "ROOT", forecast_dir)
    monkeypatch.setattr(forecast, "ROOT", forecast_dir)
    monkeypatch.setattr(cli.data, "team_names", lambda g: {t.team_id: t.name for t in teams})
    monkeypatch.setattr(cli.data, "series_from_games", lambda g: pd.DataFrame())
    monkeypatch.setattr(cli, "fit_model", lambda *a, **kw: (
        model, games, {"params": vars(model.params), "extra_sd": 150}, None))
    received = []

    def spy_simulator(*args, **kwargs):
        received.append(kwargs["tournament_scale"])
        return Simulator(*args, **kwargs)

    monkeypatch.setattr(forecast, "Simulator", spy_simulator)
    cli.cmd_forecast(SimpleNamespace(config="worlds.yaml", snapshot="synthetic", model="elo",
                                     n=1, seed=41, tournament_scale=override, no_feed=True))
    assert received == [expected]
    report = writes[forecast_dir / "reports" / "worlds2026_forecast_synthetic.md"]
    assert f"tournament_scale {expected:g}" in report
