"""Frozen compatibility, post-game causality, transfer behavior and adoption gate."""
import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lolworlds import cli, data
from lolworlds.backtest_mov import adoption, paired_bootstrap
from lolworlds.ratings import Params, RegionElo, tune


def games():
    g = pd.DataFrame([
        ("2023-01-01", "A", "B", "LCK", 1), ("2023-01-02", "C", "D", "LPL", 0),
        ("2023-05-01", "A", "C", "MSI", 1), ("2023-05-02", "C", "A", "MSI", 1),
        ("2024-01-01", "A", "B", "LCK", 0), ("2024-01-02", "C", "D", "LPL", 1),
        ("2024-05-01", "A", "C", "MSI", 0), ("2025-01-01", "A", "C", "LPL", 1),
    ], columns=["date", "team_id_b", "team_id_r", "league", "y"])
    g["date"] = pd.to_datetime(g.date)
    g["year"] = g.date.dt.year
    g["golddiffat15_b"] = [3000., -1000., 2000., 500., -2000., 1000., -4000., 1000.]
    for side in ("b", "r"):
        g["players_" + side] = [tuple(f"{t}{i}" for i in range(5)) for t in g["team_id_" + side]]
    return g


def test_off_reproduces_pre_change_predictions_bit_for_bit():
    # Captured from the unmodified implementation, including league updates,
    # annual regression, side advantage and a team's change of home league.
    expected = np.array([float.fromhex(x) for x in [
        "0x1.160ccfad93e38p-1", "0x1.160ccfad93e38p-1", "0x1.1ecbfff53dc8ep-1",
        "0x1.e1857c604df37p-2", "0x1.17db52697f84ep-1", "0x1.13dcd95a22897p-1",
        "0x1.0ac2ad64e0c81p-1", "0x1.11ff48a9d985ep-1",
    ]])
    params = Params(k=12, k_league=32, side=30, regress=.75)
    assert params.mov_weight == params.player_share == 0.0
    g = games()
    altered = g.copy()
    altered["golddiffat15_b"] = "ignored when off"
    altered["players_b"] = [("new",) * 5] * len(g)
    for frame in (g, altered, g.drop(columns=["players_b", "players_r", "golddiffat15_b"])):
        assert RegionElo(params).run(frame).tobytes() == expected.tobytes()
        explicit = replace(params, mov_weight=0.0, mov_scale=1500, player_share=0.0)
        assert RegionElo(explicit).run(frame).tobytes() == expected.tobytes()


@pytest.mark.skipif(not (data.RAW / "2026-10-29").exists(), reason="requires local frozen snapshot")
def test_off_full_snapshot_has_original_prediction_bytes():
    g = data.games(data.RAW / "2026-10-29")
    p = RegionElo(Params(k=12, k_league=32, side=30, regress=.75)).run(g)
    # SHA256 captured before implementing either opt-in extension.
    assert hashlib.sha256(p.tobytes()).hexdigest() == (
        "6be6d77e9d579c0f8b7ab172ba544cb5778fede6c8f386850596fabfa7256ace")


@pytest.mark.parametrize("player_share", [0., .5])
@pytest.mark.parametrize("index", [0, 2, 4])
def test_margin_cannot_change_predictions_through_its_own_game(index, player_share):
    g = games()
    original = g.copy(deep=True)
    params = Params(mov_weight=.5, mov_scale=1500, player_share=player_share)
    p = RegionElo(params).run(g)
    altered = g.copy()
    altered.loc[index, "golddiffat15_b"] = -1e8
    changed = RegionElo(params).run(altered)
    np.testing.assert_array_equal(p[:index + 1], changed[:index + 1])
    np.testing.assert_array_equal(p[:index + 1], RegionElo(params).run(g.iloc[:index + 1]))
    assert np.any(p[index + 1:] != changed[index + 1:])
    pd.testing.assert_frame_equal(g, original)


def test_blended_target_has_bounded_step_and_only_international_league_updates():
    g = games().iloc[:3].copy()
    g.loc[0, "golddiffat15_b"] = 1500 * np.log(3)  # sigmoid = .75
    params = Params(k=20, k_league=10, side=0, mov_weight=.4, mov_scale=1500)
    model = RegionElo(params)
    p = model.run(g.iloc[:1])
    assert p[0] == .5
    assert model.team["A"] == pytest.approx(20 * (.6 + .4 * .75 - .5))
    assert model.team["B"] == -model.team["A"]
    assert not model.league
    model = RegionElo(params)
    p = model.run(g)
    target = .6 + .4 / (1 + np.exp(-g.golddiffat15_b.iloc[2] / 1500))
    assert model.league["LCK"] == pytest.approx(10 * (target - p[2]))
    assert model.league["LPL"] == -model.league["LCK"]


@pytest.mark.parametrize("missing", [None, np.nan, np.inf, -np.inf, "bad"])
def test_missing_margin_uses_binary_result(missing):
    g = games()
    g["golddiffat15_b"] = missing
    baseline = RegionElo().run(g)
    np.testing.assert_array_equal(RegionElo(Params(mov_weight=.5)).run(g), baseline)
    np.testing.assert_array_equal(
        RegionElo(Params(mov_weight=.5)).run(g.drop(columns="golddiffat15_b")), baseline)


def test_player_offsets_transfer_to_new_team_and_region():
    g = games().iloc[:2].copy()
    # All five A starters move from LCK to a previously unseen LPL team.
    g.loc[1, ["team_id_b", "team_id_r"]] = ["E", "F"]
    g.at[1, "players_b"] = g.players_b.iloc[0]
    g.at[1, "players_r"] = tuple(f"rookie{i}" for i in range(5))
    params = Params(k=20, side=0, player_share=.5)
    model = RegionElo(params)
    p = model.run(g)
    assert p[0] == .5  # every unseen player starts at zero
    # Game 1 gives A a team offset of 5 and every A player an offset of 5.
    assert p[1] == pytest.approx(1 / (1 + np.exp(-5 / 400 * np.log(10))))
    assert model.team_league["A"] == "LCK"
    assert model.team_league["E"] == "LPL"
    assert model.team["A"] == 5
    assert not model.league
    expected_player = 5 + .5 * 20 * (g.y.iloc[1] - p[1])
    assert model.strength("E") == pytest.approx(model.team["E"] + expected_player)


def test_player_regression_applies_once_in_new_year_and_survives_transfer():
    g = games().iloc[[0, 4, 5]].copy().reset_index(drop=True)
    g.loc[1, ["team_id_b", "team_id_r", "league"]] = ["E", "F", "LPL"]
    g.at[1, "players_b"] = g.players_b.iloc[0]
    g.at[1, "players_r"] = tuple(f"rookie{i}" for i in range(5))
    g.loc[2, ["team_id_b", "team_id_r", "league"]] = ["E", "F", "LPL"]
    g.at[2, "players_b"] = g.players_b.iloc[1]
    g.at[2, "players_r"] = g.players_r.iloc[1]
    # All A players received 5 points in 2023, then keep 25% in 2024.
    model = RegionElo(Params(k=20, side=0, regress=.75, player_share=.5))
    p = model.run(g.iloc[:2])
    assert p[1] == pytest.approx(1 / (1 + np.exp(-1.25 / 400 * np.log(10))))
    assert all(model.player_year[f"A{i}"] == 2024 for i in range(5))
    next_p = model.p_blue("E", "F", calibrated=False)
    replay = RegionElo(model.params).run(g)
    assert replay[2] == next_p  # no second regression within 2024


def test_stable_roster_preserves_total_team_step():
    g = pd.concat([games().iloc[:1]] * 20, ignore_index=True)
    g["y"] = np.arange(len(g)) % 2
    params = Params(side=0, mov_weight=.25)
    base, players = RegionElo(params), RegionElo(replace(params, player_share=.5))
    np.testing.assert_allclose(base.run(g), players.run(g), atol=1e-15, rtol=0)
    assert players.strength("A") == pytest.approx(base.strength("A"), abs=1e-12)


def test_unknown_starting_five_uses_team_only_update():
    g = games().drop(columns=["players_b", "players_r"])
    base, players = RegionElo(), RegionElo(Params(player_share=.75))
    np.testing.assert_array_equal(base.run(g), players.run(g))
    assert players.team == base.team
    assert not players.player_offset


def test_tuning_physically_excludes_future_games(monkeypatch):
    g = games()
    mask = g.year.to_numpy() == 2024
    grid = {"k": [12, 16], "mov_weight": [0, .5], "player_share": [0, .5]}
    original_run = RegionElo.run

    def spy(self, rows):
        assert rows.year.max() <= 2024
        return original_run(self, rows)

    monkeypatch.setattr(RegionElo, "run", spy)
    params, table = tune(g, mask, grid)
    altered = g.copy()
    altered.loc[7, ["team_id_b", "league", "y", "golddiffat15_b"]] = ["new", "new", 0, -1e9]
    altered.at[7, "players_b"] = tuple(f"future{i}" for i in range(5))
    params2, table2 = tune(altered, mask, grid)
    assert params == params2
    pd.testing.assert_frame_equal(table, table2)


@pytest.mark.parametrize("params,grid,expected", [
    (Params(), None, False), (Params(player_share=.5), None, True),
    (None, {"player_share": [0, .5]}, True),
])
def test_fit_model_loads_lineups_only_when_needed(monkeypatch, params, grid, expected):
    class StopAfterLoading(Exception):
        pass

    def fake_games(snap, lineups=False):
        assert lineups == expected
        raise StopAfterLoading

    monkeypatch.setattr(data, "games", fake_games)
    with pytest.raises(StopAfterLoading):
        cli.fit_model(data.RAW / "unused", params=params, tuning_grid=grid)


def test_paired_bootstrap_and_adoption_require_all_three_conditions():
    y = np.array([0, 1] * 20)
    before = np.full(len(y), .5)
    after = np.where(y, .6, .4)
    metric = paired_bootstrap(y, before, after, draws=500)
    assert metric["gain_ci95"][0] > 0
    assert metric["gain"] == pytest.approx(np.log(1.2))
    assert adoption({"games_intl": metric, "series_intl": metric})
    assert not adoption({"games_intl": {**metric, "gain_ci95": [-.001, .1]}, "series_intl": metric})
    assert not adoption({"games_intl": metric, "series_intl": {**metric, "gain": -.001}})
    identical = paired_bootstrap(y, before, before, draws=500)
    assert identical["gain"] == 0 and identical["gain_ci95"] == [0, 0]
    assert not adoption({"games_intl": identical, "series_intl": metric})
