from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lolworlds import backtest_tournament as bt, cli
from lolworlds.ratings import Params, RegionElo
from lolworlds.tournament import Simulator


@pytest.fixture
def source_tables():
    """A complete artificial tournament, independent of files in data/."""
    names = [f"Team {i:02}" for i in range(16)]
    records = {t: [0, 0] for t in names}
    rows = []
    tournament = "2023 Season World Championship/Main Event"

    def add(stage, day, a, b, bo):
        row = dict(match_id=f"{stage}_{len(rows)}", tournament=tournament, tab=stage,
                   datetime_utc=f"2023-10-{day:02} 12:00:00", team1=a, team2=b,
                   team1_score=str(bo // 2 + 1), team2_score="0", winner="1", best_of=str(bo))
        rows.append(row)
        return row

    for rnd in range(1, 6):
        groups = defaultdict(list)
        for t, rec in records.items():
            if max(rec) < 3:
                groups[tuple(rec)].append(t)
        for rec, group in sorted(groups.items()):
            for a, b in zip(group[::2], group[1::2]):
                add(f"Round {rnd}", rnd + 10, a, b, 3 if 2 in rec else 1)
                records[a][0] += 1
                records[b][1] += 1
    by_losses = {loss: [t for t, r in records.items() if r == [3, loss]] for loss in range(3)}
    z, o, t = (by_losses[i] for i in range(3))
    pairs = [(z[0], t[0]), (o[0], o[1]), (z[1], t[1]), (t[2], o[2])]
    # QF dates intentionally interleave the halves: chronological order is wrong.
    qfs = [add("Quarterfinals", day, a, b, 5) for day, (a, b) in zip((18, 20, 19, 21), pairs)]
    sf1 = add("Semifinals", 23, qfs[0]["team1"], qfs[1]["team1"], 5)
    sf2 = add("Semifinals", 24, qfs[2]["team1"], qfs[3]["team1"], 5)
    add("Finals", 27, sf1["team1"], sf2["team1"], 5)
    games, pg = [], []
    for region in range(4):
        pool = [i for i in range(16) if i % 4 == region]
        for a, b in zip(pool[::2], pool[1::2]):
            game_id = f"riot_{a}"
            games.append(dict(game_id=game_id, date=pd.Timestamp("2023-06-01"), year=2023,
                              league=f"Region {region}", team_id_b=f"id_{a}", team_id_r=f"id_{b}",
                              team_name_b=f"Different ChainCC name {a}",
                              team_name_r=f"Different ChainCC name {b}", y=1, cross_league=False))
            pg.append(dict(riot_game_id=game_id, datetime_utc="2023-06-01",
                           team_blue=names[a], team_red=names[b]))
    return pd.DataFrame(games), pd.DataFrame(rows), pd.DataFrame(pg)


@pytest.fixture
def event(source_tables):
    return bt.reconstruct_tournament(*source_tables, 2023)


def test_reconstruction_and_bracket_topology(event):
    assert len(event.teams) == 16
    assert len(event.swiss) == 33
    assert Counter(map(tuple, event.records.values())) == {
        (3, 0): 2, (3, 1): 3, (3, 2): 3, (0, 3): 2, (1, 3): 3, (2, 3): 3}
    assert Counter(event.placements.values()) == {0: 8, 1: 4, 2: 2, 3: 1, 4: 1}
    assert [s.start.day for s in event.quarterfinals] == [18, 20, 19, 21]
    for i, sf in enumerate(event.semifinals):
        assert {q.winner for q in event.quarterfinals[2*i:2*i+2]} == {sf.a, sf.b}
    assert all(t.team_id == f"id_{int(t.name[-2:])}" for t in event.teams)
    assert all(t.region == f"Region {int(t.name[-2:]) % 4}" for t in event.teams)
    checks = bt.seeding_checks(event)
    assert all(checks[k] for k in ("three_zero_opposite_halves", "three_zero_vs_three_two",
                                   "remaining_three_two_vs_three_one", "three_one_vs_three_one"))


def test_seeding_checks_can_detect_different_draw(event):
    # Moving QF2 and QF3 puts the 3-0 teams into the same half.
    event.quarterfinals[1], event.quarterfinals[2] = event.quarterfinals[2], event.quarterfinals[1]
    assert not bt.seeding_checks(event)["three_zero_opposite_halves"]
    assert bt.seeding_checks(event)["three_zero_vs_three_two"]


@pytest.mark.parametrize("problem", ["missing_team", "missing_series", "duplicate_team", "bad_bo", "bad_record"])
def test_swiss_reconstruction_rejects_corruption(event, problem):
    teams, series = list(event.teams), list(event.swiss)
    if problem == "missing_team":
        teams.pop()
    elif problem == "missing_series":
        series.pop()
    elif problem == "duplicate_team":
        series[1] = replace(series[1], a=series[0].a)
    elif problem == "bad_bo":
        series[0] = replace(series[0], best_of=3)
    else:
        # Reverse a round-one outcome without changing the later pairings.
        series[0] = replace(series[0], a_wins=0, b_wins=1)
    with pytest.raises(ValueError):
        bt.validate_swiss(teams, series)


@pytest.mark.parametrize("problem", ["missing_qf", "duplicate_match", "wrong_winner", "wrong_sf", "bad_score"])
def test_reconstruction_rejects_incomplete_or_inconsistent_results(source_tables, problem):
    games, matches, pg = source_tables
    if problem == "missing_qf":
        matches = matches.drop(matches[matches.tab == "Quarterfinals"].index[0])
    elif problem == "duplicate_match":
        matches.loc[1, "match_id"] = matches.loc[0, "match_id"]
    elif problem == "wrong_winner":
        matches.loc[0, "winner"] = "2"
    elif problem == "wrong_sf":
        matches.loc[matches.tab == "Semifinals", "team1"] = "Team 15"
    else:
        matches.loc[0, "team1_score"] = "2"
    with pytest.raises(ValueError):
        bt.reconstruct_tournament(games, matches, pg, 2023)


def test_mapping_ignores_post_cutoff_evidence_and_rejects_ambiguity(source_tables):
    games, matches, pg = source_tables
    extra = games.iloc[[0]].copy()
    extra["game_id"] = "future_mapping"
    extra["date"] = pd.Timestamp("2023-10-11 12:00:00")  # exactly at the cutoff
    extra["team_id_b"] = "wrong_id"
    source = pg.iloc[[0]].copy()
    source["riot_game_id"] = "future_mapping"
    source["datetime_utc"] = "2023-10-11 12:00:00"
    mapped = bt.reconstruct_tournament(pd.concat([games, extra]), matches, pd.concat([pg, source]), 2023)
    assert mapped.teams[0].team_id == "id_0"
    extra["date"] = pd.Timestamp("2023-09-01")
    source["datetime_utc"] = "2023-09-01"
    with pytest.raises(ValueError, match="ambiguous or missing ID"):
        bt.reconstruct_tournament(pd.concat([games, extra]), matches, pd.concat([pg, source]), 2023)


@pytest.fixture
def fitting_games():
    rows = []

    def add(date, league, blue, red, outcome, game_id):
        rows.append(dict(game_id=game_id, date=pd.Timestamp(date), year=pd.Timestamp(date).year,
                         league=league, team_id_b=blue, team_id_r=red, team_name_b=blue,
                         team_name_r=red, y=outcome, cross_league=False))

    for year in (2021, 2022, 2023):
        add(f"{year}-01-01", "LCK", "A", "C", 1, f"{year}_dom_a")
        add(f"{year}-01-02", "LPL", "B", "D", 0, f"{year}_dom_b")
        # Complete international Bo3, including both game outcomes.
        results = (0, 1, 1) if year == 2022 else (1, 0, 1)
        for i, result in enumerate(results):
            add(f"{year}-05-01 {12+i}:00:00", "MSI", "A", "B", result, f"{year}_intl_{i}")
        for i in range(2):
            add(f"{year}-05-03 {12+i}:00:00", "MSI", "A", "B", 1, f"{year}_intl_{i+3}")
    cutoff = pd.Timestamp("2023-10-11 12:00:00")
    add(cutoff - pd.Timedelta(seconds=1), "LCK", "A", "C", 0, "just_before")
    # A future domestic majority would change A/B's home leagues if derived before filtering.
    for i in range(8):
        add(cutoff + pd.Timedelta(seconds=i), "LEC", "A", "B", 1, f"future_{i}")
    return pd.DataFrame(rows), cutoff


@pytest.mark.parametrize("plain", [False, True])
def test_no_on_or_after_cutoff_game_reaches_any_fitting_step(fitting_games, monkeypatch, plain):
    g, cutoff = fitting_games
    allowed = set(g.loc[g.date < cutoff, "game_id"])
    validation_ids = {f"{year}_intl_{i}" for year in (2021, 2022) for i in range(5)}
    called = Counter()
    actual_run = RegionElo.run
    actual_series = cli._intl_series

    def spy_run(self, history):
        assert (history.date < cutoff).all()
        assert set(history.game_id) == allowed
        called["ratings"] += 1
        return actual_run(self, history)

    def spy_tune(history, val_mask, grid):
        assert (history.date < cutoff).all()
        assert set(history.game_id) == allowed
        assert set(history.loc[val_mask, "game_id"]) == validation_ids
        assert (grid["k_league"] == [0]) == plain
        called["tuning"] += 1
        params = Params(k_league=grid["k_league"][0])
        # Exercise the same rating path that the actual grid search uses.
        RegionElo(params).run(history)
        return params, pd.DataFrame([{**vars(params), "logloss": 0.5}])

    def spy_calibration(self, raw, y):
        assert len(raw) == len(y) == len(validation_ids)
        assert list(y) == [1, 0, 1, 1, 1, 0, 1, 1, 1, 1]
        called["calibration"] += 1
        self.calib = (0, 1)

    def spy_series(history, raw, side):
        assert (history.date < cutoff).all()
        assert set(history.game_id) == validation_ids
        called["series"] += 1
        return actual_series(history, raw, side)

    monkeypatch.setattr(bt, "tune", spy_tune)
    monkeypatch.setattr(RegionElo, "run", spy_run)
    monkeypatch.setattr(RegionElo, "fit_calibration", spy_calibration)
    monkeypatch.setattr(cli, "_intl_series", spy_series)
    model, audit = bt.fit_before_cutoff(g, cutoff, plain=plain)
    assert called == {"ratings": 2, "tuning": 1, "calibration": 1, "series": 1}
    assert model.team_league["A"] == "LCK" and model.team_league["B"] == "LPL"
    assert audit["n_on_or_after_cutoff_used"] == 0
    assert audit["validation_years"] == [2021, 2022]
    assert pd.Timestamp(audit["latest_game_tuning_and_ratings_utc"]) == cutoff - pd.Timedelta(seconds=1)


def test_future_results_cannot_change_fitted_model(fitting_games, monkeypatch):
    g, cutoff = fitting_games
    original_tune = bt.tune

    def small_grid(history, mask, grid):
        return original_tune(history, mask, grid={key: values[:1] for key, values in grid.items()})

    monkeypatch.setattr(bt, "tune", small_grid)
    model1, audit1 = bt.fit_before_cutoff(g, cutoff)
    altered = g.copy()
    future = altered.date >= cutoff
    altered.loc[future, "y"] = 1 - altered.loc[future, "y"]
    altered.loc[future, "team_id_b"] = "unseen_future_team"
    altered.loc[future, "league"] = "FUTURE_LEAGUE"
    model2, audit2 = bt.fit_before_cutoff(altered, cutoff.tz_localize("UTC"))
    assert model1 == model2
    assert audit1 == audit2


def test_uniform_metrics_and_rps(event):
    actual = [event.placements[t.name] for t in event.teams]
    p = bt.uniform_probabilities(event, "pre_swiss")
    dist = bt.placement_probabilities(p)
    assert dist[0] == pytest.approx([0.5, 0.25, 0.125, 0.0625, 0.0625])
    assert dist.sum(axis=1) == pytest.approx(np.ones(16))
    metrics = bt.score_probabilities(p, actual)
    for stage, q in zip(bt.STAGES, (0.5, 0.25, 0.125, 0.0625)):
        assert metrics["stages"][stage]["log_loss"] == pytest.approx(-q*np.log(q)-(1-q)*np.log(1-q))
        assert metrics["stages"][stage]["brier"] == pytest.approx(q * (1-q))
    assert metrics["rps"] == pytest.approx((0.25+0.1875+0.109375+0.05859375)/4)
    known = bt.uniform_probabilities(event, "pre_knockout")
    ko = bt.score_probabilities(known, actual)
    assert ko["stages"]["knockouts"] == {"log_loss": 0, "brier": 0}
    assert ko["stages"]["semis"]["brier"] == pytest.approx(0.125)
    assert known.loc[[t for t, c in event.placements.items() if c == 0]].to_numpy().sum() == 0
    perfect = np.array(actual)[:, None] >= np.arange(1, 5)
    assert bt.score_probabilities(perfect, actual)["rps"] == 0


def test_simulator_conditions_on_known_swiss_and_draw(event):
    probs = Simulator(RegionElo(), event.teams, 0, 0, seed=42).run(
        [s.result() for s in event.swiss], n=100, knockout_draw=event.knockout_draw)
    assert probs[list(bt.STAGES)].sum().to_numpy() == pytest.approx([8, 4, 2, 1])
    for name, rec in event.records.items():
        assert probs.loc[name, "knockouts"] == (rec[0] == 3)
    for qf in event.quarterfinals:
        assert probs.loc[[qf.a, qf.b], "semis"].sum() == pytest.approx(1)


def test_minimum_simulation_count_enforced():
    with pytest.raises(ValueError, match="at least 20000"):
        bt.run_backtest(None, n=19999)
