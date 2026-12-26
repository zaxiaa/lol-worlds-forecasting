"""Format replay, cutoff isolation, bracket conservation and event-held-out tuning."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lolworlds import backtest_events as be, backtest_tournament as bt, data, tournament_scale as ts
from lolworlds.ratings import Params, RegionElo
from lolworlds.tournament import BracketMatch, DoubleEliminationBracket, Team


@pytest.fixture(scope="module")
def matches():
    path = data.RAW / "2026-10-29" / "gptilt" / "matches.parquet"
    if not path.exists():
        pytest.skip("Offline snapshot unavailable")
    return pd.read_parquet(path)


@pytest.fixture
def format_only(monkeypatch):
    # Real format data; synthetic identity evidence deliberately cannot mask
    # the separate production rule requiring strictly pre-event Riot IDs.
    def identities(names, g, pg, cutoff, year):
        teams = [Team(name, name, name) for name in sorted(names)]
        return teams, {name: {"mapping_latest_game_utc": (cutoff-pd.Timedelta(days=1)).isoformat()}
                       for name in names}
    monkeypatch.setattr(bt, "resolve_teams", identities)


@pytest.mark.parametrize("kind,year,title", list(be.event_specs(be.EVENTS)))
def test_every_format_replays_consistent_records_and_one_champion(matches, format_only, kind, year, title):
    if (kind, year) == ("first_stand", 2025):
        with pytest.raises(ValueError, match="no tiebreak rule"):
            be.reconstruct_event(None, matches, None, kind, year)
        return
    event = be.reconstruct_event(None, matches, None, kind, year)
    names = {t.name for t in event.teams}
    assert set(event.placements) == names
    assert Counter(event.placements.values())[4] == 1
    if event.worlds is not None:
        assert sum(sum(r) for r in event.records.values()) == 66  # Swiss records
    else:
        assert sum(sum(r) for r in event.records.values()) == 2*len(event.series)
        for name, record in event.records.items():
            assert record == [sum(s.winner == name for s in event.series),
                              sum(s.loser == name for s in event.series)]
    for model in (None, RegionElo()):
        for cp in be.CHECKPOINTS:
            p = be.simulate(event, model, {"team_sd": 30, "league_sd": 25}, cp, n=128, seed=8)
            assert p.shape == (len(names), 4)
            assert (np.diff(p, axis=1) <= 0).all()
            assert p.sum(axis=0) == pytest.approx([4 if kind == "first_stand" else 8, 4, 2, 1])
            assert bt.placement_probabilities(p).sum(axis=1) == pytest.approx(np.ones(len(names)))
            if cp == "pre_knockout":
                assert np.array_equal(p[:, 0], [int(event.placements[t.name] >= 1) for t in event.teams])
    if kind != "worlds":
        # Check analytic uniform access probabilities, including MSI's byes,
        # against independently sampled matches through the actual DAG.
        sampled = be.simulate(event, RegionElo(), {"team_sd": 0, "league_sd": 0},
                              "pre_event", n=10000, seed=91)
        assert sampled == pytest.approx(be.uniform_probabilities(event, "pre_event"), abs=.025)


@pytest.mark.parametrize("kind,year", [("msi", 2023), ("msi", 2026), ("first_stand", 2026), ("ewc", 2026)])
def test_missing_or_corrupt_qualifying_result_fails_loudly(matches, format_only, kind, year):
    title = next(title for k, y, title in be.event_specs((kind,)) if y == year)
    rows = matches[matches.tournament == title]
    missing = matches.drop(rows.index[0])
    with pytest.raises(ValueError):
        be.reconstruct_event(None, missing, None, kind, year)
    corrupted = matches.copy()
    corrupted.loc[rows.index[0], "best_of"] = "7"
    with pytest.raises(ValueError, match="Invalid"):
        be.reconstruct_event(None, corrupted, None, kind, year)


def toy_bracket():
    t = lambda name: ("team", name)
    w = lambda name: ("winner", name)
    l = lambda name: ("loser", name)
    return DoubleEliminationBracket(list("ABCD"), [
        BracketMatch("u1", t("A"), t("B"), 1),
        BracketMatch("u2", t("C"), t("D"), 1),
        BracketMatch("upper_final", w("u1"), w("u2"), 1),
        BracketMatch("lower1", l("u1"), l("u2"), 1),
        BracketMatch("lower_final", w("lower1"), l("upper_final"), 1),
        BracketMatch("grand_final", w("upper_final"), w("lower_final"), 1)])


def test_double_elimination_fair_bracket_probability_mass():
    bracket = toy_bracket()
    n = 100000
    slots = bracket.play(np.full((n, 4, 4), .5), np.random.default_rng(17))
    # Symmetry: each team has title, runner-up, third, fourth probabilities 1/4.
    exits = [("winner", "grand_final"), ("loser", "grand_final"),
             ("loser", "lower_final"), ("loser", "lower1")]
    placements = np.stack([slots[s] for s in exits], axis=1)
    assert np.all(np.sort(placements, axis=1) == np.arange(4))
    for slot in exits:
        assert np.bincount(slots[slot], minlength=4)/n == pytest.approx(np.full(4, .25), abs=.006)
    # A team only exits the lower bracket on its second loss; the grand final
    # has no reset, so its upper finalist may finish with one loss.
    losses = np.zeros((n, 4), dtype=int)
    for match in bracket.matches:
        losses[np.arange(n), slots["loser", match.name]] += 1
    assert (losses.max(axis=1) == 2).all()
    assert (losses[np.arange(n), slots["winner", "grand_final"]] <= 1).all()


def test_double_elimination_deterministic_strength_and_conditioning():
    bracket = toy_bracket()
    p = np.tile((np.arange(4)[:, None] < np.arange(4)[None, :]).astype(float), (32, 1, 1))
    slots = bracket.play(p, np.random.default_rng(3))
    assert (slots["winner", "grand_final"] == 0).all()
    assert (slots["loser", "grand_final"] == 1).all()
    conditioned = bracket.play(p, np.random.default_rng(3), fixed={"u1": "B"})
    assert (conditioned["winner", "u1"] == 1).all()
    assert (conditioned["winner", "grand_final"] == 0).all()  # A returns through lower bracket


@pytest.mark.parametrize("slots", [(("winner", "future"), ("team", "B")),
                                    (("team", "A"), ("team", "A"))])
def test_double_elimination_rejects_invalid_feeders(slots):
    with pytest.raises(ValueError, match="feeder"):
        DoubleEliminationBracket(list("AB"), [BracketMatch("m", *slots, 3)])


@pytest.mark.parametrize("kind,year,title", list(be.event_specs(be.EVENTS)))
@pytest.mark.parametrize("plain", [False, True])
def test_no_game_at_or_after_any_event_cutoff_reaches_fitting(matches, monkeypatch, kind, year, title, plain):
    cutoff = bt._utc(matches.loc[matches.tournament == title, "datetime_utc"].min())
    rows = []
    for y in range(year-2, year+1):
        for i, (league, a, b, result) in enumerate([
                ("LCK", "A", "C", 1), ("LPL", "B", "D", 0),
                ("MSI", "A", "B", 1), ("MSI", "A", "B", 0), ("MSI", "A", "B", 1)]):
            date = f"{y}-01-03 {10+i}:00:00" if i >= 2 else f"{y}-01-0{i+1}"
            rows.append(dict(game_id=f"{y}_{i}", date=pd.Timestamp(date),
                             league=league, team_id_b=a, team_id_r=b,
                             team_name_b=a, team_name_r=b, y=result))
    for i in (-1, 0, 1):
        rows.append(dict(game_id=f"edge{i}", date=cutoff+pd.Timedelta(seconds=i), league="LCK",
                         team_id_b="A", team_id_r="C", team_name_b="A", team_name_r="C", y=1))
    g = pd.DataFrame(rows)
    allowed = set(g.loc[g.date < cutoff, "game_id"])
    actual_run = RegionElo.run
    calls = Counter()

    def tune(history, val, grid):
        assert set(history.game_id) == allowed
        assert (history.date < cutoff).all()
        assert (history.loc[val, "year"] < year).all()
        assert grid["k_league"] == ([0] if plain else [16, 32, 48, 64])
        calls["tune"] += 1
        return Params(k_league=0 if plain else 16), pd.DataFrame([{"logloss": .6}])

    def run(self, history):
        assert set(history.game_id) == allowed
        assert (history.date < cutoff).all()
        calls["run"] += 1
        return actual_run(self, history)

    monkeypatch.setattr(bt, "tune", tune)
    monkeypatch.setattr(RegionElo, "run", run)
    with np.errstate(over="ignore"):  # Tiny synthetic calibration can saturate sigmoid.
        _, audit = bt.fit_before_cutoff(g, cutoff, plain=plain)
    assert calls == {"tune": 1, "run": 1}
    assert audit["n_on_or_after_cutoff_used"] == 0
    for key in ("latest_game_tuning_and_ratings_utc", "latest_calibration_game_utc", "latest_validation_series_utc"):
        assert pd.Timestamp(audit[key]) < cutoff


def test_event_selection_excludes_both_checkpoints_of_held_out_event():
    scores = {name: {scale: {cp: {"n_teams": count, "rps": value}
                            for cp in be.CHECKPOINTS}
                     for scale, value in ((1., .1+i*.02), (2., .2-i*.04))}
              for i, (name, count) in enumerate((("msi_2023", 13), ("ewc_2024", 8), ("worlds_2025", 16)))}
    folds = ts.select_loeo(scores)
    for held_out in scores:
        changed = deepcopy(scores)
        for scale in changed[held_out].values():
            for row in scale.values():
                row["rps"] = 1000
                row["n_teams"] = 999
        assert ts.select_loeo(changed)[held_out] == folds[held_out]
        assert held_out not in folds[held_out]["training_events"]


def test_events_option_defaults_to_original_worlds_path(monkeypatch):
    assert be.parse_events("worlds") == ("worlds",)
    assert be.parse_events("ewc,msi") == ("msi", "ewc")
    for bad in ("", "worlds,worlds", "unknown", "worlds,"):
        with pytest.raises(ValueError):
            be.parse_events(bad)
    called = []
    monkeypatch.setattr(be, "run_backtest", lambda *a, **k: called.append(k) or {"schema_version": 2})
    assert bt.run_backtest(Path("unused"), events="msi")["schema_version"] == 2
    assert called[0]["events"] == ("msi",)


def test_fit_cache_reuses_only_identical_pre_cutoff_inputs(monkeypatch):
    workspace_cache = data.ROOT / ".tournament_cache" / "in-memory-test"
    contents = {}
    original_exists, original_read, original_write, original_mkdir = (
        Path.exists, Path.read_bytes, Path.write_bytes, Path.mkdir)
    monkeypatch.setattr(Path, "exists", lambda p: p in contents if p.parent == workspace_cache else original_exists(p))
    monkeypatch.setattr(Path, "read_bytes", lambda p: contents[p] if p.parent == workspace_cache else original_read(p))
    monkeypatch.setattr(Path, "write_bytes", lambda p, b: contents.__setitem__(p, b)
                        if p.parent == workspace_cache else original_write(p, b))
    monkeypatch.setattr(Path, "mkdir", lambda p, **kw: None if p == workspace_cache else original_mkdir(p, **kw))
    cutoff = pd.Timestamp("2025-05-01")
    g = pd.DataFrame({"game_id": ["old", "future"], "date": pd.to_datetime(["2025-01-01", "2025-05-01"]),
                      "league": ["LCK", "LCK"], "team_id_b": ["A", "A"], "team_id_r": ["B", "B"],
                      "team_name_b": ["A", "A"], "team_name_r": ["B", "B"], "y": [1, 0]})
    calls = []

    def fit(history, cutoff, *, plain=False):
        calls.append((cutoff, plain))
        return RegionElo(), {"cutoff_utc_exclusive": bt._utc(cutoff).isoformat(), "n_on_or_after_cutoff_used": 0}

    monkeypatch.setattr(bt, "fit_before_cutoff", fit)
    assert be.cached_fit(g, cutoff, cache_dir=workspace_cache)[-1] is False
    altered = g.copy()
    altered.loc[1, "y"] = 1  # A future result cannot affect the key or model.
    assert be.cached_fit(altered, cutoff, cache_dir=workspace_cache)[-1] is True
    assert len(calls) == 1
    assert be.cached_fit(g, cutoff, plain=True, cache_dir=workspace_cache)[-1] is False
    assert be.cached_fit(g, cutoff+pd.Timedelta(seconds=1), cache_dir=workspace_cache)[-1] is False
    assert len(calls) == 3


def test_failed_reconstruction_is_strict_unless_exclusions_are_explicit(monkeypatch):
    monkeypatch.setattr(be.data, "games", lambda _: pd.DataFrame())
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(be, "event_specs", lambda _: iter([
        ("worlds", 2023, "worlds"), ("msi", 2023, "msi")]))

    def reconstruct(g, matches, pg, kind, year, **kwargs):
        if kind == "msi":
            raise ValueError("unsupported format")
        return SimpleNamespace(key="worlds_2023")

    monkeypatch.setattr(be, "reconstruct_event", reconstruct)
    with pytest.raises(ValueError, match="Cannot reconstruct msi_2023"):
        be.load_events(Path("unused"), ("worlds", "msi"))
    with pytest.warns(RuntimeWarning, match="Cannot reconstruct msi_2023"):
        _, events, failures = be.load_events(Path("unused"), ("worlds", "msi"), skip_unreconstructable=True)
    assert [event.key for event in events] == ["worlds_2023"]
    assert failures == [{"event": "msi_2023", "reason": "unsupported format"}]


def test_pooled_metrics_concatenate_teams_exactly():
    events = {}
    probabilities, actual = [], []
    for kind, count in (("worlds", 16), ("msi", 13)):
        p = np.tile([.5, .25, .125, .0625], (count, 1))
        y = np.arange(count) % 5
        probabilities.append(p)
        actual.extend(y)
        teams = [{"actual_category": int(category), "stage_probabilities": dict(zip(be.STAGES, row))}
                 for row, category in zip(p, y)]
        events[kind] = {"reconstruction": {"kind": kind}, "checkpoints": {
            cp: {"uniform": {"teams": teams}} for cp in be.CHECKPOINTS}}
    pooled = be.pooled_scores(events, ("uniform",))
    expected = bt.score_probabilities(np.concatenate(probabilities), actual)
    assert pooled["all"]["pre_event"]["uniform"] == {"n_events": 2, **expected}
    assert pooled["worlds"]["pre_event"]["uniform"]["n_teams"] == 16
    assert pooled["non_worlds"]["pre_event"]["uniform"]["n_teams"] == 13
