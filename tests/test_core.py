import numpy as np
import pytest

from lolworlds.draft.sequence import ORDER, best_role_assignment
from lolworlds.ratings import RegionElo
from lolworlds.series import p_series
from lolworlds.tournament import SeriesResult, Simulator, Team


def test_series_prob():
    assert p_series(0.5, 5) == pytest.approx(0.5)
    assert p_series(0.6, 3) == pytest.approx(0.6**2 + 2 * 0.6**2 * 0.4)
    assert p_series(0.6, 5) > p_series(0.6, 3) > p_series(0.6, 1)


def test_draft_order():
    for team in "FS":
        assert sum(1 for a, k, _ in ORDER if a == team and k == "ban") == 5
        assert [s for a, k, s in ORDER if a == team and k == "pick"] == [1, 2, 3, 4, 5]
    assert ORDER[6] == ("F", "pick", 1) and ORDER[-1] == ("S", "pick", 5)


def test_role_assignment_respects_role_prior():
    rp = np.full((3, 5), 0.01)
    rp[0, 1], rp[1, 1], rp[1, 2], rp[2, 4] = 0.9, 0.5, 0.45, 0.9  # champ 1 flexes jng/mid
    assert best_role_assignment([0, 1, 2], rp) == {0: 1, 1: 2, 2: 4}


def test_swiss_produces_valid_bracket():
    names = [f"T{i}" for i in range(16)]
    teams = [Team(n, n, f"R{i % 4}") for i, n in enumerate(names)]
    sim = Simulator(RegionElo(), teams, team_sd=50, league_sd=50, seed=1)
    res = sim.run([], n=300)
    assert res.knockouts.sum() == pytest.approx(8)
    assert res.champion.sum() == pytest.approx(1)
    assert res["swiss_3-0"].sum() == pytest.approx(2)


def test_swiss_respects_played_results():
    names = [f"T{i}" for i in range(16)]
    teams = [Team(n, n, f"R{i % 4}") for i, n in enumerate(names)]
    # a full round 1 where every even-numbered team wins (regions differ: i % 4)
    played = [SeriesResult(f"T{i}", f"T{i + 1}", 1, 0) for i in range(0, 16, 2)]
    res = Simulator(RegionElo(), teams, 50, 50, seed=2).run(played, n=300)
    losers = [f"T{i}" for i in range(1, 16, 2)]
    assert res.loc[losers, "swiss_3-0"].sum() == 0
    assert res["swiss_3-0"].sum() == pytest.approx(2)


def test_series_state_matches_closed_form_and_edges():
    from lolworlds.series import p_series_state
    assert p_series_state(0.6, 0, 0, 5) == pytest.approx(p_series(0.6, 5))
    assert p_series_state(0.6, 0, 0, 3) == pytest.approx(p_series(0.6, 3))
    assert p_series_state(0.5, 2, 0, 5) == pytest.approx(0.875)  # needs 1 of the next 3
    assert p_series_state(0.3, 3, 1, 5) == 1.0 and p_series_state(0.9, 0, 2, 3) == 0.0
    # a won current game moves the series exactly to the (a+1) state
    assert p_series_state(0.55, 1, 1, 5, p_current=1.0) == pytest.approx(p_series_state(0.55, 2, 1, 5))


def test_fetch_first_snapshot_in_fresh_clone(tmp_path, monkeypatch):
    """Regression: with an empty data/raw the identical-snapshot check must not crash."""
    from lolworlds import data
    monkeypatch.setattr(data, "RAW", tmp_path / "raw")
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "_download", lambda url, dest: dest.write_bytes(url.encode()))
    snap = data.fetch(years=[2026])
    assert snap.exists() and not snap.name.startswith(".")
    assert data.fetch(years=[2026]) == snap  # identical re-fetch keeps the existing snapshot
