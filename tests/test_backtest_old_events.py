from collections import Counter
import pandas as pd
import pytest

from lolworlds import backtest_events as be, backtest_round_robin as rr, data


@pytest.fixture(scope="module")
def matches():
    path = data.RAW/"2026-10-30T0939"/"gptilt"/"matches.parquet"
    if not path.exists():
        pytest.skip("Offline snapshot unavailable")
    return pd.read_parquet(path)


@pytest.mark.parametrize("kind,year", [(k, y) for k in ("worlds", "msi") for y in range(2017, 2023)
                                      if (k, y) != ("msi", 2020)])
def test_old_formats_replay_and_uniform_mass(matches, kind, year):
    event = be.reconstruct_event(None, matches, None, kind, year, resolve_identities=False)
    assert Counter(event.placements.values())[4] == 1
    assert sum(map(sum, event.records.values())) == 2*len(event.series)
    if kind == "worlds":
        assert event.round_robin["play_in"] is not None
        assert len(event.teams) == (22 if year in (2020, 2021) else 24)
    for cp in be.CHECKPOINTS:
        p = rr.simulate(event, None, None, cp, n=3000, seed=71)
        uniform = be.uniform_probabilities(event, cp)
        expected = [8, 4, 2, 1] if kind == "worlds" else [6, 4, 2, 1]
        assert p.sum(axis=0) == pytest.approx(expected)
        assert uniform.sum(axis=0) == pytest.approx(expected)
        assert p == pytest.approx(uniform, abs=.045)


def test_old_events_reject_incomplete_group_and_cancelled_msi(matches):
    title = "2020 Season World Championship/Main Event"
    index = matches.index[(matches.tournament == title) & (matches.tab == "Day 1")][0]
    with pytest.raises(ValueError, match="Incomplete"):
        be.reconstruct_event(None, matches.drop(index), None, "worlds", 2020, resolve_identities=False)
    with pytest.raises(ValueError, match="cancelled"):
        be.reconstruct_event(None, matches, None, "msi", 2020, resolve_identities=False)


def test_default_event_specs_are_unchanged():
    assert [y for _, y, _ in be.event_specs(("worlds",))] == [2023, 2024, 2025]
    assert [y for _, y, _ in be.event_specs(("msi",))] == [2023, 2024, 2025, 2026]
    assert [y for _, y, _ in be.event_specs(("worlds",), since=2017)] == list(range(2017, 2026))
