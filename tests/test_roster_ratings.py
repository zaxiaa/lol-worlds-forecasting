import pathlib
import json
import numpy as np
import pandas as pd
import pytest

from lolworlds import cli, data
from lolworlds.ratings import Params, RegionElo, log_loss, roster_change_fraction, roster_change_stats


def _make_games(rows):
    """Build a canonical game DataFrame from (date, league, tb, tr, y, pb, pr) tuples."""
    g = pd.DataFrame(
        rows,
        columns=["date", "league", "team_id_b", "team_id_r", "y", "players_b", "players_r"],
    )
    g["date"] = pd.to_datetime(g["date"])
    g["year"] = g["date"].dt.year
    g["game_id"] = [f"g_{i}" for i in range(len(g))]
    g["game_number"] = 1
    g["cross_league"] = g["league"].isin(data.INTERNATIONAL)
    return g


def test_default_is_identical_to_current_output():
    assert Params().roster_shrink == 0.0
    r_a1 = ("A1", "A2", "A3", "A4", "A5")
    r_a2 = ("X1", "X2", "X3", "X4", "X5")
    r_b1 = ("B1", "B2", "B3", "B4", "B5")
    r_b2 = ("Y1", "Y2", "Y3", "Y4", "Y5")
    g = _make_games([
        ("2024-01-10", "LCK", "A", "B", 1, r_a1, r_b1),
        ("2024-01-20", "LCK", "A", "B", 0, r_a2, r_b1),
        ("2024-05-10", "MSI", "A", "B", 1, r_a2, r_b2),
        ("2025-01-15", "LCK", "A", "B", 1, r_a1, r_b2),
    ])
    g_no_lineups = g.drop(columns=["players_b", "players_r"])

    m_default = RegionElo(Params(k=12.0, k_league=32.0, side=30.0, regress=0.75))
    m_explicit = RegionElo(Params(k=12.0, k_league=32.0, side=30.0, regress=0.75, roster_shrink=0.0))
    m_no_lu = RegionElo(Params(k=12.0, k_league=32.0, side=30.0, regress=0.75))

    p_default = m_default.run(g)
    p_explicit = m_explicit.run(g)
    p_no_lu = m_no_lu.run(g_no_lineups)

    np.testing.assert_array_equal(p_default, p_explicit)
    np.testing.assert_array_equal(p_default, p_no_lu)
    assert m_default.team == m_no_lu.team
    assert m_default.league == m_no_lu.league


_RAW = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.mark.skipif(not _RAW.exists() or not any(_RAW.iterdir()),
                    reason="needs a local data snapshot (data/ is gitignored; run `lolworlds fetch`)")
def test_default_reproduces_frozen_backtest_bit_for_bit():
    snap = data.latest_snapshot()
    bt_path = data.ROOT / "reports" / f"backtest_{snap.name}.json"
    if not bt_path.exists():
        pytest.skip("frozen backtest report not present")
    ref = json.loads(bt_path.read_text(encoding="utf-8"))
    g = data.games(snap, lineups=True)
    intl, val, test = cli._split(g)

    model = RegionElo(Params(**ref["params"]))
    assert model.params.roster_shrink == 0.0
    p_raw = model.run(g)
    p_no_lu = RegionElo(Params(**ref["params"])).run(g.drop(columns=["players_b", "players_r"]))
    np.testing.assert_array_equal(p_raw, p_no_lu)

    model.fit_calibration(p_raw[intl & val], g.y.values[intl & val])
    a, b = model.calib
    assert a == pytest.approx(ref["calibration"]["a"], abs=1e-12)
    assert b == pytest.approx(ref["calibration"]["b"], abs=1e-12)
    p_cal = 1 / (1 + np.exp(-(a + b * np.log(p_raw / (1 - p_raw)))))
    assert log_loss(g.y.values[intl & test], p_raw[intl & test]) == pytest.approx(
        ref["test_games_intl"]["region_elo"], abs=1e-12
    )
    assert log_loss(g.y.values[intl & test], p_cal[intl & test]) == pytest.approx(
        ref["test_games_intl"]["region_elo_calibrated"], abs=1e-12
    )
    ser = cli._intl_series(g, p_raw, model.params.side)
    st = ser[ser.start.dt.year >= 2025]
    p_ser = cli._series_prob(model, st.d.values, st.best_of.values, ref["extra_sd"])
    assert log_loss(st.y.values, p_ser) == pytest.approx(
        ref["test_series_intl"]["with_extra_noise"], abs=1e-12
    )


def test_full_five_player_change_shrinks_offset_by_roster_shrink():
    r_a1 = ("A1", "A2", "A3", "A4", "A5")
    r_a2 = ("N1", "N2", "N3", "N4", "N5")
    r_b = ("B1", "B2", "B3", "B4", "B5")

    g = _make_games([
        ("2024-01-10", "LCK", "A", "B", 1, r_a1, r_b),
        ("2024-01-17", "LCK", "A", "B", 1, r_a2, r_b),
    ])

    shrink = 0.4
    params = Params(k=24.0, k_league=8.0, side=30.0, regress=0.25, roster_shrink=shrink)

    # Run only game 1 to inspect the post-game-1 offset of team A and team B
    m1 = RegionElo(params)
    p1 = m1.run(g.iloc[:1])
    offset_a_after_g1 = m1.team["A"]
    offset_b_after_g1 = m1.team["B"]
    assert offset_a_after_g1 > 0.0

    # In game 2, team A changes all 5 starters (f = 1.0) while team B changes 0 (f = 0.0).
    # Before game 2 is predicted, team A's offset must shrink to offset_a_after_g1 * (1 - shrink).
    expected_a_pre_g2 = offset_a_after_g1 * (1.0 - shrink)
    expected_b_pre_g2 = offset_b_after_g1
    z_expected = (expected_a_pre_g2 - expected_b_pre_g2 + params.side) / 400 * np.log(10)
    p2_expected = float(1 / (1 + np.exp(-z_expected)))

    m2 = RegionElo(params)
    p_all = m2.run(g)
    assert p_all[0] == pytest.approx(p1[0], abs=1e-15)
    assert p_all[1] == pytest.approx(p2_expected, abs=1e-15)
    assert m2.team["A"] == pytest.approx(expected_a_pre_g2 + params.k * (1.0 - p2_expected), abs=1e-12)


@pytest.mark.parametrize("k_changed", [0, 1, 2, 3, 4, 5])
def test_partial_starter_changes_and_role_swaps(k_changed):
    base = ("P1", "P2", "P3", "P4", "P5")
    updated = tuple(f"NEW{i}" if i < k_changed else base[i] for i in range(5))
    r_b = ("B1", "B2", "B3", "B4", "B5")

    assert roster_change_fraction(base, updated) == pytest.approx(k_changed / 5.0)
    # Role swap of the exact same 5 players has f = 0.0
    assert roster_change_fraction(base, tuple(reversed(base))) == 0.0

    shrink = 0.6
    params = Params(k=20.0, k_league=8.0, side=0.0, regress=0.25, roster_shrink=shrink)
    g = _make_games([
        ("2024-02-01", "LCK", "A", "B", 1, base, r_b),
        ("2024-02-08", "LCK", "A", "B", 0, updated, r_b),
    ])
    m1 = RegionElo(params)
    m1.run(g.iloc[:1])
    expected_pre = m1.team["A"] * (1.0 - shrink * (k_changed / 5.0))
    expected_b = m1.team["B"]
    z = (expected_pre - expected_b) / 400 * np.log(10)
    expected_p2 = float(1 / (1 + np.exp(-z)))

    m2 = RegionElo(params)
    p = m2.run(g)
    assert p[1] == pytest.approx(expected_p2, abs=1e-15)


def test_no_lookahead_altering_later_lineup_does_not_change_earlier_predictions():
    r_a1 = ("A1", "A2", "A3", "A4", "A5")
    r_a2 = ("A1", "A2", "A3", "A4", "SubA")
    r_b1 = ("B1", "B2", "B3", "B4", "B5")
    r_c1 = ("C1", "C2", "C3", "C4", "C5")

    g = _make_games([
        ("2024-01-10", "LCK", "A", "B", 1, r_a1, r_b1),
        ("2024-01-15", "LCK", "A", "B", 0, r_a2, r_b1),
        ("2024-01-20", "LPL", "C", "D", 1, r_c1, ("D1", "D2", "D3", "D4", "D5")),
        ("2024-05-01", "MSI", "A", "C", 1, r_a2, r_c1),
        ("2024-05-02", "MSI", "A", "C", 0, r_a1, r_c1),
    ])

    altered = g.copy()
    # Completely replace lineups and outcomes in games 3 and 4 (indices 3, 4)
    altered.at[3, "players_b"] = ("Z1", "Z2", "Z3", "Z4", "Z5")
    altered.at[3, "players_r"] = ("W1", "W2", "W3", "W4", "W5")
    altered.at[4, "players_b"] = ("Q1", "Q2", "Q3", "Q4", "Q5")
    altered.at[4, "y"] = 1

    for carry in (False, True):
        params = Params(k=12.0, k_league=32.0, side=30.0, regress=0.75, roster_shrink=0.5)
        p_orig = RegionElo(params, player_carry=carry).run(g)
        p_alt = RegionElo(params, player_carry=carry).run(altered)
        p_prefix = RegionElo(params, player_carry=carry).run(g.iloc[:3])

        # Predictions up to index 2 must be identical; even index 3's own outcome cannot affect index 3's prediction
        np.testing.assert_array_equal(p_orig[:3], p_alt[:3])
        np.testing.assert_array_equal(p_orig[:3], p_prefix)

        altered_outcome_only = g.copy()
        altered_outcome_only.at[3, "y"] = 0
        p_out_only = RegionElo(params, player_carry=carry).run(altered_outcome_only)
        np.testing.assert_array_equal(p_orig[:4], p_out_only[:4])


def test_roster_change_stats_counts_and_average_f():
    r1 = ("P1", "P2", "P3", "P4", "P5")
    r2 = ("P1", "P2", "P3", "P4", "Sub1")  # f = 0.2
    r3 = ("N1", "N2", "N3", "N4", "N5")    # f = 1.0
    rb = ("B1", "B2", "B3", "B4", "B5")
    g = _make_games([
        ("2024-01-01", "LCK", "A", "B", 1, r1, rb),
        ("2024-01-02", "LCK", "A", "B", 1, r2, rb),
        ("2024-01-03", "LCK", "A", "B", 1, r3, rb),
    ])
    stats = roster_change_stats(g)
    assert stats["n_games"] == 3
    assert stats["games_with_change"] == 2
    assert stats["team_appearances_with_prior"] == 4
    assert stats["team_appearances_changed"] == 2
    assert stats["mean_f_changed"] == pytest.approx(0.6)
    assert stats["mean_f_all_prior"] == pytest.approx(0.3)


def test_tune_roster_shrink_and_player_carry():
    r_a1 = ("A1", "A2", "A3", "A4", "A5")
    r_b1 = ("B1", "B2", "B3", "B4", "B5")
    # Player A1 transfers to team C in game 3
    r_c1 = ("C1", "C2", "C3", "C4", "C5")
    r_c2 = ("A1", "C2", "C3", "C4", "C5")
    g = _make_games([
        ("2023-01-01", "LCK", "A", "B", 1, r_a1, r_b1),
        ("2023-01-02", "LPL", "C", "D", 0, r_c1, ("D1", "D2", "D3", "D4", "D5")),
        ("2023-05-01", "MSI", "C", "B", 1, r_c2, r_b1),
    ])
    from lolworlds.ratings import tune_roster_shrink
    val_mask = np.array([False, False, True])
    best_p, table = tune_roster_shrink(g, val_mask, shrink_values=[0.0, 0.5, 1.0])
    assert len(table) == 3
    assert best_p.roster_shrink in (0.0, 0.5, 1.0)

    # With player_carry=True, A1 brings positive offset from A into C before game 3
    params = Params(k=24.0, k_league=8.0, side=0.0, regress=0.25, roster_shrink=0.5)
    p_simple = RegionElo(params, player_carry=False).run(g)
    p_carry = RegionElo(params, player_carry=True).run(g)
    assert p_carry[2] > p_simple[2]
