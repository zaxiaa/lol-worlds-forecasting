"""Unit tests for regional play-style metrics, game-level bootstrap, and comeback definitions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lolworlds import data, ingame, region_styles


def _make_game_frames(
    game_id: str,
    league: str,
    blue_win: int,
    minutes: list[int],
    gold_diffs: list[float],
    p_blues: list[float] | None = None,
    b_kills: list[int] | None = None,
    r_kills: list[int] | None = None,
    b_towers: list[int] | None = None,
    r_towers: list[int] | None = None,
    b_dragons: list[int] | None = None,
    r_dragons: list[int] | None = None,
    b_barons: list[int] | None = None,
    r_barons: list[int] | None = None,
) -> pd.DataFrame:
    n = len(minutes)
    df = pd.DataFrame({
        "game_id": [game_id] * n,
        "esports_game_id": [f"esp_{game_id}"] * n,
        "league": [league] * n,
        "blue_win": [blue_win] * n,
        "minute": np.asarray(minutes, dtype=float),
        "gold_diff": np.asarray(gold_diffs, dtype=float),
        "b_kills": np.zeros(n) if b_kills is None else np.asarray(b_kills, dtype=float),
        "r_kills": np.zeros(n) if r_kills is None else np.asarray(r_kills, dtype=float),
        "b_towers": np.zeros(n) if b_towers is None else np.asarray(b_towers, dtype=float),
        "r_towers": np.zeros(n) if r_towers is None else np.asarray(r_towers, dtype=float),
        "b_dragons": np.zeros(n) if b_dragons is None else np.asarray(b_dragons, dtype=float),
        "r_dragons": np.zeros(n) if r_dragons is None else np.asarray(r_dragons, dtype=float),
        "b_barons": np.zeros(n) if b_barons is None else np.asarray(b_barons, dtype=float),
        "r_barons": np.zeros(n) if r_barons is None else np.asarray(r_barons, dtype=float),
    })
    if p_blues is not None:
        df["p_blue"] = np.asarray(p_blues, dtype=float)
    return df


def test_bootstrap_ci_resamples_games_deterministically_and_handles_nans():
    vals = np.array([0.0, 1.0, 1.0, 0.0, 1.0, np.nan, 1.0, 0.0, 1.0, 1.0, 1.0])
    ci1 = region_styles.bootstrap_ci(vals, n_bootstrap=1000, seed=123)
    ci2 = region_styles.bootstrap_ci(vals, n_bootstrap=1000, seed=123)
    assert ci1 == ci2
    assert ci1["n"] == 10
    assert ci1["count"] == 7
    assert ci1["estimate"] == pytest.approx(0.7)
    assert 0.3 <= ci1["ci_low"] < ci1["estimate"] < ci1["ci_high"] <= 1.0

    # Constant values produce exact interval bounds equal to the constant
    const_ci = region_styles.bootstrap_ci([25.0, 25.0, 25.0, 25.0], n_bootstrap=500, seed=7)
    assert const_ci["estimate"] == pytest.approx(25.0)
    assert const_ci["ci_low"] == pytest.approx(25.0)
    assert const_ci["ci_high"] == pytest.approx(25.0)
    assert const_ci["count"] is None

    # Empty / all-NaN input returns None estimates cleanly
    empty_ci = region_styles.bootstrap_ci([np.nan, np.nan], n_bootstrap=500, seed=7)
    assert empty_ci == {"n": 0, "estimate": None, "ci_low": None, "ci_high": None, "count": None}

    with pytest.raises(ValueError, match="at least 100"):
        region_styles.bootstrap_ci([1.0, 0.0], n_bootstrap=50)


def test_game_level_bootstrap_weights_games_equally_regardless_of_frame_count():
    # Game A has 40 frames (long game, swing=0.10/min); Game B has 2 frames (short game, swing=0.00/min).
    # Resampling games (not frames) means the league mean swing is exactly 0.05, not frame-weighted.
    g_long = _make_game_frames(
        "long",
        "lck",
        blue_win=1,
        minutes=list(range(1, 41)),
        gold_diffs=[0.0] * 40,
        p_blues=[0.5 + (0.1 if i % 2 else 0.0) for i in range(40)],
    )
    g_short = _make_game_frames(
        "short",
        "lck",
        blue_win=1,
        minutes=[1, 2],
        gold_diffs=[0.0, 0.0],
        p_blues=[0.5, 0.5],
    )
    frames = pd.concat([g_long, g_short], ignore_index=True)
    gm = region_styles.game_metrics(frames).set_index("game_id")
    assert gm.loc["long", "swing_mean_abs_dp"] == pytest.approx(0.1)
    assert gm.loc["short", "swing_mean_abs_dp"] == pytest.approx(0.0)

    summary = region_styles.summarize_table(
        gm.reset_index(),
        metrics_list=["swing_mean_abs_dp"],
        leagues=("lck",),
        n_bootstrap=500,
        n_permutations=500,
        seed=42,
    )
    lck_swing = summary["metrics"]["swing_mean_abs_dp"]["per_league"]["lck"]
    assert lck_swing["n"] == 2
    assert lck_swing["estimate"] == pytest.approx(0.05)


def test_comeback_definitions_on_synthetic_frames_and_fixed_model():
    # Construct 5 synthetic games testing exact 15m (2k+), 20m (4k+), and model (<25%) comeback boundaries:
    # g1: Blue trails by exactly 2000 at 15m (-2000), trails by 4500 at 20m (-4500), min p_blue=0.18, Blue wins -> comeback on all 3!
    g1 = _make_game_frames(
        "g1", "lck", blue_win=1,
        minutes=[1, 15, 20, 30],
        gold_diffs=[0.0, -2000.0, -4500.0, 3000.0],
        p_blues=[0.50, 0.30, 0.18, 0.85],
    )
    # g2: Red trails by 2500 at 15m (gold_diff=+2500), trails by exactly 4000 at 20m (+4000),
    #     max p_blue=0.80 (so winner Red's min WP is 1 - 0.80 = 0.20 < 0.25), Red wins (blue_win=0) -> comeback on all 3!
    g2 = _make_game_frames(
        "g2", "lck", blue_win=0,
        minutes=[1, 15, 20, 32],
        gold_diffs=[0.0, 2500.0, 4000.0, -5000.0],
        p_blues=[0.50, 0.72, 0.80, 0.10],
    )
    # g3: Blue trails by 3000 at 15m (-3000) and 5000 at 20m (-5000), and Blue loses (blue_win=0);
    #     winner Red's min WP is 1 - 0.50 = 0.50 >= 0.25 -> 0.0 on all 3!
    g3 = _make_game_frames(
        "g3", "lck", blue_win=0,
        minutes=[1, 15, 20, 28],
        gold_diffs=[0.0, -3000.0, -5000.0, -8000.0],
        p_blues=[0.50, 0.25, 0.12, 0.03],
    )
    # g4: Sub-threshold deficits: Blue trails by 1999 at 15m (-1999) and 3999 at 20m (-3999),
    #     winner Blue's min WP is exactly 0.25 (not < 0.25), Blue wins -> NaN for conditional 15m/20m, 0.0 for uncond and model!
    g4 = _make_game_frames(
        "g4", "lck", blue_win=1,
        minutes=[1, 15, 20, 25],
        gold_diffs=[0.0, -1999.0, -3999.0, 2000.0],
        p_blues=[0.50, 0.35, 0.25, 0.75],
    )
    # g5: Early game ending at 14m (never reaches 15m or 20m), Red wins after dropping to WP 0.22 (p_blue=0.78)
    g5 = _make_game_frames(
        "g5", "lck", blue_win=0,
        minutes=[1, 10, 14],
        gold_diffs=[0.0, 3500.0, -2000.0],
        p_blues=[0.50, 0.78, 0.30],
    )

    frames = pd.concat([g1, g2, g3, g4, g5], ignore_index=True)
    gm = region_styles.game_metrics(frames).set_index("game_id")

    # Conditional 15m 2k+ comebacks: g1=1, g2=1, g3=0, g4=NaN, g5=NaN -> 2/3
    assert gm.loc["g1", "comeback_15m_2k"] == 1.0
    assert gm.loc["g2", "comeback_15m_2k"] == 1.0
    assert gm.loc["g3", "comeback_15m_2k"] == 0.0
    assert np.isnan(gm.loc["g4", "comeback_15m_2k"])
    assert np.isnan(gm.loc["g5", "comeback_15m_2k"])

    # Unconditional 15m 2k+ comebacks: g1=1, g2=1, g3=0, g4=0, g5=NaN -> 2/4
    assert gm.loc[["g1", "g2", "g3", "g4"], "comeback_15m_2k_uncond"].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert np.isnan(gm.loc["g5", "comeback_15m_2k_uncond"])

    # Conditional 20m 4k+ comebacks: g1=1, g2=1, g3=0, g4=NaN, g5=NaN -> 2/3
    assert gm.loc["g1", "comeback_20m_4k"] == 1.0
    assert gm.loc["g2", "comeback_20m_4k"] == 1.0
    assert gm.loc["g3", "comeback_20m_4k"] == 0.0
    assert np.isnan(gm.loc["g4", "comeback_20m_4k"])
    assert np.isnan(gm.loc["g5", "comeback_20m_4k"])

    # Model <25% win probability comebacks: g1=1, g2=1, g3=0, g4=0 (exact 0.25 is not <0.25), g5=1 -> 3/5
    assert gm.loc[["g1", "g2", "g3", "g4", "g5"], "comeback_model_sub25"].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]

    cb = region_styles.comeback_summary(frames, n_bootstrap=200, seed=99)["lck"]
    assert cb["comeback_15m_2k"]["n"] == 3 and cb["comeback_15m_2k"]["count"] == 2
    assert cb["comeback_15m_2k"]["estimate"] == pytest.approx(2.0 / 3.0)
    assert cb["comeback_15m_2k_uncond"]["n"] == 4 and cb["comeback_15m_2k_uncond"]["estimate"] == pytest.approx(0.5)
    assert cb["comeback_20m_4k"]["n"] == 3 and cb["comeback_20m_4k"]["estimate"] == pytest.approx(2.0 / 3.0)
    assert cb["comeback_model_sub25"]["n"] == 5 and cb["comeback_model_sub25"]["estimate"] == pytest.approx(0.6)


def test_model_comeback_and_swing_via_tvlogit_predict():
    # Verify prepare_frames + game_metrics when p_blue is computed directly from a TimeVaryingLogit model
    coef = np.zeros(9 * (1 + len(ingame.TV_FEATURES)))
    # Give gold_diff (first state feature, slice 9:18) a positive slope of 0.5 per 1000 gold at all knots
    coef[9:18] = 0.5
    model = ingame.TimeVaryingLogit(coef=coef, intercept=0.0, C=1.0)

    rows = pd.DataFrame({
        "game_id": ["m1", "m1", "m1"],
        "league": ["lpl", "lpl", "lpl"],
        "minute": [5.0, 15.0, 25.0],
        "gold_diff": [0.0, -3000.0, 2000.0],  # at 15m logit = -1.5 -> p_blue = expit(-1.5) ≈ 0.1824 (<0.25)
        "kill_diff": [0.0, 0.0, 0.0],
        "cs_diff": [0.0, 0.0, 0.0],
        "level_diff": [0.0, 0.0, 0.0],
        "tower_diff": [0.0, 0.0, 0.0],
        "dragon_diff": [0.0, 0.0, 0.0],
        "baron_diff": [0.0, 0.0, 0.0],
        "inhib_diff": [0.0, 0.0, 0.0],
        "prior_logit": [0.0, 0.0, 0.0],
        "blue_win": [1, 1, 1],
    })
    gm = region_styles.game_metrics(rows, model=model)
    assert gm.loc[0, "comeback_model_sub25"] == 1.0
    expected_p = ingame.predict(model, rows)
    assert gm.loc[0, "min_winner_wp"] == pytest.approx(expected_p.min())
    assert gm.loc[0, "swing_mean_abs_dp"] == pytest.approx(np.abs(np.diff(expected_p)).mean())


def test_tempo_lead_and_objective_conversion_on_synthetic_frames():
    # Blue takes first tower at 14m, first baron at 22m, reaches 4 dragons first at 24m (while Red later gets 4 at 30m via Elder),
    # and Blue wins.
    g1 = _make_game_frames(
        "obj1", "lec", blue_win=1,
        minutes=[1, 8, 14, 15, 20, 22, 24, 30],
        gold_diffs=[0, 500, 1500, 2500, 4200, 5500, 6000, 7500],
        b_kills=[0, 2, 5, 6, 10, 14, 16, 20],
        r_kills=[0, 1, 2, 3, 4, 5, 6, 10],
        b_towers=[0, 0, 1, 1, 3, 5, 7, 10],
        r_towers=[0, 0, 0, 0, 1, 1, 2, 2],
        b_dragons=[0, 1, 2, 2, 3, 3, 4, 4],
        r_dragons=[0, 0, 0, 1, 2, 3, 3, 4],
        b_barons=[0, 0, 0, 0, 0, 1, 1, 2],
        r_barons=[0, 0, 0, 0, 0, 0, 0, 0],
    )
    gm = region_styles.game_metrics(g1).iloc[0]
    assert gm["game_length"] == pytest.approx(30.0)
    assert gm["kills_per_minute"] == pytest.approx(30.0 / 30.0)
    assert gm["first_tower_min"] == pytest.approx(14.0)
    assert gm["first_dragon_min"] == pytest.approx(8.0)
    expected_vol = pd.Series([0, 500, 1500, 2500, 4200, 5500, 6000, 7500], dtype=float).diff().std(ddof=1)
    assert gm["gold_diff_volatility"] == pytest.approx(expected_vol)
    assert gm["lead_15m_2_4k"] == 1.0
    assert np.isnan(gm["lead_15m_0_2k"])
    assert gm["lead_20m_4k_plus"] == 1.0
    assert gm["first_baron_win_rate"] == 1.0
    assert gm["four_dragons_win_rate"] == 1.0


def test_significance_rule_distinguishes_separated_and_overlapping_leagues():
    rng = np.random.default_rng(2026)
    high = rng.normal(loc=10.0, scale=0.5, size=80)
    low = rng.normal(loc=7.0, scale=0.5, size=80)
    same = rng.normal(loc=10.05, scale=0.5, size=80)

    sep_res = region_styles.compare_leagues(high, low, n_bootstrap=500, n_permutations=1000, seed=10)
    assert sep_res["ci_separated"]
    assert sep_res["p_value"] < 0.01
    assert sep_res["significant"]
    assert sep_res["verdict"] == "real difference"

    null_res = region_styles.compare_leagues(high, same, n_bootstrap=500, n_permutations=1000, seed=10)
    assert not null_res["ci_separated"]
    assert null_res["p_value"] >= 0.01
    assert not null_res["significant"]
    assert null_res["verdict"] == "indistinguishable"

    # Degenerate small-sample all-1s (e.g. 4/4 = 100%) vs 33/37 (89.2%) must NOT be called CI-separated when p > 0.5
    degen_a = np.ones(4)
    degen_b = np.array([1.0] * 33 + [0.0] * 4)
    degen_res = region_styles.compare_leagues(degen_a, degen_b, n_bootstrap=500, n_permutations=1000, seed=10)
    assert not degen_res["ci_separated"]
    assert not degen_res["significant"]


def test_run_analysis_forbids_writing_under_data():
    bad_md = data.ROOT / "data" / "forbidden.md"
    with pytest.raises(ValueError, match="must not be under data/"):
        region_styles.run_analysis(output_md=bad_md)
