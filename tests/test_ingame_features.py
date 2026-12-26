"""Tests for derived late-game state features, causality, and live/offline parity."""
from __future__ import annotations

import datetime as dt
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lolworlds import data, ingame, live, livestats


@pytest.fixture
def work_dir():
    base = Path(__file__).resolve().parents[1] / ".tmp-test"
    base.mkdir(exist_ok=True)
    path = base / f"ingame-features-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == base.resolve()
        shutil.rmtree(path)


def _make_raw_frames(minutes, **overrides):
    n = len(minutes)
    t0 = dt.datetime(2026, 10, 28, 20, tzinfo=dt.timezone.utc)
    base = {
        "esports_game_id": ["g1"] * n,
        "minute": np.asarray(minutes, dtype=float),
        "ts": [(t0 + dt.timedelta(minutes=float(m))).isoformat().replace("+00:00", "Z") for m in minutes],
        "state": ["in_game"] * n,
        "b_gold": np.linspace(2500, 2500 + 1800 * (n - 1), n),
        "r_gold": np.linspace(2500, 2500 + 1750 * (n - 1), n),
        "b_kills": np.zeros(n, dtype=int),
        "r_kills": np.zeros(n, dtype=int),
        "b_towers": np.zeros(n, dtype=int),
        "r_towers": np.zeros(n, dtype=int),
        "b_inhibs": np.zeros(n, dtype=int),
        "r_inhibs": np.zeros(n, dtype=int),
        "b_barons": np.zeros(n, dtype=int),
        "r_barons": np.zeros(n, dtype=int),
        "b_dragons": np.zeros(n, dtype=int),
        "r_dragons": np.zeros(n, dtype=int),
        "b_dragon_types": [""] * n,
        "r_dragon_types": [""] * n,
        "b_cs": np.linspace(0, 900, n),
        "r_cs": np.linspace(0, 880, n),
        "b_levels": np.full(n, 30, dtype=int),
        "r_levels": np.full(n, 30, dtype=int),
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_derived_feature_definitions_and_respawn_windows():
    minutes = list(range(0, 15))
    b_types = [
        "",                     # m=0: 0 elemental
        "ocean",                # m=1: 1 elemental
        "ocean,infernal",       # m=2: 2 elemental
        "ocean,infernal,cloud", # m=3: 3 elemental -> soul point!
        "ocean,infernal,cloud", # m=4: 3 elemental -> soul point!
        "ocean,infernal,cloud,cloud",          # m=5: 4 elemental -> soul secured (soul point now 0)
        "ocean,infernal,cloud,cloud,elder",    # m=6: elder taken -> elder active at m=6, 7; expired at m=8
        "ocean,infernal,cloud,cloud,elder",    # m=7
        "ocean,infernal,cloud,cloud,elder",    # m=8
        "ocean,infernal,cloud,cloud,elder",    # m=9
        "ocean,infernal,cloud,cloud,elder,elder",  # m=10: second elder -> active at m=10, 11; expired at m=12
        "ocean,infernal,cloud,cloud,elder,elder",  # m=11
        "ocean,infernal,cloud,cloud,elder,elder",  # m=12
        "ocean,infernal,cloud,cloud,elder,elder",  # m=13
        "ocean,infernal,cloud,cloud,elder,elder",  # m=14
    ]
    # Red gets 3 elemental dragons at m=4 and an elder at m=4 (elder must not count as 4th elemental dragon!)
    r_types = [
        "",
        "hextech",
        "hextech,chemtech",
        "hextech,chemtech",
        "hextech,chemtech,mountain,elder",  # m=4: 3 elemental + 1 elder -> red on soul point, NOT soul!
        "hextech,chemtech,mountain,elder",  # m=5: red still on soul point, elder still active (m=4,5)
        "hextech,chemtech,mountain,elder",  # m=6: red elder expired
        *["hextech,chemtech,mountain,elder"] * 8,
    ]
    b_dragons = [len([t for t in s.split(",") if t]) for s in b_types]
    r_dragons = [len([t for t in s.split(",") if t]) for s in r_types]
    # Blue takes baron at m=2 (active m=2, 3, 4; expired m=5); Red takes baron at m=4 (active m=4, 5, 6; expired m=7)
    b_barons = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    r_barons = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    # Blue destroys 1 inhib at m=3 (down at m=3,4,5,6,7; respawns at m=8) and 2 more at m=6 (down at m=6,7,8,9,10; respawn at m=11)
    b_inhibs = [0, 0, 0, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3]
    # Red destroys 1 inhib at m=7 (down at m=7,8,9,10,11; respawns at m=12)
    r_inhibs = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]

    raw = _make_raw_frames(
        minutes,
        b_dragon_types=b_types,
        r_dragon_types=r_types,
        b_dragons=b_dragons,
        r_dragons=r_dragons,
        b_barons=b_barons,
        r_barons=r_barons,
        b_inhibs=b_inhibs,
        r_inhibs=r_inhibs,
    )
    rows = ingame._frame_rows(raw, "pro_frames", "esports_game_id")

    # Soul point: blue has 3 elemental at m=3,4; red has 3 elemental from m=4..14
    expected_soul_point = [0, 0, 0, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
    np.testing.assert_array_equal(rows["soul_point_diff"].to_numpy(), expected_soul_point)

    # Soul: blue secures 4th elemental at m=5; red never has 4 elemental (its 4th dragon at m=4 was elder)
    expected_soul = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    np.testing.assert_array_equal(rows["soul_diff"].to_numpy(), expected_soul)

    # Elder (~150s -> 2 frames on 1-min grid): red active at m=4,5; blue active at m=6,7 and m=10,11
    expected_elder = [0, 0, 0, 0, -1, -1, 1, 1, 0, 0, 1, 1, 0, 0, 0]
    np.testing.assert_array_equal(rows["elder_diff"].to_numpy(), expected_elder)

    # Baron (~180s -> 3 frames on 1-min grid): blue active at m=2,3,4; red active at m=4,5,6
    expected_baron = [0, 0, 1, 1, 0, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
    np.testing.assert_array_equal(rows["baron_buff_diff"].to_numpy(), expected_baron)

    # Inhibs down (5-min respawn):
    # Blue down: m=3..5 (1), m=6..7 (3), m=8..10 (2), m=11..14 (0)
    # Red down: m=7..11 (1)
    expected_inhib_down = [0, 0, 0, 1, 1, 1, 3, 2, 1, 1, 1, -1, 0, 0, 0]
    np.testing.assert_array_equal(rows["inhib_down_diff"].to_numpy(), expected_inhib_down)


def test_features_at_minute_t_never_depend_on_later_frames():
    # Test on a real pro game that reaches late game with objectives, plus synthetic perturbations.
    raw = pd.read_parquet(data.ROOT / "data/frames/pro/115660540726095014.parquet").reset_index(drop=True)
    full_rows = ingame._frame_rows(raw, "pro_frames", "esports_game_id")
    full_rows["prior_logit"] = 0.25
    serving_model, serving_meta = ingame.load_model()
    full_pred = ingame.predict(serving_model, full_rows, serving_meta)

    cols = [*ingame.BASE_STATE, *ingame.ALL_LATE_STATE]
    for k in range(len(raw)):
        t = float(raw.loc[k, "minute"])
        # 1. Truncating future frames (> t) must leave all features and predictions at <= t identical.
        prefix = raw.iloc[: k + 1].copy()
        prefix_rows = ingame._frame_rows(prefix, "pro_frames", "esports_game_id")
        prefix_rows["prior_logit"] = 0.25
        pd.testing.assert_frame_equal(prefix_rows[cols], full_rows.iloc[: k + 1][cols], check_exact=True)
        np.testing.assert_allclose(
            ingame.predict(serving_model, prefix_rows, serving_meta),
            full_pred[: k + 1],
            rtol=0,
            atol=1e-15,
        )

        # 2. Arbitrarily mutating future frames (> t) must not alter features or predictions at <= t.
        altered = raw.copy()
        if k + 1 < len(altered):
            altered.loc[k + 1 :, "b_gold"] += 50000
            altered.loc[k + 1 :, "r_Barons" if "r_Barons" in altered else "r_barons"] += 5
            altered.loc[k + 1 :, "b_barons"] += 3
            altered.loc[k + 1 :, "b_inhibs"] += 4
            altered.loc[k + 1 :, "r_inhibs"] += 2
            altered.loc[k + 1 :, "b_dragons"] = 6
            altered.loc[k + 1 :, "r_dragons"] = 6
            altered.loc[k + 1 :, "b_dragon_types"] = "infernal,ocean,mountain,cloud,elder,elder"
            altered.loc[k + 1 :, "r_dragon_types"] = "hextech,chemtech,cloud,ocean,elder,elder"
        altered_rows = ingame._frame_rows(altered, "pro_frames", "esports_game_id")
        altered_rows["prior_logit"] = 0.25
        pd.testing.assert_frame_equal(
            altered_rows.iloc[: k + 1][cols],
            full_rows.iloc[: k + 1][cols],
            check_exact=True,
        )
        np.testing.assert_allclose(
            ingame.predict(serving_model, altered_rows.iloc[: k + 1], serving_meta),
            full_pred[: k + 1],
            rtol=0,
            atol=1e-15,
        )


@pytest.mark.parametrize("late_state", [False, True, tuple(ingame.ALL_LATE_STATE)])
def test_late_state_flag_guarantees_and_importance_output(work_dir, late_state):
    rng = np.random.default_rng(20261030)
    cols = [*ingame.BASE_STATE, *ingame.ALL_LATE_STATE, "prior_logit"]
    rows = pd.DataFrame(rng.normal(size=(900, len(cols))), columns=cols)
    rows["gold_diff"] *= 3500
    rows["cs_diff"] *= 20
    rows["minute"] = rng.integers(1, 46, len(rows)).astype(float)
    rows["domain_pro"] = 1
    rows["domain"] = "pro_frames"
    logits = rows["gold_diff"] / 2500 + 0.4 * rows["soul_diff"] + 0.5 * rows["baron_buff_diff"] + rows["prior_logit"] / 2
    rows["blue_win"] = rng.binomial(1, 1 / (1 + np.exp(-logits)))

    train_rows, valid_rows, test_rows = rows.iloc[:600], rows.iloc[600:750], rows.iloc[750:]
    model = ingame.fit_model(train_rows, valid_rows, c_grid=(0.03, 0.1), late_state=late_state)

    expected_tv = ingame._tv_features(late_state)
    assert model.tv_features == expected_tv
    assert ingame.design(test_rows, late_state=late_state).shape == (
        len(test_rows),
        (1 + len(expected_tv)) * len(ingame.KNOTS),
    )

    # Gold monotonicity must hold.
    mono = ingame.check_gold_monotonicity(model, valid_rows)
    assert mono["passed"] and mono["nonnegative_at_every_knot"]

    # Exact feature contributions must sum to decision_function minus intercept and time_intercept.
    basis = ingame.time_basis(test_rows.minute)
    contribs = ingame.feature_contributions(model, test_rows)
    assert contribs.shape == (len(test_rows), len(expected_tv))
    np.testing.assert_allclose(
        model.decision_function(test_rows),
        model.intercept + basis @ model.coef[: len(ingame.KNOTS)] + contribs.sum(axis=1),
    )

    # Importance by minute must include the active TV features.
    imp = ingame.importance_by_bucket(model, test_rows)
    for bucket_data in imp.values():
        assert list(bucket_data["mean_abs_contribution"]) == expected_tv

    # Serialization round-trip via save_model / load_model.
    model.save_model(work_dir / "ingame_wp.json", {"variant": "pro"})
    loaded, meta = ingame.load_model(work_dir)
    assert loaded.tv_features == expected_tv
    np.testing.assert_allclose(ingame.predict(loaded, test_rows, meta), ingame.predict(model, test_rows, meta), rtol=0, atol=0)


def test_live_and_offline_derived_features_and_predictions_match(work_dir):
    serving_model, serving_meta = ingame.load_model()
    assert serving_model.tv_features == ingame.TV_FEATURES
    assert set(ingame.LATE_STATE).issubset(serving_model.tv_features)

    # Construct a sequence of live feed frames with dragon soul, elder, baron buff, and inhib respawns.
    t0 = dt.datetime(2026, 10, 28, 20, tzinfo=dt.timezone.utc)
    feed_frames = []
    for m in range(0, 12):
        b_dragons = ["ocean", "infernal", "cloud"][: min(m, 3)]
        if m >= 4:
            b_dragons.append("cloud")  # 4th elemental dragon at m=4 -> soul
        if m >= 7:
            b_dragons.append("elder")  # elder dragon at m=7 -> active m=7, 8
        r_dragons = ["hextech", "mountain", "chemtech"][: min(m // 2, 3)]
        feed_frames.append({
            "rfc460Timestamp": livestats._iso(t0 + dt.timedelta(minutes=m)),
            "gameState": "in_game",
            "blueTeam": {
                "totalGold": 2500 + m * 1900,
                "totalKills": m,
                "towers": m // 2,
                "inhibitors": 1 if m >= 3 else 0,  # inhib destroyed at m=3, respawns at m=8
                "barons": 1 if m >= 5 else 0,      # baron taken at m=5, expires at m=8
                "dragons": b_dragons,
                "participants": [{"creepScore": 10 * m, "level": min(18, 1 + m)} for _ in range(5)],
            },
            "redTeam": {
                "totalGold": 2500 + m * 1750,
                "totalKills": max(0, m - 1),
                "towers": m // 3,
                "inhibitors": 0,
                "barons": 0,
                "dragons": r_dragons,
                "participants": [{"creepScore": 9 * m, "level": min(18, 1 + m)} for _ in range(5)],
            },
        })

    prior = live.RatingPrior(logit=0.35, future=0.58)
    pipeline = live.FramePipeline(serving_model, serving_meta, prior)

    raw_rows = []
    streamed_probs = []
    for m, f in enumerate(feed_frames):
        row = livestats.frame_row(f) | {"minute": float(m), "esports_game_id": "999999"}
        raw_rows.append(row)
        assert pipeline.ingest(row)
        streamed_probs.append(pipeline.probability)

        # At every minute m, the live history's model_rows must equal offline batch _frame_rows on the prefix.
        live_table = live.model_rows(pipeline.history, prior.logit)
        offline_prefix = ingame._frame_rows(pd.DataFrame(raw_rows), "pro_frames", "esports_game_id")
        offline_prefix["prior_logit"], offline_prefix["domain_pro"] = prior.logit, 1
        pd.testing.assert_frame_equal(
            live_table[[*ingame.STATE, "prior_logit"]],
            offline_prefix[[*ingame.STATE, "prior_logit"]],
            check_exact=True,
        )

    # Full offline table must match streamed frame-by-frame probabilities and Replay.
    full_raw = pd.DataFrame(raw_rows)
    offline_rows = live.model_rows(full_raw, prior.logit)
    offline_probs = ingame.predict(serving_model, offline_rows, serving_meta)
    np.testing.assert_allclose(streamed_probs, offline_probs, rtol=0, atol=1e-15)
    np.testing.assert_allclose(pipeline.history["p_blue"].to_numpy(), offline_probs, rtol=0, atol=1e-15)

    # Verify Replay on saved parquet also matches offline batch prediction at every step.
    full_raw.to_parquet(work_dir / "999999.parquet")
    context = {"names": {"b": "Blue", "r": "Red"}, "strength": {"b": 100.0, "r": 0.0}, "side": 0.0}
    pd.DataFrame([{"esports_game_id": "999999", "blue": "Blue", "red": "Red", "number": 1}]).to_csv(
        work_dir / "index.csv", index=False
    )
    replay = live.Replay("999999", serving_model, serving_meta, context, root=work_dir)
    for m in range(len(feed_frames)):
        hist = replay.advance(float(m))
        expected = ingame.predict(serving_model, live.model_rows(full_raw.iloc[: m + 1], replay.prior.logit), serving_meta)
        np.testing.assert_allclose(hist["p_blue"].to_numpy(), expected, rtol=0, atol=1e-15)
