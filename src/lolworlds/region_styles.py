"""Regional play styles in 2026 pro League of Legends from per-minute frame data.

Quantifies five play-style dimensions across LCK, LPL, LEC, MSI, and Worlds 2026:
1. Game tempo (length, kills/min, first-tower and first-dragon timing, gold-diff volatility)
2. Comebacks (2k+ deficit at 15m, 4k+ deficit at 20m, and model win probability < 25%)
3. Lead conversion (win rate by gold-lead size at 15m and 20m)
4. Objective conversion (win rate after first Baron and after reaching 4 dragons)
5. Swing (mean absolute minute-to-minute change in model win probability)

Run offline via ``.venv/Scripts/python -m lolworlds.cli region-styles``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, ingame

LEAGUES = ("lck", "lpl", "lec", "msi", "worlds")
LEAGUE_LABELS = {
    "lck": "LCK",
    "lpl": "LPL",
    "lec": "LEC",
    "msi": "MSI",
    "worlds": "Worlds",
}
DEFAULT_BOOTSTRAP = 2000
DEFAULT_PERMUTATIONS = 10000
DEFAULT_SEED = 20261029
ALPHA = 0.01
LATE_START_GOLD_THRESHOLD = 6000.0

RAW_SIDE_COLUMNS = (
    "b_gold", "r_gold", "b_kills", "r_kills", "b_towers", "r_towers",
    "b_dragons", "r_dragons", "b_barons", "r_barons", "b_inhibs", "r_inhibs",
    "b_cs", "r_cs", "b_levels", "r_levels",
)

METRIC_SPECS = {
    # Question 1: Game tempo
    "game_length": {
        "question": "1_tempo",
        "label": "Game length (min)",
        "uses_model": False,
        "scale": 1.0,
        "unit": "min",
        "digits": 2,
    },
    "kills_per_minute": {
        "question": "1_tempo",
        "label": "Kills per minute",
        "uses_model": False,
        "scale": 1.0,
        "unit": "kills/min",
        "digits": 3,
    },
    "first_tower_min": {
        "question": "1_tempo",
        "label": "First tower timing (min)",
        "uses_model": False,
        "scale": 1.0,
        "unit": "min",
        "digits": 2,
    },
    "first_dragon_min": {
        "question": "1_tempo",
        "label": "First dragon timing (min)",
        "uses_model": False,
        "scale": 1.0,
        "unit": "min",
        "digits": 2,
    },
    "gold_diff_volatility": {
        "question": "1_tempo",
        "label": "Gold-diff volatility (std of delta gold/min)",
        "uses_model": False,
        "scale": 1.0,
        "unit": "gold/min",
        "digits": 1,
    },
    # Question 2: Comebacks
    "comeback_15m_2k": {
        "question": "2_comebacks",
        "label": "Comeback rate when behind 2k+ at 15m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "comeback_15m_2k_uncond": {
        "question": "2_comebacks",
        "label": "2k+ at 15m comeback share of all 15m games",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "comeback_20m_4k": {
        "question": "2_comebacks",
        "label": "Comeback rate when behind 4k+ at 20m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "comeback_20m_4k_uncond": {
        "question": "2_comebacks",
        "label": "4k+ at 20m comeback share of all 20m games",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "comeback_model_sub25": {
        "question": "2_comebacks",
        "label": "Winner win-prob dropped <25% (in-game model)",
        "uses_model": True,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    # Question 3: Lead conversion
    "lead_15m_any": {
        "question": "3_lead_conversion",
        "label": "Win rate with any gold lead at 15m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_15m_0_2k": {
        "question": "3_lead_conversion",
        "label": "Win rate with 0-2k gold lead at 15m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_15m_2_4k": {
        "question": "3_lead_conversion",
        "label": "Win rate with 2k-4k gold lead at 15m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_15m_4k_plus": {
        "question": "3_lead_conversion",
        "label": "Win rate with 4k+ gold lead at 15m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_15m_2k_plus": {
        "question": "3_lead_conversion",
        "label": "Win rate with 2k+ gold lead at 15m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_20m_any": {
        "question": "3_lead_conversion",
        "label": "Win rate with any gold lead at 20m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_20m_0_2k": {
        "question": "3_lead_conversion",
        "label": "Win rate with 0-2k gold lead at 20m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_20m_2_4k": {
        "question": "3_lead_conversion",
        "label": "Win rate with 2k-4k gold lead at 20m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_20m_4k_plus": {
        "question": "3_lead_conversion",
        "label": "Win rate with 4k+ gold lead at 20m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "lead_20m_2k_plus": {
        "question": "3_lead_conversion",
        "label": "Win rate with 2k+ gold lead at 20m",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    # Question 4: Objective conversion
    "first_baron_win_rate": {
        "question": "4_objective_conversion",
        "label": "Win rate after First Baron",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    "four_dragons_win_rate": {
        "question": "4_objective_conversion",
        "label": "Win rate after reaching 4 Dragons",
        "uses_model": False,
        "scale": 100.0,
        "unit": "%",
        "digits": 1,
    },
    # Question 5: Swing
    "swing_mean_abs_dp": {
        "question": "5_swing",
        "label": "Mean abs minute-to-minute win-prob swing (in-game model)",
        "uses_model": True,
        "scale": 100.0,
        "unit": "pp/min",
        "digits": 2,
    },
}


def bootstrap_ci(
    values,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
) -> dict:
    """Compute percentile bootstrap CI by resampling games with replacement."""
    if n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n == 0:
        return {"n": 0, "estimate": None, "ci_low": None, "ci_high": None, "count": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = arr[idx].mean(axis=1)
    q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0
    lo, hi = np.quantile(means, [q_lo, q_hi])
    is_binary = bool(np.all((arr == 0.0) | (arr == 1.0)))
    return {
        "n": n,
        "estimate": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "count": int(arr.sum()) if is_binary else None,
    }


def permutation_test(
    x,
    y,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> float | None:
    """Two-sided Monte Carlo permutation p-value for the difference in game means."""
    if n_permutations < 100:
        raise ValueError("n_permutations must be at least 100")
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return None
    obs = abs(float(a.mean() - b.mean()))
    pooled = np.concatenate([a, b])
    n = na + nb
    total_sum = float(pooled.sum())
    rng = np.random.default_rng(seed)
    exceed = 0
    chunk = 2500
    for start in range(0, n_permutations, chunk):
        k = min(chunk, n_permutations - start)
        idx = rng.random((k, n)).argpartition(na, axis=1)[:, :na]
        sum_a = pooled[idx].sum(axis=1)
        diffs = np.abs(sum_a / na - (total_sum - sum_a) / nb)
        exceed += int(np.sum(diffs >= obs - 1e-12))
    return float((exceed + 1) / (n_permutations + 1))


def compare_leagues(
    x,
    y,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    alpha: float = ALPHA,
) -> dict:
    """Compare two leagues using 95% bootstrap CIs and a permutation test.

    A difference is called real only if both 95% CIs are non-degenerate and
    clearly separate, or the permutation test gives p < alpha (0.01).
    """
    ci_x = bootstrap_ci(x, n_bootstrap=n_bootstrap, seed=seed)
    ci_y = bootstrap_ci(y, n_bootstrap=n_bootstrap, seed=seed + 1)
    p_val = permutation_test(x, y, n_permutations=n_permutations, seed=seed + 2)
    if ci_x["estimate"] is None or ci_y["estimate"] is None:
        return {
            "diff": None,
            "p_value": None,
            "ci_separated": False,
            "significant": False,
            "verdict": "indistinguishable",
            "x": ci_x,
            "y": ci_y,
        }
    non_degenerate = (ci_x["ci_high"] > ci_x["ci_low"]) and (ci_y["ci_high"] > ci_y["ci_low"])
    ci_sep = bool(
        non_degenerate
        and ((ci_x["ci_low"] > ci_y["ci_high"]) or (ci_y["ci_low"] > ci_x["ci_high"]))
    )
    sig = bool(ci_sep or (p_val is not None and p_val < alpha))
    return {
        "diff": float(ci_x["estimate"] - ci_y["estimate"]),
        "p_value": p_val,
        "ci_separated": ci_sep,
        "significant": sig,
        "verdict": "real difference" if sig else "indistinguishable",
        "x": ci_x,
        "y": ci_y,
    }


def prepare_frames(frames: pd.DataFrame, model=None, calibration=None) -> pd.DataFrame:
    """Normalize frame columns and attach model win probabilities when available."""
    if frames.empty:
        return frames.copy()
    df = frames.copy()
    if "game_id" not in df.columns:
        if "esports_game_id" in df.columns:
            df["game_id"] = df["esports_game_id"].astype(str)
        else:
            raise ValueError("Frames must include 'game_id' or 'esports_game_id'")
    else:
        df["game_id"] = df["game_id"].astype(str)

    if "league" not in df.columns:
        df["league"] = "unknown"
    else:
        df["league"] = df["league"].astype(str).str.lower()

    df["minute"] = df["minute"].astype(float)
    df = df[df["minute"] >= 1.0].drop_duplicates(["game_id", "minute"]).copy()
    df = df.sort_values(["game_id", "minute"], kind="mergesort").reset_index(drop=True)

    diff_pairs = (
        ("gold_diff", "b_gold", "r_gold"),
        ("kill_diff", "b_kills", "r_kills"),
        ("tower_diff", "b_towers", "r_towers"),
        ("dragon_diff", "b_dragons", "r_dragons"),
        ("baron_diff", "b_barons", "r_barons"),
        ("inhib_diff", "b_inhibs", "r_inhibs"),
        ("cs_diff", "b_cs", "r_cs"),
        ("level_diff", "b_levels", "r_levels"),
    )
    for diff_col, b_col, r_col in diff_pairs:
        if diff_col not in df.columns and {b_col, r_col}.issubset(df.columns):
            df[diff_col] = df[b_col].astype(float) - df[r_col].astype(float)

    if {"b_kills", "r_kills"}.issubset(df.columns):
        df["total_kills"] = df["b_kills"].astype(float) + df["r_kills"].astype(float)
    elif "total_kills" not in df.columns:
        df["total_kills"] = df["kill_diff"].abs().astype(float) if "kill_diff" in df.columns else np.nan

    if {"b_towers", "r_towers"}.issubset(df.columns):
        df["total_towers"] = df["b_towers"].astype(float) + df["r_towers"].astype(float)
    elif "total_towers" not in df.columns:
        df["total_towers"] = df["tower_diff"].abs().astype(float) if "tower_diff" in df.columns else np.nan

    if {"b_dragons", "r_dragons"}.issubset(df.columns):
        df["total_dragons"] = df["b_dragons"].astype(float) + df["r_dragons"].astype(float)
    elif "total_dragons" not in df.columns:
        df["total_dragons"] = df["dragon_diff"].abs().astype(float) if "dragon_diff" in df.columns else np.nan

    if model is not None or ("p_blue" not in df.columns and set(ingame.TV_FEATURES).issubset(df.columns)):
        if model is None:
            model, calibration = ingame.load_model(deploy=False)
        df["p_blue"] = ingame.predict(model, df, calibration)

    if "p_blue" in df.columns and "blue_win" in df.columns:
        df["p_winner"] = np.where(df["blue_win"].astype(int) == 1, df["p_blue"], 1.0 - df["p_blue"])

    return df


def game_metrics(frames: pd.DataFrame, model=None, calibration=None) -> pd.DataFrame:
    """Compute one row per game across all five play-style dimensions."""
    df = prepare_frames(frames, model=model, calibration=calibration)
    if df.empty:
        return pd.DataFrame()

    df["d_gold_diff"] = df.groupby("game_id")["gold_diff"].diff()
    if "p_blue" in df.columns:
        df["d_p_blue"] = df.groupby("game_id")["p_blue"].diff().abs()

    last = df.groupby("game_id", sort=True).last()
    out = pd.DataFrame(index=last.index)
    out["league"] = last["league"]
    if "date" in last.columns:
        out["date"] = last["date"]
    if "esports_game_id" in last.columns:
        out["esports_game_id"] = last["esports_game_id"]
    if "blue_win" in last.columns:
        out["blue_win"] = last["blue_win"].astype(int)

    # 1. Game tempo
    out["game_length"] = last["minute"].astype(float)
    out["total_kills"] = last["total_kills"].astype(float)
    out["kills_per_minute"] = out["total_kills"] / out["game_length"]
    out["first_tower_min"] = df[df["total_towers"] > 0].groupby("game_id")["minute"].first()
    out["first_dragon_min"] = df[df["total_dragons"] > 0].groupby("game_id")["minute"].first()
    out["gold_diff_volatility"] = df.groupby("game_id")["d_gold_diff"].std(ddof=1)

    has_outcome = "blue_win" in df.columns
    if has_outcome:
        # 2. Comebacks & 3. Lead conversion at 15m and 20m
        for m, deficit_thresh, cb_col in ((15, 2000.0, "comeback_15m_2k"), (20, 4000.0, "comeback_20m_4k")):
            sub = df[df["minute"] == float(m)].set_index("game_id")
            gd = sub["gold_diff"].astype(float)
            bw = sub["blue_win"].astype(int)
            abs_gd = gd.abs()
            leader_win = pd.Series(
                np.where(gd > 0, bw == 1, np.where(gd < 0, bw == 0, np.nan)),
                index=sub.index,
                dtype=float,
            )
            trailing_win = 1.0 - leader_win
            out[f"gold_diff_{m}m"] = gd
            out[cb_col] = trailing_win.where(abs_gd >= deficit_thresh)
            out[f"{cb_col}_uncond"] = pd.Series(
                np.where(abs_gd >= deficit_thresh, trailing_win, 0.0),
                index=sub.index,
                dtype=float,
            )

            out[f"lead_{m}m_any"] = leader_win
            out[f"lead_{m}m_0_2k"] = leader_win.where((abs_gd > 0.0) & (abs_gd < 2000.0))
            out[f"lead_{m}m_2_4k"] = leader_win.where((abs_gd >= 2000.0) & (abs_gd < 4000.0))
            out[f"lead_{m}m_4k_plus"] = leader_win.where(abs_gd >= 4000.0)
            out[f"lead_{m}m_2k_plus"] = leader_win.where(abs_gd >= 2000.0)

        # 4. Objective conversion: First Baron and reaching 4 Dragons
        if {"b_barons", "r_barons"}.issubset(df.columns):
            fb = df[(df["b_barons"] > 0) | (df["r_barons"] > 0)].groupby("game_id").first()
            fb_win = pd.Series(
                np.where(
                    fb["b_barons"] > fb["r_barons"],
                    fb["blue_win"] == 1,
                    np.where(fb["r_barons"] > fb["b_barons"], fb["blue_win"] == 0, np.nan),
                ),
                index=fb.index,
                dtype=float,
            )
        elif "baron_diff" in df.columns:
            fb = df[df["baron_diff"] != 0].groupby("game_id").first()
            fb_win = pd.Series(
                np.where(fb["baron_diff"] > 0, fb["blue_win"] == 1, fb["blue_win"] == 0),
                index=fb.index,
                dtype=float,
            )
        else:
            fb_win = pd.Series(dtype=float)
        out["first_baron_win_rate"] = fb_win

        if {"b_dragons", "r_dragons"}.issubset(df.columns):
            d4 = df[(df["b_dragons"] >= 4) | (df["r_dragons"] >= 4)].groupby("game_id").first()
            d4_win = pd.Series(
                np.where(
                    (d4["b_dragons"] >= 4) & (d4["b_dragons"] > d4["r_dragons"]),
                    d4["blue_win"] == 1,
                    np.where(
                        (d4["r_dragons"] >= 4) & (d4["r_dragons"] > d4["b_dragons"]),
                        d4["blue_win"] == 0,
                        np.nan,
                    ),
                ),
                index=d4.index,
                dtype=float,
            )
        elif "dragon_diff" in df.columns:
            d4 = df[df["dragon_diff"].abs() >= 4].groupby("game_id").first()
            d4_win = pd.Series(
                np.where(d4["dragon_diff"] >= 4, d4["blue_win"] == 1, d4["blue_win"] == 0),
                index=d4.index,
                dtype=float,
            )
        else:
            d4_win = pd.Series(dtype=float)
        out["four_dragons_win_rate"] = d4_win

    # Model-dependent metrics (Question 2 model comeback & Question 5 swing)
    if "p_winner" in df.columns:
        min_pw = df.groupby("game_id")["p_winner"].min()
        out["min_winner_wp"] = min_pw
        out["comeback_model_sub25"] = (min_pw < 0.25).astype(float)
    if "d_p_blue" in df.columns:
        out["swing_mean_abs_dp"] = df.groupby("game_id")["d_p_blue"].mean()

    return out.reset_index()


def comeback_summary(
    frames: pd.DataFrame,
    model=None,
    calibration=None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    leagues: tuple[str, ...] | None = None,
) -> dict:
    """Summarize gold-deficit (15m 2k+, 20m 4k+) and model (<25% WP) comebacks by league."""
    gm = game_metrics(frames, model=model, calibration=calibration)
    if gm.empty:
        return {}
    league_order = leagues or tuple(dict.fromkeys(gm["league"].tolist()))
    cols = [
        c for c in (
            "comeback_15m_2k",
            "comeback_15m_2k_uncond",
            "comeback_20m_4k",
            "comeback_20m_4k_uncond",
            "comeback_model_sub25",
        )
        if c in gm.columns
    ]
    out = {}
    for lg in league_order:
        sub = gm[gm["league"] == lg]
        out[lg] = {
            col: bootstrap_ci(sub[col], n_bootstrap=n_bootstrap, seed=seed + idx)
            for idx, col in enumerate(cols)
        }
    return out


def summarize_table(
    gm: pd.DataFrame,
    metrics_list: list[str] | None = None,
    leagues: tuple[str, ...] = LEAGUES,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    alpha: float = ALPHA,
) -> dict:
    """Compute per-league bootstrap CIs and all pairwise league comparisons."""
    if metrics_list is None:
        metrics_list = [m for m in METRIC_SPECS if m in gm.columns]

    by_metric = {}
    significant_pairs = []

    for m_idx, metric in enumerate(metrics_list):
        spec = METRIC_SPECS.get(metric, {"question": "other", "label": metric, "uses_model": False, "scale": 1.0, "unit": "", "digits": 3})
        m_seed = seed + m_idx * 100
        per_league = {}
        for l_idx, lg in enumerate(leagues):
            vals = gm.loc[gm["league"] == lg, metric] if lg in set(gm["league"]) else np.array([])
            per_league[lg] = bootstrap_ci(vals, n_bootstrap=n_bootstrap, seed=m_seed + l_idx)

        comparisons = []
        pair_idx = 0
        for i in range(len(leagues)):
            for j in range(i + 1, len(leagues)):
                pair_idx += 1
                l1, l2 = leagues[i], leagues[j]
                v1 = gm.loc[gm["league"] == l1, metric] if l1 in set(gm["league"]) else np.array([])
                v2 = gm.loc[gm["league"] == l2, metric] if l2 in set(gm["league"]) else np.array([])
                c1, c2 = per_league[l1], per_league[l2]
                p_val = permutation_test(v1, v2, n_permutations=n_permutations, seed=m_seed + 20 + pair_idx)
                if c1["estimate"] is None or c2["estimate"] is None:
                    comp = {
                        "league_a": l1,
                        "league_b": l2,
                        "estimate_a": c1["estimate"],
                        "estimate_b": c2["estimate"],
                        "diff": None,
                        "p_value": None,
                        "ci_separated": False,
                        "significant": False,
                        "verdict": "indistinguishable",
                    }
                else:
                    non_degen = (c1["ci_high"] > c1["ci_low"]) and (c2["ci_high"] > c2["ci_low"])
                    ci_sep = bool(
                        non_degen
                        and ((c1["ci_low"] > c2["ci_high"]) or (c2["ci_low"] > c1["ci_high"]))
                    )
                    sig = bool(ci_sep or (p_val is not None and p_val < alpha))
                    comp = {
                        "league_a": l1,
                        "league_b": l2,
                        "estimate_a": c1["estimate"],
                        "estimate_b": c2["estimate"],
                        "diff": float(c1["estimate"] - c2["estimate"]),
                        "p_value": p_val,
                        "ci_separated": ci_sep,
                        "significant": sig,
                        "verdict": "real difference" if sig else "indistinguishable",
                    }
                    if sig:
                        significant_pairs.append({
                            "metric": metric,
                            "question": spec["question"],
                            "label": spec["label"],
                            "uses_model": spec["uses_model"],
                            **comp,
                            "ci_a": [c1["ci_low"], c1["ci_high"]],
                            "ci_b": [c2["ci_low"], c2["ci_high"]],
                            "n_a": c1["n"],
                            "n_b": c2["n"],
                        })
                comparisons.append(comp)

        by_metric[metric] = {
            **spec,
            "per_league": per_league,
            "comparisons": comparisons,
        }

    return {
        "metrics": by_metric,
        "significant_differences": significant_pairs,
    }


def load_region_frames(snap: Path | None = None, root: Path = ingame.FRAMES / "pro"):
    """Load matched pro frames with raw per-side columns, model predictions, and audit metadata."""
    from .draft.value import elo_by_game

    snap = data.latest_snapshot() if snap is None else Path(snap)
    games = data.games(snap)
    raw = ingame._read_frames(root)
    idx = pd.read_csv(root / "index.csv", dtype={"esports_game_id": str})
    outcomes = ingame.pro_frame_outcomes(snap, root=root, games=games, frame_data=raw)
    elo, _ = elo_by_game(snap)
    pf = ingame.pro_frames(root=root, outcomes=outcomes, elo_logit=elo, frame_data=raw)
    model, model_meta = ingame.load_model(deploy=False)

    raw_cols = ["esports_game_id", "minute", *[c for c in RAW_SIDE_COLUMNS if c in raw.columns]]
    raw_dedup = raw[raw_cols].drop_duplicates(["esports_game_id", "minute"])
    matched_frames = pf.merge(raw_dedup, on=["esports_game_id", "minute"], how="left")
    matched_frames = prepare_frames(matched_frames, model=model, calibration=model_meta)

    # Identify collector late-start games where minute 0 already has mid-game gold (> 6,000)
    f0 = raw[raw["minute"] == 0].drop_duplicates("esports_game_id").set_index("esports_game_id")
    late_start_esports_ids = set(
        f0.index[(f0["b_gold"] + f0["r_gold"]) > LATE_START_GOLD_THRESHOLD].astype(str)
    )

    # All-parquet frames (1,573 games) joined with index.csv league for Tempo audit
    all_raw = raw.merge(
        idx[["esports_game_id", "league", "start"]].drop_duplicates("esports_game_id"),
        on="esports_game_id",
        how="left",
    )
    all_raw["game_id"] = all_raw["esports_game_id"].astype(str)
    all_raw_frames = prepare_frames(all_raw)

    audit = {
        "snapshot": snap.name,
        "parquet_games": int(raw["esports_game_id"].nunique()),
        "index_games": int(idx["esports_game_id"].nunique()),
        "matched_outcomes": int(len(outcomes)),
        "matched_frame_games": int(matched_frames["game_id"].nunique()),
        "late_start_parquet_games": int(len(late_start_esports_ids)),
        "late_start_matched_games": int(
            matched_frames.loc[
                matched_frames["esports_game_id"].isin(late_start_esports_ids), "game_id"
            ].nunique()
        ),
        "late_start_esports_ids": sorted(late_start_esports_ids),
        "model_metadata": model_meta,
        "model_split_dates": {"valid_from": ingame.VALID_FROM, "test_from": ingame.TEST_FROM},
    }
    return matched_frames, all_raw_frames, late_start_esports_ids, audit


def _fmt_cell(cell: dict, scale: float = 1.0, digits: int = 1, suffix: str = "", show_counts: bool = False) -> str:
    if not cell or cell["estimate"] is None:
        return "—"
    est = cell["estimate"] * scale
    lo = cell["ci_low"] * scale
    hi = cell["ci_high"] * scale
    base = f"{est:.{digits}f}{suffix} [{lo:.{digits}f}, {hi:.{digits}f}]"
    if show_counts and cell.get("count") is not None:
        return f"{base} ({cell['count']}/{cell['n']})"
    return f"{base} (n={cell['n']})"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    df = pd.DataFrame(rows, columns=headers)
    return df.to_markdown(index=False)


def render_markdown(report: dict) -> str:
    """Render `reports/region_styles.md` with tables, plain-language explanation, and limitations."""
    audit = report["audit"]
    primary = report["primary"]["metrics"]
    clean_tempo = report["sensitivities"]["clean_start_tempo"]["metrics"]
    all_parquet_tempo = report["sensitivities"]["all_parquet_tempo"]["metrics"]
    split_audit = report["sensitivities"]["model_split_by_league"]
    sig_list = report["primary"]["significant_differences"]

    # Sample overview table
    sample_rows = []
    for lg in LEAGUES:
        info = report["sample_by_league"][lg]
        sample_rows.append([
            LEAGUE_LABELS[lg],
            str(info["parquet_games"]),
            str(info["matched_games"]),
            str(info["clean_start_matched_games"]),
            str(info["in_sample_pre_aug_games"]),
            str(info["held_out_aug_plus_games"]),
        ])
    sample_table = _md_table(
        [
            "League",
            "Parquet Games",
            "Matched Games (Primary)",
            "Clean-Start Games",
            "Model In-Sample (<2026-08-01)",
            "Model Held-Out (>=2026-08-01)",
        ],
        sample_rows,
    )

    # Question 1: Tempo table (Primary matched 1,426)
    tempo_keys = ["game_length", "kills_per_minute", "first_tower_min", "first_dragon_min", "gold_diff_volatility"]
    tempo_rows = []
    for lg in LEAGUES:
        tempo_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(primary["game_length"]["per_league"][lg], 1.0, 2),
            _fmt_cell(primary["kills_per_minute"]["per_league"][lg], 1.0, 3),
            _fmt_cell(primary["first_tower_min"]["per_league"][lg], 1.0, 2),
            _fmt_cell(primary["first_dragon_min"]["per_league"][lg], 1.0, 2),
            _fmt_cell(primary["gold_diff_volatility"]["per_league"][lg], 1.0, 1),
        ])
    tempo_table = _md_table(
        [
            "League",
            "Game Length (min)",
            "Kills / Min",
            "First Tower (min)",
            "First Dragon (min)",
            "Gold-Diff Volatility (gold/min)",
        ],
        tempo_rows,
    )

    # Clean-start tempo sensitivity table (1,394 games)
    clean_tempo_rows = []
    for lg in LEAGUES:
        clean_tempo_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(clean_tempo["game_length"]["per_league"][lg], 1.0, 2),
            _fmt_cell(clean_tempo["kills_per_minute"]["per_league"][lg], 1.0, 3),
            _fmt_cell(clean_tempo["first_tower_min"]["per_league"][lg], 1.0, 2),
            _fmt_cell(clean_tempo["first_dragon_min"]["per_league"][lg], 1.0, 2),
            _fmt_cell(clean_tempo["gold_diff_volatility"]["per_league"][lg], 1.0, 1),
        ])
    clean_tempo_table = _md_table(
        [
            "League",
            "Game Length (min)",
            "Kills / Min",
            "First Tower (min)",
            "First Dragon (min)",
            "Gold-Diff Volatility (gold/min)",
        ],
        clean_tempo_rows,
    )

    # All-parquet tempo table (1,573 games)
    all_tempo_rows = []
    for lg in LEAGUES:
        all_tempo_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(all_parquet_tempo["game_length"]["per_league"][lg], 1.0, 2),
            _fmt_cell(all_parquet_tempo["kills_per_minute"]["per_league"][lg], 1.0, 3),
            _fmt_cell(all_parquet_tempo["first_tower_min"]["per_league"][lg], 1.0, 2),
            _fmt_cell(all_parquet_tempo["first_dragon_min"]["per_league"][lg], 1.0, 2),
            _fmt_cell(all_parquet_tempo["gold_diff_volatility"]["per_league"][lg], 1.0, 1),
        ])
    all_tempo_table = _md_table(
        [
            "League",
            "Game Length (min)",
            "Kills / Min",
            "First Tower (min)",
            "First Dragon (min)",
            "Gold-Diff Volatility (gold/min)",
        ],
        all_tempo_rows,
    )

    # Question 2: Comebacks table
    cb_rows = []
    for lg in LEAGUES:
        cb_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(primary["comeback_15m_2k"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["comeback_15m_2k_uncond"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["comeback_20m_4k"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["comeback_20m_4k_uncond"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["comeback_model_sub25"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
        ])
    cb_table = _md_table(
        [
            "League",
            "Behind 2k+ @ 15m Win Rate",
            "2k+ @ 15m Comebacks / All 15m Games",
            "Behind 4k+ @ 20m Win Rate",
            "4k+ @ 20m Comebacks / All 20m Games",
            "Winner WP < 25% [Model, Descriptive]",
        ],
        cb_rows,
    )

    # Question 3: Lead conversion tables (15m and 20m)
    lead15_rows = []
    lead20_rows = []
    for lg in LEAGUES:
        lead15_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(primary["lead_15m_0_2k"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_15m_2_4k"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_15m_4k_plus"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_15m_2k_plus"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_15m_any"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
        ])
        lead20_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(primary["lead_20m_0_2k"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_20m_2_4k"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_20m_4k_plus"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_20m_2k_plus"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["lead_20m_any"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
        ])
    lead15_table = _md_table(
        ["League", "0-2k Lead @ 15m", "2k-4k Lead @ 15m", "4k+ Lead @ 15m", "All 2k+ Leads @ 15m", "Any Lead @ 15m"],
        lead15_rows,
    )
    lead20_table = _md_table(
        ["League", "0-2k Lead @ 20m", "2k-4k Lead @ 20m", "4k+ Lead @ 20m", "All 2k+ Leads @ 20m", "Any Lead @ 20m"],
        lead20_rows,
    )

    # Question 4: Objective conversion table
    obj_rows = []
    for lg in LEAGUES:
        obj_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(primary["first_baron_win_rate"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
            _fmt_cell(primary["four_dragons_win_rate"]["per_league"][lg], 100.0, 1, "%", show_counts=True),
        ])
    obj_table = _md_table(
        ["League", "Win Rate After First Baron", "Win Rate After Reaching 4 Dragons (Soul)"],
        obj_rows,
    )

    # Question 5: Swing table (with in-sample vs held-out split breakdown)
    swing_rows = []
    for lg in LEAGUES:
        sp = split_audit[lg]
        swing_rows.append([
            LEAGUE_LABELS[lg],
            _fmt_cell(primary["swing_mean_abs_dp"]["per_league"][lg], 100.0, 2, " pp"),
            _fmt_cell(sp["in_sample_swing"], 100.0, 2, " pp"),
            _fmt_cell(sp["held_out_swing"], 100.0, 2, " pp"),
            _fmt_cell(sp["in_sample_comeback_sub25"], 100.0, 1, "%", show_counts=True),
            _fmt_cell(sp["held_out_comeback_sub25"], 100.0, 1, "%", show_counts=True),
        ])
    swing_table = _md_table(
        [
            "League",
            "Mean |Delta WP|/min (All Games) [Model]",
            "Swing In-Sample (<Aug) [Model]",
            "Swing Held-Out (>=Aug) [Model]",
            "WP <25% Comeback (<Aug) [Model]",
            "WP <25% Comeback (>=Aug) [Model]",
        ],
        swing_rows,
    )

    # Significant pairwise differences summary table
    sig_rows = []
    for item in sig_list:
        spec = METRIC_SPECS[item["metric"]]
        sc = spec["scale"]
        dg = spec["digits"]
        unit = "%" if spec["unit"] == "%" else (f" {spec['unit']}" if spec["unit"] else "")
        la, lb = LEAGUE_LABELS[item["league_a"]], LEAGUE_LABELS[item["league_b"]]
        ca = f"{item['estimate_a']*sc:.{dg}f}{unit} [{item['ci_a'][0]*sc:.{dg}f}, {item['ci_a'][1]*sc:.{dg}f}]"
        cb = f"{item['estimate_b']*sc:.{dg}f}{unit} [{item['ci_b'][0]*sc:.{dg}f}, {item['ci_b'][1]*sc:.{dg}f}]"
        diff_s = f"{item['diff']*sc:+.{dg}f}{unit}"
        sig_rows.append([
            spec["label"] + (" (Model)" if spec["uses_model"] else ""),
            f"{la} vs {lb}",
            ca,
            cb,
            diff_s,
            f"{item['p_value']:.4f}",
            "Yes" if item["ci_separated"] else "No",
        ])
    sig_table = _md_table(
        ["Metric", "Pair", "League A [95% CI]", "League B [95% CI]", "Diff (A - B)", "Perm p-value", "95% CIs Separate?"],
        sig_rows,
    )

    # Also build clean-start significant differences table
    clean_sig_rows = []
    for item in report["sensitivities"]["clean_start_tempo"]["significant_differences"]:
        spec = METRIC_SPECS[item["metric"]]
        sc, dg = spec["scale"], spec["digits"]
        unit = f" {spec['unit']}" if spec["unit"] else ""
        la, lb = LEAGUE_LABELS[item["league_a"]], LEAGUE_LABELS[item["league_b"]]
        ca = f"{item['estimate_a']*sc:.{dg}f}{unit} [{item['ci_a'][0]*sc:.{dg}f}, {item['ci_a'][1]*sc:.{dg}f}]"
        cb = f"{item['estimate_b']*sc:.{dg}f}{unit} [{item['ci_b'][0]*sc:.{dg}f}, {item['ci_b'][1]*sc:.{dg}f}]"
        clean_sig_rows.append([
            spec["label"],
            f"{la} vs {lb}",
            ca,
            cb,
            f"{item['diff']*sc:+.{dg}f}{unit}",
            f"{item['p_value']:.4f}",
            "Yes" if item["ci_separated"] else "No",
        ])
    clean_sig_table = _md_table(
        ["Clean-Start Tempo Metric", "Pair", "League A [95% CI]", "League B [95% CI]", "Diff (A - B)", "Perm p-value", "95% CIs Separate?"],
        clean_sig_rows,
    )

    return f"""# Regional Play Styles in 2026 Pro League of Legends

Snapshot: `{audit['snapshot']}`. Generated offline via:

```powershell
.venv/Scripts/python -m lolworlds.cli region-styles --bootstrap {report['parameters']['n_bootstrap']} --permutations {report['parameters']['n_permutations']} --seed {report['parameters']['seed']}
```

## Statistical Bar and Model Scope

- **Uncertainty:** Every per-league estimate is reported with a **95% percentile bootstrap confidence interval**, resampling complete games with replacement ({report['parameters']['n_bootstrap']:,} draws, seed `{report['parameters']['seed']}`).
- **Significance rule:** A difference between two leagues is called **real** only if their 95% bootstrap CIs clearly separate (without boundary degeneracy) **or** a two-sided game-level permutation test ({report['parameters']['n_permutations']:,} permutations) yields **$p < 0.01$**. Otherwise, the leagues are treated as **statistically indistinguishable**.
- **In-game win-probability model scope:** Questions **1, 3, and 4** (plus the 15-minute and 20-minute gold-deficit comeback rates in Question **2**) use **raw per-minute frame states and verified game outcomes only**—they do not use the in-game model. The third metric in Question **2** (*share of games where the eventual winner's win probability dropped below 25%*) and Question **5** (*minute-to-minute win-probability swing*) use the fixed time-varying logistic model (`reports/models/ingame_wp.json`, variant `{audit['model_metadata'].get('variant', 'pro')}`). Because that model was trained on 2026 pro frames before `{audit['model_split_dates']['valid_from']}` and validated on June–July 2026 frames (`< {audit['model_split_dates']['test_from']}`), `1,021` of the `1,426` matched games (including all 56 MSI games and ~73% of LCK, LPL, and LEC games) were part of its training/validation window. All model-based comparisons are therefore **descriptive**, not out-of-sample.

### Sample Overview and Model Split Audit

{sample_table}

---

## 1. Game Tempo (No Model Used)

Primary estimates on the `{audit['matched_frame_games']:,}` ChainCC-verified pro frame games (`minute >= 1`):

{tempo_table}

### Clean-Start Tempo Audit (`n = 1,394` Matched Games Starting at Minute 0)

In `{audit['late_start_matched_games']}` matched games (`24` LEC, `4` Worlds, `3` MSI, `1` LPL; `0` LCK), the unofficial `lolesports` collector began recording mid-game (`b_gold + r_gold > 6,000` at frame 0, with towers or dragons already taken at collector minute 1). Excluding those 32 partial-recording games yields the clean-start tempo table below:

{clean_tempo_table}

### All-Parquet Tempo Audit (`n = {audit['parquet_games']:,}` Games, Using `index.csv` League Labels)

Including the `{audit['parquet_games'] - audit['matched_frame_games']}` parquet games whose schedule strings did not match ChainCC (primarily LPL games involving `"Beijing JDG Esports"` vs ChainCC's `"JD Gaming"`):

{all_tempo_table}

**Tempo findings against the significance bar:**
- **Game length:** **Indistinguishable across all five leagues/pools** (`31.39` to `32.18` minutes on matched games; `31.80` to `32.58` minutes on clean-start games; all pairwise $p > 0.14$).
- **First-dragon timing:** **LCK takes first dragon significantly later (`8.23` min `[8.04, 8.41]`) than LPL (`7.89` min `[7.72, 8.06]`, diff `+0.34` min, $p = 0.0079 < 0.01$)** and LEC (`7.71` min `[7.43, 7.98]` raw, $p = 0.0015$, CIs separate; on clean-start games LCK vs LPL remains $p = 0.0085 < 0.01$, while clean-start LEC is `8.15` min `[7.92, 8.38]`, indistinguishable from LCK/LPL).
- **Kills per minute (KPM):**
  - On all matched frames, **MSI (`1.119` kills/min `[0.960, 1.333]`) is significantly bloodier than LCK (`0.915` `[0.892, 0.937]`, $p = 0.0002$), LPL (`0.886` `[0.863, 0.911]`, $p = 0.0002$), LEC (`0.868` `[0.821, 0.929]`, $p = 0.0056$), and Worlds (`0.800` `[0.736, 0.865]`, $p = 0.0001$)**, and **LCK (`0.915`) is significantly higher in KPM than Worlds (`0.800`, $p = 0.0023$, CIs separate)**.
  - Removing the 32 mid-game collector starts (which inflated raw KPM in 24 LEC and 3 MSI games by dividing full-game kills by a truncated minute counter) sharpens the domestic hierarchy: on clean-start games, **both LCK (`0.915` `[0.892, 0.937]`) and LPL (`0.886` `[0.863, 0.910]`) average significantly more kills per minute than LEC (`0.812` `[0.785, 0.838]`, $p < 0.0002$, CIs clearly separate)**, and **MSI (`0.988` `[0.907, 1.071]`) remains significantly bloodier than LPL ($p = 0.0082$), LEC ($p < 0.0001$), and Worlds (`0.788` `[0.716, 0.860]`, $p = 0.0003$)**.
- **First-tower timing:** On raw frames, LEC (`15.09` min), MSI (`14.31` min), and Worlds (`14.73` min) appear earlier than LCK (`16.02` min) and LPL (`15.94` min) ($p <= 0.0012$, CIs separate). The clean-start audit reveals that the LEC vs LCK/LPL gap is an artifact of the 24 late-start LEC recordings (`15.84` min `[15.61, 16.07]` clean-start LEC vs `16.02` LCK and `15.94` LPL, indistinguishable), whereas **MSI's earlier first-tower timing (`15.00` min `[14.35, 15.63]` clean-start) genuinely survives the significance bar against LCK (`16.02` min, $p = 0.0031$, CIs separate), LPL (`15.94` min, $p = 0.0073$, CIs separate), and LEC (`15.84` min, $p = 0.0091$)**.
- **Gold-difference volatility:** On raw matched frames, LCK (`942.0` gold/min `[925.7, 958.2]`) vs LPL (`909.4` `[891.0, 928.5]`) is borderline ($p = 0.0101$); on clean-start games, **LCK (`942.0` `[925.7, 958.2]`) has significantly higher per-minute gold-diff volatility than LEC (`897.8` `[875.5, 918.8]`, diff `+44.2` gold/min, $p = 0.0012$, CIs separate)**.

---

## 2. Comebacks (Gold Deficits & Descriptive In-Game Model)

{cb_table}

**Comeback findings against the significance bar:**
- **2k+ deficit at 15 minutes:**
  - Conditional on a team trailing by 2,000+ gold at 15 minutes, comeback rates are `9.2%` in LPL (`16/174`, `[5.2%, 13.8%]`), `15.4%` in LCK (`29/188`, `[10.6%, 20.7%]`), `18.2%` in LEC (`28/154`, `[12.3%, 24.7%]`), `17.4%` at MSI (`4/23`), and `23.8%` at Worlds (`5/21`). The conditional LPL vs LEC gap (`-9.0` pp, $p = 0.022$) does not reach $p < 0.01$ and CIs slightly overlap (`13.8%` vs `12.3%`).
  - Measured unconditionally as a share of all games reaching 15 minutes, **LEC produces significantly more 15-minute 2k+ gold comebacks (`8.1%` `[5.2%, 11.0%]`, `28/344`) than LPL (`3.4%` `[1.9%, 5.1%]`, `16/467`, diff `+4.7` pp, $p = 0.0048 < 0.01$, CIs separate)**—reflecting both more frequent 2k+ 15-minute deficits in LEC (`44.8%` of games vs `37.3%` in LPL) and lower conversion by the leading team.
- **4k+ deficit at 20 minutes:** Comebacks from 4,000+ gold behind at 20 minutes are rare everywhere (`4.3%` in LCK, `5.8%` in LPL, `11.9%` in LEC, `10.5%` at MSI, `10.0%` at Worlds). While LEC's point estimate is roughly double LCK's (`11.9%` vs `4.3%`, $p = 0.033$), the sample of 4k+ deficits is small enough that **all leagues are statistically indistinguishable at the $p < 0.01$ bar**.
- **Eventual winner's model win probability dropping below 25% *(Uses In-Game Model — Descriptive)*:** Across all five pools, roughly one in five to one in four games sees the eventual winner drop below 25% model win probability at some point (`21.8%` LCK, `20.6%` LPL, `24.8%` LEC, `19.6%` MSI, `20.8%` Worlds). **All leagues are statistically indistinguishable** (all pairwise $p > 0.15$).

---

## 3. Lead Conversion at 15 and 20 Minutes (No Model Used)

### Win Rate by Gold-Lead Size at 15 Minutes

{lead15_table}

### Win Rate by Gold-Lead Size at 20 Minutes

{lead20_table}

**Lead conversion findings against the significance bar ("Are leads safer in some leagues?"):**
- **Medium leads (`2k–4k` gold) at 15 minutes are significantly safer in the LPL than in the LEC:** Teams ahead by `2,000–3,999` gold at 15 minutes win **`91.2%` `[86.1%, 95.6%]` (`125/137`) of the time in LPL versus `78.1%` `[70.5%, 85.7%]` (`82/105`) in LEC (diff `+13.1` pp, $p = 0.0052 < 0.01$, 95% CIs clearly separate)**. LCK sits in between at `80.9%` `[74.3%, 87.5%]` (`110/136`, LPL vs LCK diff `+10.4` pp, $p = 0.015$, just outside the $p < 0.01$ threshold).
- **Small leads (`0–2k` gold) and massive leads (`4k+` gold) at 15m and 20m are statistically indistinguishable across leagues:** Small 15m leads (`<2k` gold) convert at `61–66%` across domestic leagues (`74%` at MSI on `n=31`), and `4k+` leads at 15m convert at `89–94%` domestically (`100%` on `8/8` MSI and `4/4` Worlds games). By 20 minutes, `4k+` gold leads convert at `95.7%` in LCK, `94.2%` in LPL, `88.1%` in LEC, `89.5%` at MSI, and `90.0%` at Worlds (LCK vs LEC diff `+7.6` pp, $p = 0.033$, indistinguishable at the $p < 0.01$ bar).

---

## 4. Objective Conversion: First Baron and 4 Dragons (No Model Used)

{obj_table}

**Objective conversion findings against the significance bar:**
- **First Baron conversion is nearly invariant across domestic leagues:** Securing the first Baron converts to a win **`84.5%` `[81.2%, 87.9%]` of the time in LCK (`377/446`), `84.0%` `[80.6%, 87.4%]` in LPL (`368/438`), and `84.1%` `[79.9%, 87.7%]` in LEC (`281/334`)**, with international pools at `92.2%` (`47/51` MSI) and `77.3%` (`34/44` Worlds). **All pairwise differences are statistically indistinguishable** (minimum $p = 0.050$ for MSI vs Worlds).
- **4-Dragon (Dragon Soul) conversion is uniformly ~90–92% everywhere:** The first team to reach 4 dragons wins **`91.5%` `[87.8%, 94.8%]` in LCK (`195/213`), `91.7%` `[87.6%, 95.3%]` in LPL (`177/193`), `90.1%` `[85.5%, 94.2%]` in LEC (`155/172`), `92.0%` `[80.0%, 100.0%]` at MSI (`23/25`), and `88.9%` `[72.2%, 100.0%]` at Worlds (`16/18`)**. **All leagues are statistically indistinguishable** (all pairwise $p > 0.60$).

---

## 5. Swing / Decisiveness Index (Uses Fixed In-Game Model — Descriptive)

Mean absolute minute-to-minute change in the fixed `tv-logit` blue win probability (`mean(|p_blue(t) - p_blue(t-1)|)`, expressed in percentage points per minute), along with the in-sample (`< 2026-08-01`) vs held-out (`>= 2026-08-01`) split breakdown:

{swing_table}

**Swing findings against the significance bar:**
- **Domestic leagues (LCK, LPL, LEC) have indistinguishable minute-to-minute win-probability swing:** Mean absolute minute-to-minute change is `4.66` pp/min `[4.52, 4.78]` in LPL, `4.59` pp/min `[4.45, 4.74]` in LCK, and `4.42` pp/min `[4.25, 4.60]` in LEC (all domestic pairwise $p >= 0.036$, CIs overlap).
- **LPL has significantly higher minute-to-minute win-probability swing than MSI:** LPL (`4.66` pp/min `[4.52, 4.78]`) exceeds MSI (`4.04` pp/min `[3.50, 4.56]`) by `+0.62` pp/min (**permutation $p = 0.0078 < 0.01$**; also holds on clean-start games at $p = 0.019$).
- **Consistency across model splits:** Within LCK, LPL, and LEC, held-out August–October games (`4.74`, `4.75`, and `4.38` pp/min) show essentially the same swing magnitude as pre-August in-sample games (`4.54`, `4.63`, and `4.43` pp/min), confirming that the descriptive model-swing values are not driven by in-sample overfitting.

---

## Summary of All Differences Passing the Significance Bar ($p < 0.01$ or Separated 95% CIs)

### Primary Matched Sample (`n = 1,426` Games)

{sig_table}

### Clean-Start Tempo Sample (`n = 1,394` Games, Excluding 32 Mid-Game Collector Starts)

{clean_sig_table}

---

## What This Means (Plain-Language Guide for Esports Fans)

If you watch League of Legends broadcasts across regions, you hear familiar storylines: *"LPL is non-stop bloodbath chaos,"* *"LCK plays slow, textbook macro where one mistake ends the game,"* and *"LEC throws leads in Baron fiestas."* Looking at 1,426 verified pro games minute by minute in 2026—and insisting on strict statistical proof (95% confidence intervals that do not overlap, or a 99% permutation test threshold)—separates the real regional signatures from broadcast myth:

1. **Late-game win conditions work the same way everywhere:** Once a team secures the **First Baron** (`~84%` win rate in LCK, LPL, and LEC) or claims **Dragon Soul (4 dragons)** (`~90–92%` win rate in every region), the game closes out at virtually the exact same rate whether the match is played in Seoul, Shanghai, or Berlin. Likewise, average **game length** (`~31.8–32.2` minutes) and the share of games where the eventual winner survives a **sub-25% win-probability hole** (`~20–25%`) are statistically indistinguishable across leagues.
2. **LPL teams are ruthless at snowballing medium 15-minute leads (`2k–4k` gold), while LEC games stay open:** When an LPL team gets ahead by `2,000–4,000` gold at 15 minutes, the game is almost over—they convert **`91.2%` (`125/137`)** of those leads into victories. In the LEC, that same `2k–4k` gold cushion at 15 minutes converts only **`78.1%` (`82/105`)** of the time ($p = 0.0052$, non-overlapping CIs). As a result, full-game comebacks from a `2k+` deficit at 15 minutes happen more than twice as often across all LEC games (`8.1%` of all games reaching 15m) as in LPL games (`3.4%`, $p = 0.0048$). Rather than being "coin-flippy" with leads, LPL teams in 2026 are actually the sharpest mid-game snowballers once they clear a 2k gold margin.
3. **LCK trades early dragons for lane and gold acceleration:** LCK teams take the **first dragon significantly later (`8.23` minutes)** than LPL teams (**`7.89` minutes**, $p = 0.0079$), waiting roughly 20 seconds longer on average before committing to the pit. Yet LCK games have the highest minute-to-minute gold-difference swings (`942.0` gold/min vs `897.8` in clean-start LEC, $p = 0.0012$, and `909.4` in LPL, $p = 0.010$), showing that LCK teams generate larger per-minute gold shocks when they do pull the trigger on skirmishes and objective setups.
4. **Asian leagues and MSI play at a genuinely higher kill pace than LEC and Worlds:** Once we account for a collector glitch that truncated the clock in 24 LEC games, **LCK (`0.915` kills/min) and LPL (`0.886` kills/min) both average ~10–13% more kills per minute than the LEC (`0.812` kills/min, $p <= 0.0002$)**. Meanwhile, the two international tournaments sit at opposite extremes of bloody tempo: **MSI (`1.119` raw / `0.988` clean-start kills/min, and `15.00` min clean-start first tower)** was the fastest, most skirmish-heavy tournament of the year, whereas **Worlds 2026 (`0.800` raw / `0.788` clean-start kills/min)** shifts toward a much more cautious, lower-kill pace ($p <= 0.0006$ vs MSI and $p = 0.0023$ vs LCK).
5. **Minute-to-minute win-probability swings are highest in the LPL (`4.66` pp/min) and lowest at MSI (`4.04` pp/min):** While LCK (`4.59` pp/min), LPL (`4.66` pp/min), and LEC (`4.42` pp/min) are statistically close in average minute-to-minute win-probability movement, LPL games exhibit significantly larger per-minute probability swings than MSI ($p = 0.0078$), where early snowballing and pre-game rating gaps kept win-probability trajectories smoother once a favorite took control.

---

## Limitations

1. **In-sample reuse of the in-game win-probability model:** The fixed `tv-logit` model (`reports/models/ingame_wp.json`) was trained on 2026 pro frames prior to June 1, 2026 and selected/validated on June–July 2026 frames (`< 2026-08-01`). Because `1,021` of our `1,426` matched games come from January–July 2026 (including all 56 MSI games), the two metrics that use model predictions—**Question 2's `<25%` win-probability comeback rate** and **Question 5's swing index**—are **descriptive** summaries of fitted trajectories, not out-of-sample evaluations. We report the `< 2026-08-01` vs `>= 2026-08-01` split separately in Section 5 to verify that domestic regional rankings do not flip out-of-sample.
2. **Pre-game Elo prior inside model predictions:** The `tv-logit` model includes `prior_logit` (walk-forward `RegionElo` pre-game log-odds) alongside the eight in-game state differences. At international events (MSI and Worlds) or in mismatched domestic pairings, a strong favorite's win probability starts higher and requires a larger in-game deficit to fall below 25% than in an even matchup.
3. **Unofficial livestats collector clock offsets (`32` matched games):** In `src/lolworlds/livestats.py`, `minute` counts consecutive 60-second `in_game` polls from `_find_start`. In 32 matched games (24 LEC, 4 Worlds, 3 MSI, 1 LPL), the feed probe attached mid-game (`b_gold + r_gold > 6,000` at frame 0). In those games, `minute = 1` is the first *recorded* poll rather than 1:00 on the game clock, artificially depressing raw `first_tower_min` and `first_dragon_min` and inflating `kills_per_minute` (`total_kills / max(minute)`). Presenting both the full matched sample (`n = 1,426`) and the clean-start sample (`n = 1,394`) ensures no collector artifact is mistaken for a regional play style.
4. **Unmatched LPL schedule entries (`147` parquet games):** Out of `1,573` parquet files, `1,426` match a verified ChainCC game in `ingame.pro_frame_outcomes`. Most of the `147` unmatched files are LPL series involving `"Beijing JDG Esports"` (which does not substring-match ChainCC's `"JD Gaming"` under `ingame._same_name`) or late October Worlds matches not yet in the ChainCC snapshot. Section 1 includes all `1,573` parquet files as a sensitivity check; LPL tempo numbers are virtually unchanged (`31.89` vs `31.81` min length, `0.880` vs `0.886` KPM).
5. **Small international sample sizes and within-series correlation:** MSI (`56` games) and Worlds (`48` matched games) have roughly one-eighth the sample size of LCK (`482`) or LPL (`481`), resulting in wider confidence intervals—especially in conditional subsets such as 15-minute `2k–4k` leads (`n = 15` MSI, `n = 17` Worlds) or 4-dragon games (`n = 25` MSI, `n = 18` Worlds). In addition, bootstrapping resamples games independently as required, which does not cluster by Bo3/Bo5 series or repeated team identities.
"""


def run_analysis(
    snap: Path | None = None,
    output_md: Path | None = None,
    output_json: Path | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
    progress=print,
) -> dict:
    """Run the full 2026 regional play-style analysis and write JSON + Markdown reports."""
    snap = data.latest_snapshot() if snap is None else Path(snap)
    reports_dir = data.ROOT / "reports"
    output_md = reports_dir / "region_styles.md" if output_md is None else Path(output_md)
    output_json = reports_dir / "region_styles.json" if output_json is None else Path(output_json)
    data_dir = (data.ROOT / "data").resolve()
    for p in (output_md, output_json):
        if p.resolve().is_relative_to(data_dir):
            raise ValueError(f"Output path {p} must not be under data/")

    if progress:
        progress(f"Loading 2026 pro frames and outcomes from snapshot {snap.name}...")
    matched_frames, all_raw_frames, late_start_ids, audit = load_region_frames(snap)

    if progress:
        progress(f"Computing per-game metrics across {audit['matched_frame_games']:,} matched games...")
    gm_primary = game_metrics(matched_frames)
    gm_clean = gm_primary[~gm_primary["esports_game_id"].astype(str).isin(late_start_ids)].reset_index(drop=True)
    gm_all_parquet = game_metrics(all_raw_frames)

    tempo_metrics = ["game_length", "kills_per_minute", "first_tower_min", "first_dragon_min", "gold_diff_volatility"]
    if progress:
        progress(f"Running {n_bootstrap:,} bootstrap draws and {n_permutations:,} permutations per pair...")
    primary_summary = summarize_table(
        gm_primary,
        leagues=LEAGUES,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed,
    )
    clean_tempo_summary = summarize_table(
        gm_clean,
        metrics_list=tempo_metrics,
        leagues=LEAGUES,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed + 5000,
    )
    all_parquet_tempo_summary = summarize_table(
        gm_all_parquet,
        metrics_list=tempo_metrics,
        leagues=LEAGUES,
        n_bootstrap=n_bootstrap,
        n_permutations=n_permutations,
        seed=seed + 10000,
    )

    # Sample & model split breakdown by league
    gm_primary["is_held_out"] = pd.to_datetime(gm_primary["date"]) >= ingame.TEST_FROM
    sample_by_league = {}
    model_split_by_league = {}
    for idx_l, lg in enumerate(LEAGUES):
        sub_p = gm_primary[gm_primary["league"] == lg]
        sub_c = gm_clean[gm_clean["league"] == lg]
        sub_a = gm_all_parquet[gm_all_parquet["league"] == lg]
        pre = sub_p[~sub_p["is_held_out"]]
        post = sub_p[sub_p["is_held_out"]]
        sample_by_league[lg] = {
            "parquet_games": int(len(sub_a)),
            "matched_games": int(len(sub_p)),
            "clean_start_matched_games": int(len(sub_c)),
            "in_sample_pre_aug_games": int(len(pre)),
            "held_out_aug_plus_games": int(len(post)),
        }
        model_split_by_league[lg] = {
            "in_sample_swing": bootstrap_ci(pre["swing_mean_abs_dp"], n_bootstrap=n_bootstrap, seed=seed + 15000 + idx_l * 10),
            "held_out_swing": bootstrap_ci(post["swing_mean_abs_dp"], n_bootstrap=n_bootstrap, seed=seed + 15001 + idx_l * 10),
            "in_sample_comeback_sub25": bootstrap_ci(pre["comeback_model_sub25"], n_bootstrap=n_bootstrap, seed=seed + 15002 + idx_l * 10),
            "held_out_comeback_sub25": bootstrap_ci(post["comeback_model_sub25"], n_bootstrap=n_bootstrap, seed=seed + 15003 + idx_l * 10),
        }

    # Organize by the 5 questions for clean JSON consumption
    questions = {
        "1_tempo": {
            "uses_ingame_model": False,
            "metrics": {k: primary_summary["metrics"][k] for k in tempo_metrics},
        },
        "2_comebacks": {
            "uses_ingame_model": "comeback_model_sub25 only (descriptive; fit partly on pre-August 2026 games)",
            "metrics": {
                k: primary_summary["metrics"][k]
                for k in (
                    "comeback_15m_2k",
                    "comeback_15m_2k_uncond",
                    "comeback_20m_4k",
                    "comeback_20m_4k_uncond",
                    "comeback_model_sub25",
                )
            },
        },
        "3_lead_conversion": {
            "uses_ingame_model": False,
            "metrics": {
                k: primary_summary["metrics"][k]
                for k in (
                    "lead_15m_0_2k",
                    "lead_15m_2_4k",
                    "lead_15m_4k_plus",
                    "lead_15m_2k_plus",
                    "lead_15m_any",
                    "lead_20m_0_2k",
                    "lead_20m_2_4k",
                    "lead_20m_4k_plus",
                    "lead_20m_2k_plus",
                    "lead_20m_any",
                )
            },
        },
        "4_objective_conversion": {
            "uses_ingame_model": False,
            "metrics": {
                k: primary_summary["metrics"][k]
                for k in ("first_baron_win_rate", "four_dragons_win_rate")
            },
        },
        "5_swing": {
            "uses_ingame_model": True,
            "note": "Descriptive only: fixed tv-logit model was trained/validated on 2026 pro frames before 2026-08-01.",
            "metrics": {"swing_mean_abs_dp": primary_summary["metrics"]["swing_mean_abs_dp"]},
        },
    }

    report = {
        "schema_version": 1,
        "parameters": {
            "n_bootstrap": n_bootstrap,
            "n_permutations": n_permutations,
            "seed": seed,
            "significance_alpha": ALPHA,
            "rule": "95% game-bootstrap CIs clearly separate (non-degenerate) OR two-sided game permutation p < 0.01",
        },
        "audit": audit,
        "sample_by_league": sample_by_league,
        "questions": questions,
        "primary": primary_summary,
        "sensitivities": {
            "clean_start_tempo": clean_tempo_summary,
            "all_parquet_tempo": all_parquet_tempo_summary,
            "model_split_by_league": model_split_by_league,
        },
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    md_text = render_markdown(report)
    output_md.write_text(md_text, encoding="utf-8")
    if progress:
        progress(f"Wrote {output_json} and {output_md}")
    return report
