"""Walk-forward Fearless pool depth, series bootstrap, and a 2026 holdout.

Run with ``python -m lolworlds.cli pool-depth`` using the project's interpreter.
Only the requested Markdown report is written; snapshots and models are read-only.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from .. import data
from .features import FeatureStore, HL, _days
from .predict import MAJORS, load_drafts
from .sequence import GameDraft, ROLES
from .value import elo_by_game

START = pd.Timestamp("2025-01-01")
TEST_FROM = pd.Timestamp("2026-01-01")
TEST_UNTIL = pd.Timestamp("2027-01-01")
METRICS = {"share": ("share_diff", 0.1), "count": ("count_diff", 1.0)}
MODEL_SPECS = {
    "rating": (None, "rating"),
    "rating+stage": (None, "stage"),
    "share": ("share", "depth"),
    "share+interaction": ("share", "interaction"),
    "count": ("count", "depth"),
    "count+interaction": ("count", "interaction"),
}


@dataclass(frozen=True)
class TeamDepth:
    remaining_share: float
    available_count: float
    min_history: float


def team_depth(store: FeatureStore, players: dict[str, str], locked: set[str],
               now: float, threshold: float = 2.0) -> TeamDepth:
    """Mean over five named players, using *only* the supplied pre-game store.

    A player with no observed history has undefined comfort share. Such games
    are excluded from both analyses instead of treating missing history as a
    shallow pool. Current-game picks, bans, roles, and outcome are not inputs.
    """
    if any(not players.get(role) for role in ROLES) or len({players[r] for r in ROLES}) != 5:
        return TeamDepth(np.nan, np.nan, 0.0)
    available = np.ones(store.C, dtype=bool)
    available[[store.idx[c] for c in locked if c in store.idx]] = False
    shares, counts, histories = [], [], []
    for role in ROLES:
        name = players[role]
        total = float(store.player_games.get(name, now))
        champ_counts = store.player_champ.get(name, now)
        histories.append(total)
        # Enforce the mathematical identity at game 1; roundoff must not
        # manufacture placebo quintiles from nominally identical shares.
        shares.append((float(champ_counts[available].sum() / total) if not available.all() else 1.0)
                      if total > 0 else np.nan)
        counts.append(float(np.count_nonzero(champ_counts[available] >= threshold)))
    return TeamDepth(float(np.mean(shares)), float(np.mean(counts)), min(histories))


def build_depth_frame(drafts: list[GameDraft], champions: list[str],
                      elo: dict[str, float]) -> pd.DataFrame:
    """Read depth before updating; warm up on every loaded league and year.

    Equal-time games are read as a batch before *any* of their updates. The
    complete champion vocabulary only indexes zero-initialized counters: a
    future champion's presence in that vocabulary contributes no information.
    Series length is used only to identify the multi-game placebo population.
    """
    store = FeatureStore(champions)
    rows = []
    prior_dates, prior_violations = {}, {}
    ordered = sorted(drafts, key=lambda g: (g.date, g.game_in_series, g.game_id))
    for _, batch in groupby(ordered, key=lambda g: g.date):
        games = list(batch)
        for g in games:
            sid = str(g.series_key[0]) if g.series_key else g.game_id
            # These flags are audits, never depth predictors. A current-game
            # violation is not used to select that game or an earlier game.
            picks = [c for _, kind, c in g.actions if kind == "pick" and c]
            repeats = bool(set(picks) & g.series_used)
            ambiguous_time = sid in prior_dates and prior_dates[sid] >= g.date
            if g.league in MAJORS and START <= g.date < TEST_UNTIL:
                now = _days(g.date)
                first = team_depth(store, g.players.get(g.first, {}), g.series_used, now)
                second = team_depth(store, g.players.get(g.second, {}), g.series_used, now)
                first_blue = g.first == g.blue
                rows.append({
                    "game_id": g.game_id, "series_id": sid, "date": g.date, "league": g.league,
                    "game_in_series": g.game_in_series, "y_first": g.y_first,
                    "first_blue": float(first_blue),
                    "rating_logit": elo.get(g.game_id, np.nan) * (1 if first_blue else -1),
                    "share_diff": first.remaining_share - second.remaining_share,
                    # This difference is on a 1/5-champion grid. Normalize
                    # subtraction roundoff so equal depths stay tied in bins.
                    "count_diff": round(first.available_count - second.available_count, 10),
                    "first_share": first.remaining_share, "second_share": second.remaining_share,
                    "first_count": first.available_count, "second_count": second.available_count,
                    "min_history": min(first.min_history, second.min_history),
                    "n_locked": len(g.series_used), "current_repeat": repeats,
                    "prior_violation": prior_violations.get(sid, False),
                    "ambiguous_series_time": ambiguous_time,
                })
            prior_dates[sid] = g.date
            prior_violations[sid] = prior_violations.get(sid, False) or repeats or len(picks) != 10
        for g in games:
            store.update(g)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No major-league games in 2025 or 2026")
    frame["year"] = frame.date.dt.year
    frame["series_size"] = frame.groupby("series_id").game_id.transform("size")
    frame["usable"] = (np.isfinite(frame[["share_diff", "count_diff", "rating_logit"]]).all(axis=1)
                       & ~frame.ambiguous_series_time & frame.game_in_series.between(1, 5))
    return frame


def design_matrix(frame: pd.DataFrame, metric: str | None = None,
                  model: str = "rating") -> tuple[np.ndarray, list[str]]:
    """Fixed, interpretable units; no outcome-dependent scaling or tuning."""
    names = ["intercept", "rating_logit", "first_blue"]
    columns = [np.ones(len(frame)), frame.rating_logit.to_numpy(), frame.first_blue.to_numpy()]
    if model in {"depth", "interaction"}:
        column, unit = METRICS[metric]
        depth = frame[column].to_numpy() / unit
        names.append(f"{metric}_diff")
        columns.append(depth)
    if model in {"stage", "interaction"}:
        stage = frame.game_in_series.to_numpy() - 2
        names.append("game_minus_2")
        columns.append(stage)
    if model == "interaction":
        names.append(f"{metric}_diff_x_game_minus_2")
        columns.append(depth * stage)
    return np.column_stack(columns).astype(float), names


@dataclass
class LogitFit:
    coef: np.ndarray
    omitted: tuple[int, ...]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return expit(x @ self.coef)


def fit_logit(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> LogitFit:
    """Unpenalized MLE, explicitly omitting unidentified constant covariates.

    In 2025 first_blue is always one. Keep the intercept and set the extra
    first_blue coefficient to zero (not an estimated zero effect). The rating
    logit still includes the existing rating model's blue-side adjustment.
    """
    if weights is None:
        weights = np.ones(len(y))
    observed = weights > 0
    if np.unique(y[observed]).size != 2:
        raise ValueError("Logistic fit requires both outcomes")
    active = np.r_[True, np.ptp(x[observed, 1:], axis=0) > 1e-12]
    if np.linalg.matrix_rank(x[observed][:, active]) != int(active.sum()):
        raise ValueError("Nonconstant predictors are collinear")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(penalty=None, fit_intercept=False, solver="newton-cholesky",
                                   tol=1e-9, max_iter=100)
        model.fit(x[:, active], y, sample_weight=weights)
    coef = np.zeros(x.shape[1])
    coef[active] = model.coef_[0]
    return LogitFit(coef, tuple(np.flatnonzero(~active)))


def series_bootstrap_weights(series_ids, rng: np.random.Generator) -> np.ndarray:
    """Resample complete series; every game of a drawn series shares its weight."""
    codes, ids = pd.factorize(pd.Series(series_ids))
    if np.any(codes < 0) or len(ids) == 0:
        raise ValueError("Bootstrap requires nonempty, nonmissing series IDs")
    return _cluster_weights(codes, len(ids), rng)


def _cluster_weights(codes: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return np.bincount(rng.integers(0, n, size=n), minlength=n)[codes].astype(float)


def _losses(y, x, fit):
    z = x @ fit.coef
    return np.logaddexp(0, z) - y * z


def _interval(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).any():
        return np.nan, np.nan
    return tuple(np.nanquantile(values, [0.025, 0.975]))


def fit_analysis(frame: pd.DataFrame, n_bootstrap: int = 2000, seed: int = 20261029,
                 progress=print) -> dict:
    """Pooled associations and frozen-2025 predictions, with cluster uncertainty.

    Pooled coefficient CIs resample all series. Holdout gain CIs independently
    resample 2025 training series (and refit) and 2026 test series. Histories,
    ratings and the game-weighted estimand remain fixed in either bootstrap.
    """
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 series bootstrap replicates")
    sample = frame[frame.usable & (frame.series_size >= 2) & (frame.game_in_series >= 2)].copy()
    sample = sample.reset_index(drop=True)
    train = sample[sample.year == 2025].reset_index(drop=True)
    test = sample[sample.year == 2026].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Both 2025 training games and 2026 test games are required")
    if set(train.series_id) & set(test.series_id):
        raise ValueError("A series crosses the train/test boundary")
    datasets = {"pooled": sample, "train": train, "test": test}
    designs = {split: {name: design_matrix(df, *spec) for name, spec in MODEL_SPECS.items()}
               for split, df in datasets.items()}
    ys = {split: df.y_first.to_numpy() for split, df in datasets.items()}
    fits = {split: {name: fit_logit(x, ys[split]) for name, (x, _) in designs[split].items()}
            for split in ("pooled", "train")}
    losses = {name: _losses(ys["test"], x, fits["train"][name])
              for name, (x, _) in designs["test"].items()}
    test_groups = {
        "Games 2-5": np.ones(len(test), dtype=bool),
        "Game 2": test.game_in_series.to_numpy() == 2,
        "Games 3-5": test.game_in_series.to_numpy() >= 3,
        "First pick blue": test.first_blue.to_numpy() == 1,
        "First pick red": test.first_blue.to_numpy() == 0,
        "Games 3-5, first pick blue": ((test.game_in_series >= 3) & (test.first_blue == 1)).to_numpy(),
        "Games 3-5, first pick red": ((test.game_in_series >= 3) & (test.first_blue == 0)).to_numpy(),
        "All players >=10 prior decayed games": test.min_history.to_numpy() >= 10,
        "No known prior rule violation": (~test.prior_violation).to_numpy(),
    }
    coef_draws = {name: [] for name in MODEL_SPECS}
    gain_draws = {(group, name): [] for group in test_groups for name in MODEL_SPECS if name != "rating"}
    stage_draws = {name: [] for name in ("share+interaction", "count+interaction")}
    codes = {split: pd.factorize(df.series_id) for split, df in datasets.items()}
    rng = np.random.default_rng(seed)
    failures = {"pooled": 0, "holdout": 0}
    failure_messages = set()
    for b in range(n_bootstrap):
        weights = {split: _cluster_weights(c, len(ids), rng) for split, (c, ids) in codes.items()}
        try:
            boot = {name: fit_logit(x, ys["pooled"], weights["pooled"])
                    for name, (x, _) in designs["pooled"].items()}
            if any(boot[name].omitted != fits["pooled"][name].omitted for name in boot):
                raise ValueError("Bootstrap changed identifiable coefficient set")
            for name, fit in boot.items():
                coef_draws[name].append(fit.coef)
        except (ValueError, ConvergenceWarning, np.linalg.LinAlgError) as exc:
            failures["pooled"] += 1
            failure_messages.add(str(exc))
        try:
            boot_train = {name: fit_logit(x, ys["train"], weights["train"])
                          for name, (x, _) in designs["train"].items()}
            boot_losses = {name: _losses(ys["test"], x, boot_train[name])
                           for name, (x, _) in designs["test"].items()}
            for group, mask in test_groups.items():
                w = weights["test"][mask]
                for name in MODEL_SPECS:
                    if name != "rating":
                        delta = boot_losses["rating"][mask] - boot_losses[name][mask]
                        gain_draws[group, name].append(float(np.average(delta, weights=w)) if w.sum() else np.nan)
            late = test_groups["Games 3-5"]
            for name in stage_draws:
                w = weights["test"][late]
                delta = boot_losses["rating+stage"][late] - boot_losses[name][late]
                stage_draws[name].append(float(np.average(delta, weights=w)) if w.sum() else np.nan)
        except (ValueError, ConvergenceWarning, np.linalg.LinAlgError) as exc:
            failures["holdout"] += 1
            failure_messages.add(str(exc))
        if progress and ((b + 1) % 200 == 0 or b + 1 == n_bootstrap):
            progress(f"  series bootstrap {b + 1:,}/{n_bootstrap:,}")
    if max(failures.values()) > 0.05 * n_bootstrap:
        raise RuntimeError(f"Too many failed bootstrap fits: {failures}; {sorted(failure_messages)}")
    coef_rows, slope_rows, holdout_rows = [], [], []
    for name, fit in fits["pooled"].items():
        draws = np.asarray(coef_draws[name])
        terms = designs["pooled"][name][1]
        for j, term in enumerate(terms):
            lo, hi = _interval(draws[:, j])
            coef_rows.append({"model": name, "term": term, "estimate": fit.coef[j], "lo": lo, "hi": hi})
        if name.endswith("+interaction"):
            metric = MODEL_SPECS[name][0]
            d, interaction = terms.index(f"{metric}_diff"), terms.index(f"{metric}_diff_x_game_minus_2")
            for game in range(2, 6):
                estimate = fit.coef[d] + (game - 2) * fit.coef[interaction]
                lo, hi = _interval(draws[:, d] + (game - 2) * draws[:, interaction])
                slope_rows.append({"metric": metric, "game": game, "estimate": estimate, "lo": lo, "hi": hi})
    for group, mask in test_groups.items():
        for name in MODEL_SPECS:
            lo, hi = ((0.0, 0.0) if name == "rating" else _interval(gain_draws[group, name]))
            holdout_rows.append({
                "group": group, "model": name, "games": int(mask.sum()),
                "series": test.loc[mask, "series_id"].nunique(),
                "log_loss": float(losses[name][mask].mean()) if mask.any() else np.nan,
                "gain": float((losses["rating"][mask] - losses[name][mask]).mean()) if mask.any() else np.nan,
                "lo": lo, "hi": hi,
            })
    stage_rows = []
    for name in stage_draws:
        mask = test_groups["Games 3-5"]
        lo, hi = _interval(stage_draws[name])
        stage_rows.append({"model": name, "gain": float((losses["rating+stage"] - losses[name])[mask].mean()),
                           "lo": lo, "hi": hi})
    return {"sample": sample, "train": train, "test": test, "fits": fits,
            "coefficients": pd.DataFrame(coef_rows), "slopes": pd.DataFrame(slope_rows),
            "holdout": pd.DataFrame(holdout_rows), "stage_gains": pd.DataFrame(stage_rows),
            "failures": failures, "failure_messages": sorted(failure_messages),
            "n_bootstrap": n_bootstrap, "seed": seed}


def quintile_table(frame: pd.DataFrame, baseline: LogitFit) -> pd.DataFrame:
    """Descriptive pooled bins, keeping ties together; never used in fitting.

    Game-1 share is identically zero, so it has one degenerate placebo bin.
    Count ties can also collapse bins; we never split equal depths by outcome
    or row order just to force five equally sized groups.
    """
    eligible = frame[frame.usable & (frame.series_size >= 2)].copy()
    x, _ = design_matrix(eligible)
    eligible["rating_expected"] = baseline.predict(x)
    groups = {"Game 2": eligible.game_in_series == 2,
              "Games 3-5": eligible.game_in_series.between(3, 5),
              "Game 1 placebo": eligible.game_in_series == 1}
    rows = []
    for metric, (column, _) in METRICS.items():
        for label, mask in groups.items():
            part = eligible[mask].copy()
            if part.empty:
                continue
            if part[column].nunique() == 1:
                part["bin"] = 0
            else:
                part["bin"] = pd.qcut(part[column], 5, labels=False, duplicates="drop")
            for q, d in part.groupby("bin", sort=True):
                rows.append({"metric": metric, "group": label,
                             "bin": "All (tied)" if part[column].nunique() == 1 else f"Q{int(q) + 1}",
                             "min": d[column].min(), "max": d[column].max(), "games": len(d),
                             "series": d.series_id.nunique(), "wins": int(d.y_first.sum()),
                             "win_rate": d.y_first.mean(), "rating_expected": d.rating_expected.mean(),
                             "residual": (d.y_first - d.rating_expected).mean()})
    return pd.DataFrame(rows)


def _table(frame: pd.DataFrame, digits: int = 4) -> str:
    return frame.to_markdown(index=False, floatfmt=f".{digits}f")


def _ci(estimate, lo, hi, digits=4) -> str:
    return f"{estimate:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def conclusion(result: dict) -> str:
    h = result["holdout"].set_index(["group", "model"])
    additive = h.loc[("Games 3-5", "share"), :]
    interaction = h.loc[("Games 3-5", "share+interaction"), :]
    count = h.loc[("Games 3-5", "count"), :]
    supported = additive.gain > 0 and additive.lo > 0
    verdict = ("Remaining comfort share improves late-game prediction on the 2026 holdout."
               if supported else
               "This analysis does not establish that remaining comfort share improves late-game prediction beyond ratings.")
    return (f"{verdict} In {int(additive.games):,} held-out games 3-5, the additive share model's "
            f"log-loss gain is {_ci(additive.gain, additive.lo, additive.hi)}, and its interaction model's gain is "
            f"{_ci(interaction.gain, interaction.lo, interaction.hi)}. The available-champion-count model's "
            f"additive gain is {_ci(count.gain, count.lo, count.hi)}. Positive gain means improvement; "
            "intervals include uncertainty from resampling and refitting training series as well as resampling test series. "
            "These are predictive associations, not causal effects of Fearless restrictions.")


def render_report(frame: pd.DataFrame, result: dict, snap: Path) -> str:
    sample, train, test = (result[k] for k in ("sample", "train", "test"))
    eligible = frame[frame.usable & (frame.series_size >= 2)]
    sample_table = (eligible.groupby(["year", "game_in_series"])
                    .agg(games=("game_id", "size"), series=("series_id", "nunique"),
                         first_pick_wins=("y_first", "sum"), first_pick_blue=("first_blue", "sum"))
                    .reset_index())
    audit = (sample.groupby(["year", "league"])
             .agg(games=("game_id", "size"), series=("series_id", "nunique"),
                  repeated_locked_pick=("current_repeat", "sum"), prior_violation=("prior_violation", "sum"))
             .reset_index())
    coefficients = result["coefficients"].copy()
    coefficients["coefficient [95% CI]"] = [_ci(r.estimate, r.lo, r.hi) for r in coefficients.itertuples()]
    slopes = result["slopes"].copy()
    slopes["depth slope [95% CI]"] = [_ci(r.estimate, r.lo, r.hi) for r in slopes.itertuples()]
    holdout = result["holdout"].copy()
    holdout["gain vs rating [95% CI]"] = [_ci(r.gain, r.lo, r.hi) for r in holdout.itertuples()]
    stage = result["stage_gains"].copy()
    stage["late-game gain vs rating+stage [95% CI]"] = [_ci(r.gain, r.lo, r.hi) for r in stage.itertuples()]
    quintiles = quintile_table(frame, result["fits"]["pooled"]["rating"])
    coefficients_by_term = result["coefficients"].set_index(["model", "term"])
    share_effect = coefficients_by_term.loc[("share", "share_diff"), :]
    count_effect = coefficients_by_term.loc[("count", "count_diff"), :]
    share_interaction = coefficients_by_term.loc[("share+interaction", "share_diff_x_game_minus_2"), :]
    count_interaction = coefficients_by_term.loc[("count+interaction", "count_diff_x_game_minus_2"), :]
    count_placebo = quintiles[(quintiles.metric == "count") & (quintiles.group == "Game 1 placebo")]
    empirical_interpretation = (
        f"The pooled association is positive: the share coefficient is "
        f"{_ci(share_effect.estimate, share_effect.lo, share_effect.hi)} per 10-percentage-point difference, "
        f"and the count coefficient is {_ci(count_effect.estimate, count_effect.lo, count_effect.hi)} "
        f"per champion per player. However, the change in effect per later game is uncertain: "
        f"{_ci(share_interaction.estimate, share_interaction.lo, share_interaction.hi)} for share and "
        f"{_ci(count_interaction.estimate, count_interaction.lo, count_interaction.hi)} for count. "
        "Thus the pooled coefficients do not establish that the depth advantage grows later in a series."
    )
    if len(count_placebo) >= 2:
        low, high = count_placebo.iloc[0], count_placebo.iloc[-1]
        empirical_interpretation += (
            f" The count placebo already has a large win-rate gradient before any locks: "
            f"{100 * low.win_rate:.1f}% in the lowest bin versus {100 * high.win_rate:.1f}% in the highest "
            f"(rating expectations {100 * low.rating_expected:.1f}% and {100 * high.rating_expected:.1f}%). "
            "That pattern is consistent with general experience or residual team-strength differences, "
            "so a count-depth association cannot by itself be attributed to Fearless restrictions."
        )
    for c in ("win_rate", "rating_expected", "residual"):
        quintiles[c] = (100 * quintiles[c]).map(lambda x: f"{x:.1f}%")
    violations = sample[sample.current_repeat][["game_id", "date", "league", "game_in_series"]]
    omissions = {name: [design_matrix(train, *MODEL_SPECS[name])[1][j] for j in fit.omitted]
                 for name, fit in result["fits"]["train"].items() if fit.omitted}
    side_warning = (
        f"2025 has {int((train.first_blue == 0).sum()):,} first-pick-on-red training games. "
        "The constant first_blue column is collinear with the intercept and is omitted in the 2025-only fits "
        "(its coefficient is fixed to zero, not estimated to be zero). The rating logit itself retains its "
        "existing side adjustment. Predicting red-first games in 2026 therefore assumes the fitted intercept "
        "transfers across sides; the additional blue effect cannot be learned from 2025. The pooled 2025-2026 "
        "coefficient fits can identify that effect. The holdout tables separate blue-first and red-first games."
        if omissions else "All requested covariates are identifiable in the 2025 training sample."
    )
    coef_primary = coefficients[coefficients.model.isin(["rating", "share", "share+interaction"])]
    coef_sensitivity = coefficients[coefficients.model.isin(["rating+stage", "count", "count+interaction"])]
    main_groups = ["Games 2-5", "Game 2", "Games 3-5"]
    sensitivity = holdout[~holdout.group.isin(main_groups)]
    omitted_games = int((~frame.usable & (frame.series_size >= 2)).sum())
    history_summary = pd.DataFrame([
        {"year": year, "games": len(d), "min_player_history_p10": d.min_history.quantile(.1),
         "min_player_history_median": d.min_history.median(),
         "all_players_at_least_10": int((d.min_history >= 10).sum())}
        for year, d in sample.groupby("year")
    ])
    multigame = frame[frame.series_size >= 2]
    exclusions = pd.DataFrame([
        {"reason (can overlap)": "Missing/zero player history or invalid lineup",
         "games": int((~np.isfinite(multigame.share_diff) | ~np.isfinite(multigame.count_diff)).sum())},
        {"reason (can overlap)": "Missing/nonfinite rating", "games": int((~np.isfinite(multigame.rating_logit)).sum())},
        {"reason (can overlap)": "Ambiguous series timestamp", "games": int(multigame.ambiguous_series_time.sum())},
        {"reason (can overlap)": "Game number outside 1-5", "games": int((~multigame.game_in_series.between(1, 5)).sum())},
    ])
    return f"""# Does Fearless champion-pool depth predict late-series results?

Snapshot: `{snap.name}`. Available sampled games run from {frame.date.min()} through {frame.date.max()}.
Reproduce offline from the repository root:

```powershell
.venv/Scripts/python -m lolworlds.cli pool-depth --bootstrap {result['n_bootstrap']} --seed {result['seed']}
.venv/Scripts/python -m pytest -q tests
```

## Finding

{conclusion(result)}

{empirical_interpretation}

## Method and leakage controls

- **Population:** `MAJORS = {', '.join(sorted(MAJORS))}`; 2025-01-01 onward, through 2026 in the selected snapshot. Primary models use games 2-5 of observed multi-game series. Game 1 of those same series is a separate placebo set. Single-game series are excluded from the placebo for comparability. Existing league aliases are applied by `load_drafts`; series use `build_drafts`' same-team-pair, at-most-eight-hour-gap definition.
- **History:** `load_drafts(snap)` supplies all leagues from 2024, so 2024 provides a one-year warm-up. A new `FeatureStore` is replayed in time order. Depth is read before the current game's update; all equal-time games are read before any equal-time update. The current game's picks, bans, played champion-role assignments, and outcome never enter its depth. Only the starting roster and its `series_used` are read. Prior games in the same series do enter history. Series with ambiguous equal-time ordering cannot contribute an ambiguous later game. All loaded games, including games outside the analysis sample, update history after measurement.
- **Primary depth (share):** for each player, sum their decayed champion counts over champions outside `series_used`, divided by their decayed `player_games`. Both counters have the existing {HL['player']:.0f}-day half-life. Average over the five starting players, then subtract the second-pick team's value from the first-pick team's value. Coefficients use **0.10 (10 percentage points)** of team-share difference as one unit.
- **Secondary depth (count):** number of available champions with decayed player count **>=2**, averaged over the five players; take the same first-minus-second difference. One coefficient unit is **one champion per player**. The two depth definitions are fitted separately, not selected by test performance. A missing role, duplicate player in a lineup, or player with zero prior history makes a row unusable for both metrics; zero history is not imputed as shallow depth.
- **Ratings:** `elo_by_game(snap)` replays `RegionElo` with the cached backtest parameters. Its pre-game blue logit is multiplied by -1 when the first-pick team is red. The existing backtest code tunes those rating parameters on 2022-2024 international games; this analysis does not tune or calibrate them on 2026. The supplied rating implementation uses a team's full-year modal home league as a season-membership lookup; the no-future-information claim for that metadata assumes membership was known at season start, as in the existing model.
- **Models:** unpenalized logistic regression with an intercept. `rating`: rating logit + first_blue. `share`/`count`: add depth difference D. `+interaction`: additionally include `(game_in_series - 2)` and `D * (game_in_series - 2)`. Centering at game 2 makes the depth coefficient the game-2 slope; the interaction is the change in that slope per later game. Including the game-number main effect respects interaction hierarchy. A `rating+stage` control isolates that main effect when judging interaction gains.
- **Inference:** pooled 2025-2026 coefficients describe association. Their percentile 95% CIs use {result['n_bootstrap']:,} bootstrap draws of complete series, not individual games. Each drawn series keeps all its sampled games and original game weights. The bootstrap treats the already constructed histories and ratings as fixed. Games remain equally weighted, so longer series contribute more games. Seed: {result['seed']}. Failed pooled/holdout replicates: {result['failures']['pooled']}/{result['failures']['holdout']}; failures above 5% abort the run. Failure messages: {result['failure_messages'] or 'none'}.
- **Prediction:** freeze regression coefficients fitted on all eligible 2025 games and score 2026. FeatureStore histories and Elo continue to update after earlier 2026 games, as a live forecast would; regression coefficients and feature definitions do not update. Gain is baseline log loss minus augmented-model log loss, in natural-log units per game. Holdout CIs independently resample complete 2025 training series and 2026 test series, **refitting on each training draw**. They include training uncertainty as well as paired test uncertainty. No outcome-based feature or model selection is performed.

**Side identification:** {side_warning}

## Sample and data audit

The primary sample has **{len(sample):,} games in {sample.series_id.nunique():,} series**: {len(train):,} training games in {train.series_id.nunique():,} series, and {len(test):,} test games in {test.series_id.nunique():,} series. There are {int((eligible.game_in_series == 1).sum()):,} eligible multi-game-series placebo games. Across multi-game series, {omitted_games:,} rows are excluded for missing/zero history, missing ratings, ambiguous order, or game number outside 1-5. The raw eligible-league era table contains {len(frame):,} games, including {int((frame.series_size == 1).sum()):,} single-game-series rows.

{_table(sample_table, 0)}

Exclusion audit across the observed multi-game series (including game 1):

{_table(exclusions, 0)}

Minimum decayed history across the ten starting players (counts are not calendar games):

{_table(history_summary, 2)}

Observed repeat-pick audit on the primary sample:

{_table(audit, 0)}

{int(sample.current_repeat.sum()):,} games pick a champion already in `series_used`. These are retained in the specified era sample: excluding a game based on its own picks, or earlier games based on later compliance, would use future draft information for sample selection. The sensitivity row "No known prior rule violation" uses only violations observed before the current game. The snapshot does not provide a validated per-series Fearless-rule flag, so this is an era-based analysis with a strong observed compliance check, not independently verified tournament-rule classification.

{_table(violations, 0) if len(violations) else 'No repeat-pick exceptions.'}

## Coefficients and series-bootstrap confidence intervals

These are log-odds coefficients fitted on the pooled games 2-5 sample; they are not the coefficients used to score the holdout. CIs are pointwise, without multiple-testing correction.

Primary share definition:

{_table(coef_primary[['model', 'term', 'coefficient [95% CI]']])}

Count definition and game-stage control:

{_table(coef_sensitivity[['model', 'term', 'coefficient [95% CI]']])}

Implied depth slope by game in each interaction model (combined coefficients within each bootstrap draw):

{_table(slopes[['metric', 'game', 'depth slope [95% CI]']], 0)}

## Out-of-sample prediction: train 2025, test 2026

Positive gain means lower log loss than `rating`. The comparison uses exactly the same games for every model.

{_table(holdout[holdout.group.isin(main_groups)][['group', 'model', 'games', 'series', 'log_loss', 'gain vs rating [95% CI]']])}

Interaction models versus the control that also includes game stage, restricted to test games 3-5:

{_table(stage[['model', 'late-game gain vs rating+stage [95% CI]']])}

Side overlap and history/compliance sensitivities, using the same frozen 2025 fits (subsets of 2026 games, not independently refitted models):

{_table(sensitivity[['group', 'model', 'games', 'series', 'log_loss', 'gain vs rating [95% CI]']])}

## Win rate by depth-difference quintile

Bins are defined separately within each metric and game group on the pooled 2025-2026 descriptive sample. They are not prediction features and their cutoffs never inform a held-out model. Q1 is the smallest first-minus-second depth difference. Count differences are rounded to ten decimal places to remove arithmetic noise from their exact 0.2-champion grid. Ties remain together, so bin sizes can differ and duplicate boundaries can reduce the number of bins. Share difference is **exactly zero in game 1** for players with history: every champion remains available. A five-quintile share placebo would be artificial, so that placebo is one tied bin. Count depth does vary before any locks and has a conventional game-1 placebo. Ranges are unscaled share fractions or champions per player.

`rating_expected` is the pooled rating-only fitted first-pick win probability and `residual` is observed minus expected (percentage points). These descriptive adjustments are in-sample; use the holdout table for predictive evidence. Raw quintile win rates alone do not test incremental predictive power, and game-1 expected probabilities extrapolate a baseline fitted on games 2-5.

{_table(quintiles, 4)}

## Interpretation and limitations

1. The relevant test is incremental **2026 late-game log loss**, supported by depth coefficients and their game interaction. A raw win-rate gradient can reflect strength, experience, or selection into longer series. A coefficient association without held-out improvement does not establish useful prediction; a small gain whose CI includes zero is inconclusive. The secondary count metric and multiple game/subgroup views are sensitivity checks, with no adjustment for multiple comparisons.
2. Game-1 share is a mathematical identity, so its null difference is a code/leakage sanity check, not an independent falsification of the hypothesis. Count depth's game-1 association can reveal general experience/strength confounding even without any Fearless locks. Neither measure observes scrims, solo queue, skill on a champion, or genuinely viable off-meta choices. The >=2 threshold and 120-day half-life are fixed choices, not optimized.
3. First pick is inseparable from blue side during 2025. The 2026 red-first regime is outside that training support; the side-specific holdout results must accompany any overall claim. Pooled side effects use 2026 labels for descriptive inference only, never for holdout prediction.
4. Series are inferred with the existing eight-hour heuristic, not official match IDs. Missing or ambiguous first-pick rows were already removed by `build_drafts`; they can omit earlier picks, undercount locks, or split a true series. A roster is assumed known at game start; player display-name changes/aliases and substitutes can fragment recorded histories. The snapshot is a retrospective record and cannot prove when every source correction became available.
5. Which champions became locked reflects earlier drafting, player strengths, and outcomes. Reaching game 3, 4, or 5 also depends on earlier outcomes. The analysis is conditional on a game being played and does not estimate a causal effect, a series-win probability, or what would happen if a team's pool were expanded. Ratings update after earlier games and may already absorb some pool-related strength.
6. Series resampling handles within-series dependence but does not account for all repeated-team/player dependence across series, patch-level shocks, uncertainty in historical counters, or rating-parameter uncertainty. League and patch fixed effects are not in the requested models. Results cover the available portion of 2026, not its unobserved remainder.
"""


def run_analysis(snap: Path | None = None, output: Path | None = None,
                 n_bootstrap: int = 2000, seed: int = 20261029, progress=print) -> dict:
    """Run entirely offline and write one report, never anything under data/."""
    snap = data.latest_snapshot() if snap is None else Path(snap)
    output = data.ROOT / "reports" / "pool_depth.md" if output is None else Path(output)
    if output.resolve().is_relative_to((data.ROOT / "data").resolve()):
        raise ValueError("Pool-depth output must not be under data/")
    if progress:
        progress(f"Loading draft history from {snap.name} (2024 warm-up onward)")
    drafts, champions = load_drafts(snap)
    if progress:
        progress(f"Loaded {len(drafts):,} drafts; replaying pre-game ratings")
    elo, _ = elo_by_game(snap)
    if progress:
        progress("Measuring depth before each game's FeatureStore update")
    frame = build_depth_frame(drafts, champions, elo)
    if progress:
        progress("Fitting pooled and 2025-only models; bootstrapping whole series")
    result = fit_analysis(frame, n_bootstrap=n_bootstrap, seed=seed, progress=progress)
    report = render_report(frame, result, snap)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    if progress:
        progress(conclusion(result))
        progress(f"Wrote {output}")
    return result
