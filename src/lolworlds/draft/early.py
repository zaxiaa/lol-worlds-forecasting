"""Offline draft-to-gold and composition-scaling experiments.

Run with ``.venv/Scripts/python -m lolworlds.cli draft-early``. Raw data and
production models are read-only. Every composition statistic is read before
updating the walk-forward stores; equal timestamps are withheld as a batch.
"""
from __future__ import annotations

import json
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import data, ingame
from .features import Decayed, FeatureStore, _days
from .predict import MAJORS, load_drafts
from .value import VALUE_FEATURES, draft_diff, elo_by_game

START = pd.Timestamp("2025-01-01")
VALID_FROM = pd.Timestamp("2026-05-01")
TEST_FROM = pd.Timestamp("2026-08-01")
RATING = ["elo", "first_blue"]  # all targets are blue-oriented; side is the intercept
EARLY_FEATURES = [*VALUE_FEATURES, *RATING]
ALPHAS = (1., 10., 100., 1000., 10000.)
CS = (.01, .1, 1., 10.)


class ScalingStore:
    """Long (>=35m) minus short (<=30m) champion win rates, shrunk to 50%.

    Twenty pseudo-appearances per bucket and a 180-day half-life are fixed
    before evaluation. Mid-length games do not update either bucket.
    """
    def __init__(self, champions, shrink=20.):
        self.idx = {c: i for i, c in enumerate(champions)}
        self.n = Decayed(180., (2, len(champions)))
        self.w = Decayed(180., (2, len(champions)))
        self.shrink = shrink

    def scores(self, now):
        rates = (self.w.get(0, now) + self.shrink / 2) / (self.n.get(0, now) + self.shrink)
        return rates[1] - rates[0]

    def difference(self, blue, red, now):
        scores = self.scores(now)
        return float(np.mean(scores[[self.idx[c] for c in blue]]) -
                     np.mean(scores[[self.idx[c] for c in red]]))

    def update(self, g, duration):
        if not np.isfinite(duration) or duration <= 0 or 1800 < duration < 2100:
            return
        bucket = int(duration >= 2100)
        n, w = np.zeros(self.n.shape), np.zeros(self.w.shape)
        for team in (g.first, g.second):
            picks = [self.idx[c] for t, k, c in g.actions if t == team and k == "pick" and c in self.idx]
            n[bucket, picks] = 1.
            w[bucket, picks] = float((g.y_first == 1) == (team == g.first))
        self.n.add(0, _days(g.date), n)
        self.w.add(0, _days(g.date), w)


def build_frame(drafts, champions, elo, games, durations, progress=False):
    """Recompute walk-forward once, warming up on all leagues from 2024.

    Actual current-game roles and all outcomes/snapshots are labels or later
    store updates only. Role marginals at draft end use historical role counts.
    """
    store, scaling = FeatureStore(champions), ScalingStore(champions)
    labels = games.set_index("game_id")
    rows, scaling_rows = [], []
    ordered = sorted(drafts, key=lambda g: (g.date, g.game_in_series, g.game_id))
    count = 0
    for _, batch in groupby(ordered, key=lambda g: g.date):
        batch = list(batch)
        for g in batch:
            blue = [c for t, k, c in g.actions if t == g.blue and k == "pick" and c in store.idx]
            red_team = g.second if g.blue == g.first else g.first
            red = [c for t, k, c in g.actions if t == red_team and k == "pick" and c in store.idx]
            if len(blue) != 5 or len(red) != 5 or g.game_id not in elo or g.game_id not in labels.index:
                continue
            now = _days(g.date)
            scaling_rows.append((g.game_id, scaling.difference(blue, red, now)))
            if g.league not in MAJORS or g.date < START:
                continue
            b, r = [store.idx[c] for c in blue], [store.idx[c] for c in red]
            diff = draft_diff(store, b, r, g.players.get(g.blue, {}), g.players.get(red_team, {}),
                              g.blue, red_team, now)
            label = labels.loc[g.game_id]
            rows.append([g.game_id, g.date, g.league, str(g.series_key[0]) if g.series_key else g.game_id,
                         *diff, elo[g.game_id], float(g.blue == g.first), int(label.y),
                         label.golddiffat10_b, label.golddiffat15_b])
        for g in batch:
            store.update(g)
            scaling.update(g, durations.get(g.game_id, np.nan))
            count += 1
        if progress and count // 3000 != (count - len(batch)) // 3000:
            print(f"  replayed {count}/{len(ordered)} games", flush=True)
    frame = pd.DataFrame(rows, columns=["game_id", "date", "league", "series_id", *EARLY_FEATURES,
                                        "y", "gold10", "gold15"])
    scores = pd.DataFrame(scaling_rows, columns=["game_id", "scaling_diff"])
    return frame, scores


def split(frame):
    date = pd.to_datetime(frame.date)
    masks = tuple((m.to_numpy()) for m in (date < VALID_FROM,
                  (date >= VALID_FROM) & (date < TEST_FROM), date >= TEST_FROM))
    ids = [set(frame.loc[m, "game_id"]) for m in masks]
    if any(ids[a] & ids[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("A game appears in two early-model splits")
    return masks


def regression_metrics(y, prediction):
    from sklearn.metrics import mean_absolute_error, r2_score
    return {"n": len(y), "r2": float(r2_score(y, prediction)),
            "mae": float(mean_absolute_error(y, prediction))}


def losses(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(np.asarray(y) * np.log(p) + (1 - np.asarray(y)) * np.log1p(-p))


def bootstrap_delta(y, baseline, candidate, groups, metric="logloss", n_bootstrap=2000, seed=20261030):
    """Paired cluster percentile CI; positive means candidate improves.

    For frames, sampled games retain every frame (frame-weighted estimand).
    For drafts, series clusters retain every game. Fits are held fixed.
    """
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap samples")
    y, baseline, candidate = map(np.asarray, (y, baseline, candidate))
    codes, unique = pd.factorize(np.asarray(groups))
    if len(unique) < 2 or np.any(codes < 0):
        raise ValueError("Need at least two nonmissing bootstrap clusters")
    if metric == "logloss":
        delta = losses(y, baseline) - losses(y, candidate)
    elif metric == "mae":
        delta = np.abs(y - baseline) - np.abs(y - candidate)
    elif metric == "r2":
        delta = (y - baseline)**2 - (y - candidate)**2
    else:
        raise ValueError(metric)
    n = len(unique)
    sums = np.bincount(codes, weights=delta, minlength=n)
    counts = np.bincount(codes, minlength=n)
    sy = np.bincount(codes, weights=y, minlength=n)
    sy2 = np.bincount(codes, weights=y*y, minlength=n)
    rng, values = np.random.default_rng(seed), []
    for _ in range(n_bootstrap):
        draw = rng.integers(n, size=n)
        denominator = counts[draw].sum()
        if metric == "r2":
            denominator = sy2[draw].sum() - sy[draw].sum()**2 / denominator
        if denominator > 0:
            values.append(sums[draw].sum() / denominator)
    point_den = np.sum((y-y.mean())**2) if metric == "r2" else len(y)
    return {"gain": float(delta.sum() / point_den),
            "ci95": np.quantile(values, [.025, .975]).tolist(), "clusters": n,
            "resamples": n_bootstrap, "metric": metric}


def fit_regression(train, valid, cols, target):
    trials, models = [], []
    for alpha in ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train[cols], train[target])
        loss = float(np.mean((valid[target] - model.predict(valid[cols]))**2))
        trials.append({"alpha": alpha, "validation_mse": loss})
        models.append(model)
    best = int(np.argmin([r["validation_mse"] for r in trials]))
    return models[best], trials[best]["alpha"], trials


def temporal_predictions(train, cols, target, alpha):
    """Expanding calendar folds; every stage-1 fit predates its predicted fold.

    Fixed regularization avoids tuning fold predictions on subsequent gold.
    The first six months are a warm-up and never train stage 2.
    """
    prediction = pd.Series(np.nan, index=train.index)
    audits = []
    for start, end in zip(pd.date_range("2025-07-01", "2026-07-01", freq="3MS"),
                          pd.date_range("2025-10-01", "2026-10-01", freq="3MS")):
        fit = train.date < start
        held = (train.date >= start) & (train.date < end)
        if fit.sum() < 50 or not held.any():
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(train.loc[fit, cols], train.loc[fit, target])
        prediction.loc[held] = model.predict(train.loc[held, cols])
        audits.append({"train_max": train.loc[fit, "date"].max().isoformat(),
                       "predict_min": train.loc[held, "date"].min().isoformat(),
                       "n_fit": int(fit.sum()), "n_predict": int(held.sum())})
    return prediction, audits


def fit_win(train, valid, cols):
    models, trials = [], []
    for c in CS:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
        model.fit(train[cols], train.y)
        loss = float(losses(valid.y, model.predict_proba(valid[cols])[:, 1]).mean())
        models.append(model)
        trials.append({"C": c, "validation_logloss": loss})
    best = int(np.argmin([r["validation_logloss"] for r in trials]))
    return models[best], trials


def evaluate_early(frame, n_bootstrap=2000, seed=20261030):
    # Complete-case cohort is shared by both targets and every comparison.
    complete = frame.dropna(subset=[*EARLY_FEATURES, "gold10", "gold15"]).copy()
    tr, va, te = split(complete)
    train, valid, test = (complete.loc[m].copy() for m in (tr, va, te))
    if any(len(part) < 50 for part in (train, valid, test)):
        raise ValueError("Need at least 50 complete games in each early-model split")
    result = {"feature_columns": EARLY_FEATURES, "rating_columns": RATING,
              "rows": dict(zip(("train", "valid", "test"), map(len, (train, valid, test)))),
              "excluded_missing": len(frame)-len(complete), "regression": {}, "two_stage": {}}
    predictions = {name: part.copy() for name, part in (("train", train), ("valid", valid), ("test", test))}
    for target in ("gold10", "gold15"):
        fitted = {}
        for name, cols in (("ratings", RATING), ("draft", EARLY_FEATURES)):
            model, alpha, tuning = fit_regression(train, valid, cols, target)
            p = model.predict(test[cols])
            fitted[name] = p
            result["regression"].setdefault(target, {})[name] = {
                **regression_metrics(test[target], p), "alpha": alpha, "tuning": tuning,
                "validation": regression_metrics(valid[target], model.predict(valid[cols]))}
            if name == "draft":
                # OOF training uses a predeclared alpha, independent of validation labels.
                oof, audits = temporal_predictions(train, cols, target, alpha=1000.)
                predictions["train"]["pred_" + target] = oof / 1000
                for part in ("valid", "test"):
                    predictions[part]["pred_" + target] = model.predict(predictions[part][cols]) / 1000
                result["regression"][target][name]["stage2_oof"] = audits
        result["regression"][target]["improvement"] = {
            metric: bootstrap_delta(test[target], fitted["ratings"], fitted["draft"], test.series_id,
                                    metric, n_bootstrap, seed) for metric in ("r2", "mae")}
    stage_train = predictions["train"].dropna(subset=["pred_gold10", "pred_gold15"])
    stage_valid, stage_test = predictions["valid"], predictions["test"]
    baseline, tuning = fit_win(stage_train, stage_valid, RATING)
    base_p = baseline.predict_proba(stage_test[RATING])[:, 1]
    result["two_stage"]["ratings"] = {**ingame.metrics(stage_test.y, base_p), "tuning": tuning}
    result["two_stage"]["n_stage2_train"] = len(stage_train)
    candidates = {}
    # Select the horizon using validation only; the combined feature is also predeclared.
    for name, extra in (("gold10", ["pred_gold10"]), ("gold15", ["pred_gold15"]),
                        ("both", ["pred_gold10", "pred_gold15"])):
        cols = RATING + extra
        model, tuning = fit_win(stage_train, stage_valid, cols)
        p = model.predict_proba(stage_test[cols])[:, 1]
        candidates[name] = {**ingame.metrics(stage_test.y, p), "tuning": tuning,
            "validation_logloss": float(losses(stage_valid.y, model.predict_proba(stage_valid[cols])[:, 1]).mean()),
            "improvement": bootstrap_delta(stage_test.y, base_p, p, stage_test.series_id,
                                            n_bootstrap=n_bootstrap, seed=seed)}
    selected = min(candidates, key=lambda name: candidates[name]["validation_logloss"])
    result["two_stage"].update(candidates=candidates, selected=selected,
                               improvement=candidates[selected]["improvement"])
    result["two_stage"]["eligible_for_option"] = candidates[selected]["improvement"]["ci95"][0] > 0
    return result


def attach_scaling(frames, scores):
    out = frames.merge(scores, on="game_id", how="left", validate="many_to_one")
    # ChainCC-blue draft score must follow the frame feed's actual orientation.
    out["scaling_diff"] *= np.where(out.reversed, -1, 1)
    return out


def evaluate_scaling(snap, games, elo, scores, n_bootstrap=2000, seed=20261030):
    raw = ingame._read_frames(ingame.FRAMES / "pro")
    outcomes = ingame.pro_frame_outcomes(snap, games=games, frame_data=raw)
    all_frames = ingame.pro_frames(outcomes=outcomes, elo_logit=elo, frame_data=raw)
    joined = attach_scaling(all_frames, scores)
    excluded = joined.scaling_diff.isna()
    frames = joined.loc[~excluded].copy()
    tr, va, te = ingame.split(frames, variant="pro")
    train, valid, test = (frames.loc[m] for m in (tr, va, te))
    print(f"  scaling frames train/valid/test: {len(train)}/{len(valid)}/{len(test)}", flush=True)
    base = ingame.fit_model(train, valid)
    candidate = ingame.fit_model(train, valid, scaling=True)
    pb, pc = ingame.predict(base, test), ingame.predict(candidate, test)
    result = {"variant": "pro", "rows": dict(zip(("train", "valid", "test"), map(len, (train, valid, test)))),
              "games": dict(zip(("train", "valid", "test"), (r.game_id.nunique() for r in (train, valid, test)))),
              "excluded_frames": int(excluded.sum()), "excluded_games": int(joined.loc[excluded, "game_id"].nunique()),
              "baseline": ingame.metrics(test.blue_win, pb), "candidate": ingame.metrics(test.blue_win, pc),
              "baseline_C": base.C, "candidate_C": candidate.C,
              "baseline_tuning": base.tuning, "candidate_tuning": candidate.tuning,
              "improvement": bootstrap_delta(test.blue_win, pb, pc, test.game_id, n_bootstrap=n_bootstrap, seed=seed),
              "by_minute": {}}
    for end in sorted(set(ingame.buckets(test.minute))):
        m = ingame.buckets(test.minute) == end
        result["by_minute"][ingame.bucket_label(end)] = {
            "frames": int(m.sum()), "games": int(test.loc[m, "game_id"].nunique()),
            "baseline_logloss": float(losses(test.blue_win[m], pb[m]).mean()),
            "candidate_logloss": float(losses(test.blue_win[m], pc[m]).mean()),
            "improvement": bootstrap_delta(test.blue_win[m], pb[m], pc[m], test.loc[m, "game_id"],
                                            n_bootstrap=n_bootstrap, seed=seed)}
    result["eligible_for_option"] = result["improvement"]["ci95"][0] > 0
    result["candidate_scaling_coef"] = candidate.coef[-2:].tolist()
    return result


def conclusion(early, scaling):
    horizons = early["regression"]
    text = "The evaluated draft features explain " + " and ".join(
        f"{100 * horizons[target]['draft']['r2']:.1f}% of held-out gold variation at {minute} minutes"
        for target, minute in (("gold10", 10), ("gold15", 15))) + ". "
    if all(d["ci95"][0] <= 0 for r in horizons.values() for d in r["improvement"].values()):
        text += "Neither horizon demonstrates improved R² or MAE over ratings with a CI excluding zero. "
    text += ("Predicted gold clears the positive-CI gate for an optional draft-end model. "
             if early["two_stage"]["eligible_for_option"] else
             "Predicted early gold does not demonstrate a reliable win-prediction improvement over ratings. ")
    text += ("The scaling extension clears the overall positive-CI gate for an optional in-game model. "
             if scaling["eligible_for_option"] else
             "The scaling extension does not demonstrate a reliable overall held-out improvement. ")
    return text + ("Production defaults are unchanged. Bucket results and duration associations alone do not "
                   "establish that scaling compositions convert a given lead differently.")


def write_report(report, path):
    early, scaling = report["early"], report["scaling"]
    lines = ["# Does the draft predict early gold, and does scaling help?", "",
             f"Snapshot: {report['snapshot']}. Reproduce: `{report['command']}`.", "",
             "## Draft to early gold", "",
             f"Train/validation/test games: {early['rows']['train']}/{early['rows']['valid']}/{early['rows']['test']}. "
             "Blue perspective; MAE is gold. Same complete-case test games for every row.", "",
             "| Target | Model | Test games | R² | MAE |", "|---|---|---:|---:|---:|"]
    for target, values in early["regression"].items():
        for name in ("ratings", "draft"):
            r = values[name]
            lines.append(f"| {target} | {name} | {r['n']} | {r['r2']:.4f} | {r['mae']:.1f} |")
    lines += ["", "Paired series-bootstrap gains (positive favors draft):", ""]
    for target, values in early["regression"].items():
        for metric, d in values["improvement"].items():
            lines.append(f"- {target} {metric}: {d['gain']:.5f}, 95% CI [{d['ci95'][0]:.5f}, {d['ci95'][1]:.5f}].")
    two = early["two_stage"]
    lines += ["", "## Predicted gold to draft-end win probability", "",
              f"Stage 2 trains on {two['n_stage2_train']} time-ordered out-of-fold games. Ratings-only and augmented models use identical rows.", "",
              "| Features added to ratings | Test log-loss | Gain | 95% series-bootstrap CI |",
              "|---|---:|---:|---|", f"| None | {two['ratings']['logloss']:.6f} | — | — |"]
    for name, r in two["candidates"].items():
        d = r["improvement"]
        lines.append(f"| {name} | {r['logloss']:.6f} | {d['gain']:.6f} | [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}] |")
    lines += ["", f"Validation-selected feature: **{two['selected']}**. Eligibility for an optional model: {two['eligible_for_option']}.", "",
              "## Composition scaling conditional on in-game state", "",
              "Champion score = shrunk win rate in games >=35 minutes minus that in games <=30 minutes; "
              "180-day half-life, 20 pseudo-appearances at 50% per duration bucket. Team score is the mean of its five picks. "
              "The extension adds blue-minus-red score / 0.1 and score / 0.1 × minute / 30 to the existing time-varying logit.", "",
              f"Pro frames only, using ingame.split; train/validation/test games: "
              f"{scaling['games']['train']}/{scaling['games']['valid']}/{scaling['games']['test']}. "
              f"Excluded {scaling['excluded_games']} unmatched-draft games ({scaling['excluded_frames']} frames) from both models.", "",
              "| Minute | Games | Frames | Baseline log-loss | Scaling log-loss | Gain [95% game-bootstrap CI] |",
              "|---|---:|---:|---:|---:|---|"]
    for bucket, r in scaling["by_minute"].items():
        d = r["improvement"]
        lines.append(f"| {bucket} | {r['games']} | {r['frames']} | {r['baseline_logloss']:.6f} | {r['candidate_logloss']:.6f} | "
                     f"{d['gain']:.6f} [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}] |")
    d = scaling["improvement"]
    lines += ["", f"Overall frame-weighted log-loss gain: **{d['gain']:.6f}**, 95% CI [{d['ci95'][0]:.6f}, {d['ci95'][1]:.6f}].", "",
              "## Leakage controls and interpretation", "", *[f"- {s}" for s in report["methodology"]], "",
              "## Conclusion", "", report["conclusion"], ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run_analysis(snap, n_bootstrap=2000, seed=20261030):
    from threadpoolctl import threadpool_limits
    print("Loading historical games and drafts (offline)", flush=True)
    games = data.games(snap)
    elo, _ = elo_by_game(snap)
    drafts, champions = load_drafts(snap)
    teams = data.load_team_rows(snap, since_year=2024)
    durations = teams.drop_duplicates("game_id").set_index("game_id").gamelength.to_dict()
    print(f"Building walk-forward features for {len(drafts)} drafts", flush=True)
    frame, scores = build_frame(drafts, champions, elo, games, durations, progress=True)
    print(f"Evaluating early gold on {len(frame)} major-league drafts", flush=True)
    with threadpool_limits(limits=4):
        early = evaluate_early(frame, n_bootstrap, seed)
        scaling = evaluate_scaling(snap, games, elo, scores, n_bootstrap, seed)
    report = {"schema_version": 1, "snapshot": snap.name, "seed": seed, "bootstrap": n_bootstrap,
              "command": f".venv/Scripts/python -m lolworlds.cli draft-early --snapshot {snap.name} --bootstrap {n_bootstrap} --seed {seed}",
              "splits": {"early_train_from": str(START.date()), "early_valid_from": str(VALID_FROM.date()),
                         "test_from": str(TEST_FROM.date()), "ingame_valid_from": ingame.VALID_FROM},
              "early": early, "scaling": scaling,
              "methodology": [
                  "All champion, matchup, player and scaling statistics read only preceding games; equal timestamps are read before any updates. Draft history warms up on all leagues from 2024; supervised early-gold fitting starts in 2025, matching the existing draft model.",
                  "Current-game realized roles, game duration, XP, CS, gold snapshots and result never enter draft predictors. Current duration/outcome only update scaling after its features have been read.",
                  "Ridge penalties and stage-2 logistic C are selected on May-July validation only. No validation or test games are used to fit either stage; test stage-1 predictions come strictly from pre-May training fits.",
                  "Stage-2 training predictions use expanding calendar folds after a six-month warm-up, fixed OOF ridge alpha=1000, and fold-specific standardization. The final stage-1 alpha is selected using validation. Horizon selection uses validation only.",
                  "The ratings comparator includes first-pick/side control. Blue orientation is fixed, so the intercept represents side. Both regression models and both win models use exactly the same held-out rows.",
                  "The in-game comparison refits the current pro-only time-varying logit and its extension on identical rows, with the existing C grid, validation rule, and nonnegative gold coefficients. No solo queue or snapshots are fitted.",
                  f"CIs use {n_bootstrap} paired cluster resamples (series for draft, games retaining all frames for in-game), fixed fitted models and seed {seed}. Frame log-loss is weighted by frames, not equally by game. CIs do not include model-refitting uncertainty.",
                  "Minute-bucket CIs are descriptive, unadjusted for multiple comparisons. Sparse late buckets condition on games still running. Duration-conditioned champion win rates are an observational proxy for scaling, confounded by teams, patch, game length and survivorship; they cannot establish a causal change in gold-lead conversion or a different gold slope."]}
    report["defaults_changed"] = []
    report["conclusion"] = conclusion(early, scaling)
    reports = data.ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "draft_early.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_report(report, reports / "draft_early.md")
    print("Wrote reports/draft_early.json and reports/draft_early.md", flush=True)
    return report
