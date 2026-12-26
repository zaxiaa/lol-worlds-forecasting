"""Single-replay strategic ablations. Run validation before the final holdout.

    .venv/Scripts/python -m lolworlds.draft.strategy --phase validation
    .venv/Scripts/python -m lolworlds.draft.strategy --phase holdout

The validation phase never predicts or evaluates test rows. The holdout phase
reads the frozen selection and evaluates only baseline and the selected sets.
No serving artifacts are written by this experiment.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..data import ROOT
from ..deployment import binary_scores, paired_metrics
from .features import ALL_FEATURES, BASE_FEATURES, FEATURE_GROUPS
from .predict import SPLITS, build_dataset, group_softmax, load_drafts
from .strategy_features import STRATEGY_VALUE_FEATURES, VALUE_GROUPS
from .value import BASE_VALUE_FEATURES as VALUE_FEATURES, elo_by_game, value_frame, value_row

SEED = 20261030
DRAWS = 2000
STRATEGY_SCHEMA = 1
CACHE = ROOT / ".tmp-cache/strategy"
EVIDENCE = ROOT / "reports/draft_strategy.json"
PARAMS = {"objective": "binary", "learning_rate": .05, "num_leaves": 63,
          "min_data_in_leaf": 200, "feature_fraction": .8, "verbose": -1,
          "num_threads": 4}


def names_for(groups, *, value=False):
    base, mapping = (VALUE_FEATURES, VALUE_GROUPS) if value else (BASE_FEATURES, FEATURE_GROUPS)
    return list(base) + [f for g in groups for f in mapping[g]]


def paired_gains(ids, before, after, names, *, draws=DRAWS, seed=SEED):
    comparison = paired_metrics(ids, before, after, names, draws=draws, seed=seed)
    for name, m in comparison["metrics"].items():
        sign = -1 if name == "logloss" else 1
        m["gain"] = sign * m["delta"]
        m["gain_ci"] = sorted(sign * x for x in m["delta_ci"])
    return comparison


def adoption_gate(comparisons):
    """Predeclared: significant LL gain; no clear or practically large harm.

    Any cohort's rank/accuracy drop of >0.5 percentage points, log-loss increase
    of >.01, or paired CI entirely favoring baseline vetoes adoption.
    """
    if comparisons["all"]["metrics"]["logloss"]["gain_ci"][0] <= 0:
        return False
    for comparison in comparisons.values():
        for name, m in comparison["metrics"].items():
            tolerance = .01 if name == "logloss" else .005
            if m["gain_ci"][1] < 0 or m["gain"] < -tolerance:
                return False
    return True


def action_scores(model, X, y, grp, meta, temperature, *, raw_scores=None):
    z = model.predict(X, raw_score=True, num_threads=4) if raw_scores is None else raw_scores
    p = group_softmax(z, grp, temperature)
    rows = pd.DataFrame({"group": grp, "p": p, "y": y})
    rows["rank"] = rows.groupby("group").p.rank(ascending=False, method="first")
    hits = rows[rows.y == 1].merge(meta, on="group", validate="one_to_one")
    scores = np.column_stack([(hits["rank"] <= k).astype(float) for k in (1, 5, 10)] +
                            [-np.log(np.clip(hits.p, 1e-9, 1.))])
    return hits, scores


def action_comparisons(hits, baseline, candidate):
    return {name: paired_gains(hits.loc[mask, "game_id"], baseline[mask], candidate[mask],
                              ["top1", "top5", "top10", "logloss"])
            for name, mask in (("all", np.ones(len(hits), bool)),
                               ("pick", hits.kind.eq("pick").to_numpy()),
                               ("ban", hits.kind.eq("ban").to_numpy()))}


def fit_value(df, cols, train):
    mu = df.loc[train, cols].mean().to_numpy()
    sd = df.loc[train, cols].std().to_numpy() + 1e-9
    lr = LogisticRegression(C=1., max_iter=1000).fit((df.loc[train, cols] - mu) / sd, df.loc[train, "y"])
    return lr, mu, sd


def value_scores(fitted, df, cols, mask):
    lr, mu, sd = fitted
    p = lr.predict_proba((df.loc[mask, cols] - mu) / sd)[:, 1]
    return binary_scores(df.loc[mask, "y"].to_numpy(), p)


def prepare(snapshot):
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "dataset.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if (saved["snapshot"] != snapshot or saved["features"] != ALL_FEATURES or
                saved.get("strategy_schema") != STRATEGY_SCHEMA):
            raise ValueError("Cached dataset schema/snapshot mismatch")
        return saved
    start = time.perf_counter()
    snap = ROOT / "data/raw" / snapshot
    drafts, champs = load_drafts(snap)
    elo, _ = elo_by_game(snap)
    value_names = VALUE_FEATURES + STRATEGY_VALUE_FEATURES
    rows = []

    def collect(g, store):
        row = value_row(g, store, elo, feature_names=value_names)
        if row is not None:
            rows.append(row)

    print(f"One causal replay: {len(drafts)} games, {len(champs)} champions", flush=True)
    X, y, grp, meta, store = build_dataset(drafts, champs, features=ALL_FEATURES, on_game=collect)
    for name, array in (("X", X), ("y", y), ("grp", grp)):
        np.save(CACHE / f"{name}.npy", array)
    meta.to_pickle(CACHE / "meta.pkl")
    df = value_frame(rows, feature_names=value_names)
    series = {g.game_id: json.dumps(g.series_key or (g.game_id,), default=str) for g in drafts}
    df["series_id"] = df.game_id.map(series)
    df.to_pickle(CACHE / "value.pkl")
    with open(CACHE / "store.pkl", "wb") as f:
        pickle.dump(store, f)
    saved = {"snapshot": snapshot, "strategy_schema": STRATEGY_SCHEMA,
             "features": ALL_FEATURES, "value_features": value_names,
             "splits": SPLITS, "shape": list(X.shape), "replay_seconds": time.perf_counter() - start,
             "value_games": len(df), "created_utc": str(pd.Timestamp.now(tz="UTC"))}
    manifest.write_text(json.dumps(saved, indent=2))
    print(f"Replay complete: {saved}", flush=True)
    return saved


def load_arrays():
    return (*(np.load(CACHE / f"{name}.npy", mmap_mode="r") for name in ("X", "y", "grp")),
            pd.read_pickle(CACHE / "meta.pkl"))


def training_cache(snap):
    """Reuse one causal replay for the authorized protocol and deployment refits."""
    from .features import FEATURES
    from .value import VALUE_FEATURES as active_value
    info = json.loads((CACHE / "dataset.json").read_text())
    if (info["snapshot"] != snap.name or info["features"] != ALL_FEATURES or info["splits"] != SPLITS or
            info.get("strategy_schema") != STRATEGY_SCHEMA):
        raise ValueError("Strategy cache does not match training snapshot/schema/splits")
    X, y, grp, meta = load_arrays()
    with open(CACHE / "store.pkl", "rb") as f:
        store = pickle.load(f)
    ix = [ALL_FEATURES.index(f) for f in FEATURES]
    df = pd.read_pickle(CACHE / "value.pkl")
    df = df[["game_id", "date", "league", *active_value, "elo", "first_blue", "y"]]
    return {"pick": (np.asarray(X[:, ix]), y, grp, meta, store), "value": df}


def _selection(results):
    qualified = [g for g in FEATURE_GROUPS if results[g]["all"]["metrics"]["logloss"]["gain"] > 0]
    return qualified


def validation(snapshot, *, refit_names=None):
    if EVIDENCE.exists() and "test" in json.loads(EVIDENCE.read_text()):
        raise ValueError("Holdout already evaluated; validation reselection would break the frozen protocol")
    info = prepare(snapshot)
    X, y, grp, meta = load_arrays()
    split = meta.set_index("group").split.reindex(grp).to_numpy()
    tr, va = split == "train", split == "valid"
    # Slice only train/validation. Test arrays are neither predicted nor scored.
    xv, yv, gv = np.asarray(X[va]), np.asarray(y[va]), np.asarray(grp[va])
    xt, yt = np.asarray(X[tr]), np.asarray(y[tr])
    vm = meta[meta.split == "valid"]
    pick_results, value_results, pick_scores = {}, {}, {}
    fits = {}

    def fit_pick(name, groups):
        cols = names_for(groups)
        ix = [ALL_FEATURES.index(f) for f in cols]
        if refit_names is not None and name not in refit_names:
            model = lgb.Booster(model_file=str(CACHE / f"pick_{name}.lgb"))
            if model.feature_name() != cols or model.params["feature_fraction_seed"] != 2:
                raise ValueError("Unchanged cached fit has the wrong schema or protocol seeds")
            rounds = model.current_iteration()
        else:
            dtr = lgb.Dataset(xt[:, ix], yt, feature_name=cols)
            dva = lgb.Dataset(xv[:, ix], yv, reference=dtr)
            model = lgb.train(PARAMS, dtr, 2000, valid_sets=[dva],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
            rounds = model.best_iteration
        z = model.predict(xv[:, ix], raw_score=True, num_threads=4)
        temps = np.linspace(.6, 2., 15)
        temperature = float(min(temps, key=lambda t: -np.log(group_softmax(z, gv, t)[yv == 1]).mean()))
        hits, scores = action_scores(model, xv[:, ix], yv, gv, vm, temperature, raw_scores=z)
        pick_scores[name] = scores
        pick_results[name] = action_comparisons(hits, pick_scores["baseline"], scores)
        fits[name] = {"groups": list(groups), "features": cols, "rounds": rounds,
                      "temperature": temperature}
        model.save_model(str(CACHE / f"pick_{name}.lgb"))
        print(f"VALID pick {name}: LL={scores[:, -1].mean():.6f}, rounds={rounds}, T={temperature}", flush=True)

    variants = {"baseline": [], **{g: [g] for g in FEATURE_GROUPS}, "all": list(FEATURE_GROUPS)}
    for name, groups in variants.items():
        fit_pick(name, groups)
    qualified = _selection(pick_results)
    if len(qualified) > 1 and len(qualified) < len(FEATURE_GROUPS):
        fit_pick("qualified", qualified)
    eligible = ["baseline", *qualified]
    if len(qualified) > 1:
        eligible.append("all" if len(qualified) == len(FEATURE_GROUPS) else "qualified")
    pick_selected = min(eligible, key=lambda k: pick_results[k]["all"]["metrics"]["logloss"]["after"])

    df = pd.read_pickle(CACHE / "value.pkl")
    vt, vv = df.date < SPLITS["valid_from"], (df.date >= SPLITS["valid_from"]) & (df.date < SPLITS["test_from"])
    base_value = None

    def fit_val(name, groups):
        nonlocal base_value
        cols = names_for(groups, value=True) + ["elo", "first_blue"]
        fitted = fit_value(df, cols, vt)
        scores = value_scores(fitted, df, cols, vv)
        if base_value is None:
            base_value = scores
        value_results[name] = {"all": paired_gains(df.loc[vv, "series_id"], base_value, scores, ["accuracy", "logloss"])}
        print(f"VALID value {name}: LL={scores[:, -1].mean():.6f}", flush=True)

    for name, groups in variants.items():
        fit_val(name, groups)
    vqualified = _selection(value_results)
    if len(vqualified) > 1 and len(vqualified) < len(FEATURE_GROUPS):
        fit_val("qualified", vqualified)
    veligible = ["baseline", *vqualified]
    if len(vqualified) > 1:
        veligible.append("all" if len(vqualified) == len(FEATURE_GROUPS) else "qualified")
    value_selected = min(veligible, key=lambda k: value_results[k]["all"]["metrics"]["logloss"]["after"])
    selected_value_groups = variants.get(value_selected, vqualified)
    result = {"dataset": info, "seed": SEED, "draws": DRAWS,
              "adoption_rule": "all-action LL gain CI lower > 0; no cohort metric CI wholly worse, rank/accuracy drop >0.005, or LL increase >0.01",
              "selection_rule": "groups must individually improve validation LL; choose lowest validation LL among baseline, eligible singles and their union",
              "validation": {"pick": pick_results, "value": value_results},
              "frozen": {"pick_name": pick_selected, "pick": fits[pick_selected],
                         "value_name": value_selected, "value_groups": selected_value_groups,
                         "value_features": names_for(selected_value_groups, value=True),
                         "pick_fits": fits, "frozen_at_utc": str(pd.Timestamp.now(tz="UTC"))}}
    EVIDENCE.write_text(json.dumps(result, indent=2, default=float, allow_nan=False))
    write_report(result)
    print(f"FROZEN selection: pick={pick_selected}, value={value_selected}", flush=True)


def holdout():
    result = json.loads(EVIDENCE.read_text())
    if "test" in result:
        raise ValueError("Final holdout already evaluated; refusing another test-driven iteration")
    frozen = result["frozen"]
    result["dataset"] = json.loads((CACHE / "dataset.json").read_text())
    result["training"] = {"lightgbm": PARAMS, "negative_sampling_seed": 0, "negatives_per_step": 30,
                          "max_rounds": 2000, "early_stopping_rounds": 50,
                          "temperature_grid": np.linspace(.6, 2., 15).tolist(),
                          "value_C": 1., "value_normalization": "training rows only"}
    X, y, grp, meta = load_arrays()
    mask = np.isin(grp, meta.loc[meta.split == "test", "group"])
    x, target, groups = np.asarray(X[mask]), np.asarray(y[mask]), np.asarray(grp[mask])
    test_meta = meta[meta.split == "test"]
    scores = []
    for name in ("baseline", frozen["pick_name"]):
        settings = frozen["pick_fits"][name]
        model = lgb.Booster(model_file=str(CACHE / f"pick_{name}.lgb"))
        ix = [ALL_FEATURES.index(f) for f in settings["features"]]
        hits, s = action_scores(model, x[:, ix], target, groups, test_meta, settings["temperature"])
        scores.append(s)
    pick_test = action_comparisons(hits, *scores)
    df = pd.read_pickle(CACHE / "value.pkl")
    tr, te = df.date < SPLITS["test_from"], df.date >= SPLITS["test_from"]
    scores = []
    for features in (VALUE_FEATURES, frozen["value_features"], []):
        cols = features + ["elo", "first_blue"]
        fitted = fit_value(df, cols, tr)
        scores.append(value_scores(fitted, df, cols, te))
    value_test = {"all": paired_gains(df.loc[te, "series_id"], scores[0], scores[1], ["accuracy", "logloss"])}
    result["test"] = {"pick": pick_test, "value": value_test,
                      "value_vs_elo": paired_gains(df.loc[te, "series_id"], scores[2], scores[1], ["accuracy", "logloss"]),
                      "adopt_pick": frozen["pick_name"] != "baseline" and adoption_gate(pick_test),
                      "adopt_value": frozen["value_name"] != "baseline" and adoption_gate(value_test),
                      "evaluated_at_utc": str(pd.Timestamp.now(tz="UTC"))}
    result["counts"] = {"actions": meta.groupby("split").agg(actions=("group", "size"), games=("game_id", "nunique")).to_dict("index"),
                        "value_test_games": int(te.sum()), "value_test_series": int(df.loc[te, "series_id"].nunique()),
                        "value_valid_series": int(df.loc[(df.date >= SPLITS["valid_from"]) & tr, "series_id"].nunique())}
    EVIDENCE.write_text(json.dumps(result, indent=2, default=float, allow_nan=False))
    write_report(result)
    print(json.dumps(result["test"], indent=2), flush=True)


def write_report(result):
    lines = ["# Strategic draft features", "", f"Snapshot: {result['dataset']['snapshot']}. One replay: {result['dataset']['replay_seconds']:.1f}s.", "",
             "Training: 2025-01-01 through 2026-04-30; validation: May–July 2026; final test: August onward.", "",
             "The validation phase predicts only validation rows. Early stopping and softmax temperature use validation only. "
             "Each group must individually lower validation log-loss; selection chooses the best of eligible singles and their union. "
             "Value fits use C=1 and training-only normalization. Final value fits expand through July, matching the existing protocol.", "",
             "95% paired percentile CIs use 2,000 draws, seed 20261030: whole games retaining all action rows for next action, "
             "whole series retaining all games for value. Metrics retain action/game weights. Positive gain is better for every metric. "
             "CIs condition on the fitted models and do not include training or selection uncertainty.", "",
             "Adoption was fixed before validation: overall log-loss gain CI lower bound must exceed zero. Veto if any overall/pick/ban "
             "metric CI wholly favors baseline, any top-k/accuracy point decline exceeds 0.5 percentage points, or any log-loss point increase exceeds .01.", "",
             "## Validation ablations", "", "All top-k values and gains are fractions; log-loss is in nats.", "",
             "Each named group is added to baseline. `all` adds all five groups; `qualified` adds only individually improving groups.", "",
             "| Group | Actions | Top-1 | Top-5 | Top-10 | Log-loss | Top-1 gain [95% CI] | Top-5 gain [95% CI] | Top-10 gain [95% CI] | LL gain [95% CI] |",
             "|---|---|---:|---:|---:|---:|---|---|---|---|"]

    def gain(m):
        return f"{m['gain']:+.5f} [{m['gain_ci'][0]:+.5f}, {m['gain_ci'][1]:+.5f}]"

    for variant, cohorts in result["validation"]["pick"].items():
        for cohort, comp in cohorts.items():
            ms = comp["metrics"]
            order = ["top1", "top5", "top10", "logloss"]
            lines.append(f"| {variant} | {cohort} | " + " | ".join(f"{ms[m]['after']:.5f}" for m in order) +
                         " | " + " | ".join(gain(ms[m]) for m in order) + " |")
    lines += ["", "## Validation draft value", "", "| Group | Log-loss | Gain [95% series CI] | Accuracy |", "|---|---:|---|---:|"]
    for variant, cohorts in result["validation"]["value"].items():
        ms = cohorts["all"]["metrics"]
        lines.append(f"| {variant} | {ms['logloss']['after']:.6f} | {gain(ms['logloss'])} | {ms['accuracy']['after']:.5f} |")
    f = result["frozen"]
    lines += ["", f"Frozen validation selections: next action **{f['pick_name']}** ({f['pick']['groups']}); value **{f['value_name']}** ({f['value_groups']}).", "",
              "The all-groups fit has the lowest validation next-action log-loss, but includes groups that individually worsen validation. "
              "It is ineligible under the frozen individual-improvement selection rule.", "",
              "## Feature definitions", "",
              "- Duos: 120-day decayed bot/support and jungle/mid role-pair counts and wins. Lift is support-shrunk PMI; win log-odds use ten pseudo-games at 50%. Candidate scores integrate inferred current role assignments. Value sums expected pair lift/win differences.",
              "- Timing: lane log-odds when filling the last open role (team's fifth pick), with a separate second-team final-pick interaction; expected opponent lane reveal and total reveal count. Value records lane signal at the actual pick prefix.",
              "- Safety: support-weighted negative lane-logit RMS and variance, with an early-pick safety interaction. The matchup matrix uses 180-day decay and ten pseudo-games; opponent weights shrink toward zero with ten pseudo-games. Value weights safety at the first three own picks.",
              "- Ban intent: positive lane threat to known own picks and to an available expected future pool (team comfort, player signatures and global popularity), plus the opponent's 21-day decayed first-own-pick share, with five pseudo-opportunities. Opponent signature share stays in baseline. Value sums protective threat and priority denied by actual bans.",
              "- Flex: role entropy times early-pick weight, plus an exact injective-assignment posterior indicator (most likely full assignment below .8) after this pick. Value sums these at actual pick prefixes.",
              "", "All statistics update only after the game. Current realized roles/outcomes are never read by feature extraction. "
              "Earlier completed games, including in the same series and held-out period, update history as in live use. "
              "A champion's first-pick priority means its team's first own pick, including when the team drafts second.", "",
              "Duo weights use marginal inferred role probabilities as an approximation to their joint assignment; "
              "completed-draft duo weights exclude self-pairs. The last-role timing indicator means the team's fifth own pick. "
              "Flex ambiguity uses the exact injective-assignment posterior. These choices are fixed for this experiment."]
    if "test" in result:
        test = result["test"]
        lines += ["", "## Final held-out comparison (evaluated once after freezing selection)", "",
                  "| Model | Cohort | Current | Selected | Gain [95% CI] |", "|---|---|---:|---:|---|"]
        for model in ("pick", "value"):
            for cohort, comp in test[model].items():
                for metric, m in comp["metrics"].items():
                    lines.append(f"| {model}: {metric} | {cohort} | {m['before']:.6f} | {m['after']:.6f} | {gain(m)} |")
        m = test["value_vs_elo"]["metrics"]["logloss"]
        lines += ["", f"Selected value vs elo-only: {m['after']:.6f} vs {m['before']:.6f}; gain {gain(m)}.", "",
                  f"Decision: adopt next-action features **{test['adopt_pick']}**; adopt value features **{test['adopt_value']}**. "
                  "These are independent gates. A failed gate leaves the current default and saved models in place."]
        for note in result.get("decision_notes", []):
            lines += ["", note]
    if "counts" in result:
        c = result["counts"]
        lines += ["", f"Validation: {c['actions']['valid']['actions']:,} actions in {c['actions']['valid']['games']:,} games; "
                  f"value clustering uses {c['value_valid_series']:,} series. "
                  f"Test: {c['actions']['test']['actions']:,} actions in {c['actions']['test']['games']:,} games; "
                  f"value clustering uses {c['value_test_series']:,} series."]
    if "verification" in result:
        lines += ["", "## Verification and refits", "", *result["verification"]]
    lines += ["", "## Reproduce", "", "```powershell",
              ".venv/Scripts/python -m lolworlds.draft.strategy --phase validation --snapshot 2026-10-30T0939",
              ".venv/Scripts/python -m lolworlds.draft.strategy --phase holdout",
              ".venv/Scripts/python -m pytest -q tests -p no:cacheprovider", "```", "",
              "The holdout command refuses a second evaluation, and validation refuses reselection after holdout. "
              "When a gate passes, `draft-train --strategy-cache` followed by `draft-train --deploy --strategy-cache` "
              "reuses the same walk-forward columns; the cache is checked against snapshot, feature schema and splits. "
              "No network, package installation, raw/frame writes, or git commits are needed."]
    (ROOT / "reports/draft_strategy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default="2026-10-30T0939")
    parser.add_argument("--phase", choices=("validation", "holdout"), required=True)
    args = parser.parse_args()
    if args.phase == "validation":
        validation(args.snapshot)
    else:
        holdout()


if __name__ == "__main__":
    main()
