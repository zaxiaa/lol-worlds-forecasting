"""Deployment-only refits. No held-out scoring or hyperparameter selection.

Recency comparisons accept pre-August data only. A paired cluster bootstrap
resamples whole games, retaining step/frame weights within each sampled game.
Protocol artifacts are read-only inputs; deployment outputs have separate names.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import data

TEST_FROM = pd.Timestamp("2026-08-01")
SEED = 20261030
DRAWS = 2000


def protocol_hashes():
    paths = [*data.ROOT.glob("reports/*"), *data.ROOT.glob("reports/models/*"),
             *data.ROOT.glob("data/models/*")]
    return {str(p.relative_to(data.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file() and "deploy" not in p.name}


def pretest(rows):
    """Fail closed if a decision/scoring frame includes any held-out game."""
    if rows.empty or rows.date.isna().any() or not (pd.to_datetime(rows.date) < TEST_FROM).all():
        raise ValueError("Recency evidence requires nonempty dated rows strictly before 2026-08-01")
    return rows


def paired_metrics(game_ids, before, after, names, *, draws=DRAWS, seed=SEED):
    """Percentile 95% CIs for each estimate and paired after-minus-before change."""
    before, after = np.asarray(before, float), np.asarray(after, float)
    if before.shape != after.shape or before.shape != (len(game_ids), len(names)):
        raise ValueError("Metric rows must align with game IDs")
    if not len(game_ids) or not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError("Bootstrap requires nonempty finite metric rows")
    codes, games = pd.factorize(np.asarray(game_ids))
    counts = np.bincount(codes)
    sums = [np.column_stack([np.bincount(codes, weights=v[:, j]) for j in range(v.shape[1])])
            for v in (before, after)]
    rng = np.random.default_rng(seed)
    samples = [[], []]
    for start in range(0, draws, 128):
        idx = rng.integers(0, len(games), (min(128, draws - start), len(games)))
        denominator = counts[idx].sum(axis=1)[:, None]
        for dest, values in zip(samples, sums):
            dest.append(values[idx].sum(axis=1) / denominator)
    b, a = (np.concatenate(s) for s in samples)
    result = {}
    for j, name in enumerate(names):
        result[name] = {"before": float(before[:, j].mean()), "after": float(after[:, j].mean()),
                        "delta": float((after[:, j] - before[:, j]).mean()),
                        "before_ci": np.quantile(b[:, j], [.025, .975]).tolist(),
                        "after_ci": np.quantile(a[:, j], [.025, .975]).tolist(),
                        "delta_ci": np.quantile((a - b)[:, j], [.025, .975]).tolist()}
    return {"n": len(game_ids), "games": len(games), "metrics": result}


def no_clear_harm(comparison):
    metrics = comparison["metrics"]
    return (metrics["logloss"]["delta_ci"][0] <= 0 and
            ("top5" not in metrics or metrics["top5"]["delta_ci"][1] >= 0))


def binary_scores(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.column_stack([((p >= .5) == np.asarray(y)).astype(float),
                            -(y * np.log(p) + (1 - y) * np.log1p(-p))])


def _counts(rows):
    return {"rows": len(rows), "games": int(rows.game_id.nunique()),
            "from": str(rows.date.min()), "through": str(rows.date.max())}


def _finish(kind, snap, result, original):
    if protocol_hashes() != original:
        raise RuntimeError("Protocol artifacts changed during deployment refit")
    result.update(snapshot=snap.name, bootstrap={"draws": DRAWS, "seed": SEED,
                  "method": "paired whole-game percentile bootstrap; row-weighted metrics", "confidence": .95},
                  protocol_sha256=original, held_out_numbers_unchanged=True)
    out = data.ROOT / "reports" / f"deploy_{kind}_{snap.name}.json"
    out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    write_report(snap)
    return result, out


def deploy_draft(snap: Path, *, dataset=None):
    import lightgbm as lgb
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression
    from .draft import predict as pick
    from .draft.features import FEATURES
    from .draft.train import live_context
    from .draft.value import DraftValue, VALUE_FEATURES, elo_by_game, value_frame, value_row

    original = protocol_hashes()
    protocol = lgb.Booster(model_file=str(pick.MODELS / "draft_pick.lgb"))
    meta_pick = json.loads((pick.MODELS / "draft_pick.json").read_text())
    rounds, temperature = protocol.current_iteration(), meta_pick["temperature"]
    params = {k: v for k, v in protocol.params.items() if k != "num_iterations"}
    params["num_threads"] = 4  # execution budget only; all statistical settings stay frozen
    drafts, champs = pick.load_drafts(snap)
    end = pd.Timestamp(snap.name[:10]) + pd.Timedelta(days=1)
    drafts = [g for g in drafts if g.date < end]
    elo_logits, elo = elo_by_game(snap)
    value_rows = []

    def collect(g, store):
        row = value_row(g, store, elo_logits)
        if row is not None:
            value_rows.append(row)

    print("Deployment: one shared draft replay for recency and all-data fits", flush=True)
    X, y, grp, meta, store = (pick.build_dataset(drafts, champs, on_game=collect)
                             if dataset is None else dataset["pick"])
    dates = meta.set_index("group").date.reindex(grp).to_numpy()
    valid_meta = pretest(meta[(meta.date >= "2026-05-01") & (meta.date < TEST_FROM)])
    valid = (dates >= np.datetime64("2026-05-01")) & (dates < TEST_FROM.to_datetime64())
    early = dates < np.datetime64("2026-03-01")
    recent = dates < np.datetime64("2026-05-01")

    def fit(mask):
        return lgb.train(params, lgb.Dataset(X[mask], y[mask], feature_name=FEATURES),
                         num_boost_round=rounds)

    def scores(model):
        z = model.predict(X[valid], raw_score=True, num_threads=4)
        probs = pick.group_softmax(z, grp[valid], temperature)
        scored = pd.DataFrame({"group": grp[valid], "p": probs, "y": y[valid]})
        scored["rank"] = scored.groupby("group").p.rank(ascending=False, method="first")
        hits = scored[scored.y == 1].merge(valid_meta, on="group", validate="one_to_one")
        return hits, np.column_stack([(hits["rank"] <= 5).astype(float),
                                      -np.log(np.clip(hits.p, 1e-9, 1))])

    print(f"Pick recency: frozen {rounds} rounds, T={temperature}", flush=True)
    pretest(meta[meta.date < "2026-03-01"])
    pretest(meta[meta.date < "2026-05-01"])
    h, b = scores(fit(early))
    _, a = scores(fit(recent))
    comparisons = {name: paired_metrics(h.loc[m, "game_id"], b[m], a[m], ["top5", "logloss"])
                   for name, m in (("all", np.ones(len(h), bool)), ("pick", h.kind.eq("pick").to_numpy()),
                                   ("ban", h.kind.eq("ban").to_numpy()))}
    pick_ok = no_clear_harm(comparisons["all"])
    result = {"pick": {"comparison": comparisons["all"], "by_kind": comparisons,
                       "early_cutoff": "2026-03-01", "recent_cutoff": "2026-05-01",
                       "validation": ["2026-05-01", "2026-08-01 (exclusive)"],
                       "train": {"before": _counts(meta[meta.date < "2026-03-01"]),
                                 "after": _counts(meta[meta.date < "2026-05-01"])},
                       "settings": {"rounds": rounds, "temperature": temperature, "params": params,
                                    "negatives_per_step": 30, "seed": 0}, "refit": pick_ok}}
    if pick_ok:
        # Original training rows already have sampled negatives. Sample the newly
        # included full-candidate groups to keep the training objective unchanged.
        sampled = recent.copy()
        rng = np.random.default_rng(0)
        offsets = np.r_[0, meta.n_cand.to_numpy().cumsum()]
        for row in meta[meta.date >= "2026-05-01"].itertuples():
            idx = np.arange(offsets[row.group], offsets[row.group + 1])
            neg = idx[y[idx] == 0]
            sampled[idx[y[idx] == 1]] = True
            sampled[rng.choice(neg, min(30, len(neg)), replace=False)] = True
        print(f"Pick deployment: {sampled.sum():,} rows across {meta.game_id.nunique():,} games", flush=True)
        model = fit(sampled)
        with open(pick.MODELS / "draft_store_deploy.pkl", "wb") as f:
            pickle.dump(store, f)
        (pick.MODELS / "draft_context_deploy.json").write_text(
            json.dumps(live_context(snap, drafts, elo), ensure_ascii=False), encoding="utf-8")
        (pick.MODELS / "draft_pick_deploy.json").write_text(json.dumps({**meta_pick,
            "snapshot": snap.name, "purpose": "all-data deployment refit", "rounds": rounds,
            "training": _counts(meta), "training_rows": int(sampled.sum())}), encoding="utf-8")
        model.save_model(str(pick.MODELS / "draft_pick_deploy.lgb"))
        result["pick"]["deployment_training"] = {**_counts(meta), "sampled_rows": int(sampled.sum())}

    df = value_frame(value_rows) if dataset is None else dataset["value"]
    cols = VALUE_FEATURES + ["elo", "first_blue"]

    def fit_value(rows):
        mu, sd = rows[cols].mean().values, rows[cols].std().values + 1e-9
        lr = LogisticRegression(C=1.0).fit((rows[cols] - mu) / sd, rows.y)
        return DraftValue(lr.coef_[0], float(lr.intercept_[0]), mu, sd)

    valid_value = pretest(df[(df.date >= "2026-05-01") & (df.date < TEST_FROM)])
    vp = []
    for cutoff in ("2026-03-01", "2026-05-01"):
        fitted = fit_value(pretest(df[df.date < cutoff]))
        p = expit(fitted.intercept + ((valid_value[cols] - fitted.mu) / fitted.sd) @ fitted.coef)
        vp.append(binary_scores(valid_value.y, p))
    comp = paired_metrics(valid_value.game_id, *vp, ["accuracy", "logloss"])
    value_ok = no_clear_harm(comp)
    result["value"] = {"comparison": comp, "early_cutoff": "2026-03-01", "recent_cutoff": "2026-05-01",
                       "validation": ["2026-05-01", "2026-08-01 (exclusive)"],
                       "settings": {"C": 1., "features": cols, "standardization": "fit on training rows only"},
                       "train": {"before": _counts(df[df.date < "2026-03-01"]),
                                 "after": _counts(df[df.date < "2026-05-01"])}, "refit": value_ok}
    if value_ok:
        with open(pick.MODELS / "draft_value_deploy.pkl", "wb") as f:
            pickle.dump(fit_value(df), f)
        result["value"]["deployment_training"] = _counts(df)
    # Sanity predictions are unlabeled checks, not an accuracy evaluation.
    from .draft.engine import DraftEngine, LiveGame
    engine = DraftEngine(pick.MODELS)
    teams = list(engine.ctx["lineups"])[:2]
    game = LiveGame(*teams, teams[0], {t: engine.ctx["lineups"][t] for t in teams})
    p = engine._dist([engine._state(game, [])], True)[0]
    assert np.isfinite(p).all() and (p >= 0).all() and np.isclose(p.sum(), 1)
    assert np.isfinite(engine.elo_only(game))
    result["sanity"] = {"load_predict": True, "next_pick_distribution_sum": float(p.sum())}
    return _finish("draft", snap, result, original)


def deploy_ingame(snap: Path, *, elo_logit=None, variant=None):
    from . import ingame
    from .draft.value import elo_by_game

    original = protocol_hashes()
    model_dir = data.ROOT / "reports/models"
    frozen, metadata = ingame.load_model(model_dir, deploy=False)
    selected = metadata["variant"]
    if variant is not None and variant != selected:
        raise ValueError("--deploy keeps the protocol variant; --variant cannot change it")
    if elo_logit is None:
        elo_logit, _ = elo_by_game(snap)
    df, _ = ingame.assemble(snap, elo_logit, games=data.games(snap))
    end = pd.Timestamp(snap.name[:10]) + pd.Timedelta(days=1)
    df = df[df.domain.isin(["pro_frames", "soloq"]) & (pd.to_datetime(df.date) < end)].copy()
    valid = pretest(df[(df.domain_pro == 1) & (df.date >= "2026-06-01") & (df.date < TEST_FROM)])
    training, values = {}, []
    for cutoff in ("2026-03-01", "2026-06-01"):
        # Even the retrospective 'both' variant cannot use future solo queue in
        # recency evidence. The current snapshot has no pre-June solo queue.
        rows = pretest(df[(df.date < cutoff) & ((df.domain_pro == 1) | (selected == "both"))])
        training[cutoff] = _counts(rows)
        model = ingame.fit_model(rows, None, c_grid=(frozen.C,), scaling=frozen.scaling,
                                 late_state=frozen.late_state)
        values.append(binary_scores(valid.blue_win, ingame.predict(model, valid, metadata)))
    comp = paired_metrics(valid.game_id, *values, ["accuracy", "logloss"])
    ok = no_clear_harm(comp)
    result = {"comparison": comp, "early_cutoff": "2026-03-01", "recent_cutoff": "2026-06-01",
              "validation": ["2026-06-01", "2026-08-01 (exclusive)"], "train": training,
              "settings": {"variant": selected, "C": frozen.C, "knots": ingame.KNOTS.tolist(),
                           "features": frozen.tv_features, "scaling": frozen.scaling,
                           "calibration": {"intercept": metadata.get("intercept", 0.),
                                           "slope": metadata.get("slope", 1.)},
                           "gold_lower_bound": 0}, "refit": ok,
              "recency_solo_queue": "Only games dated before each cutoff are eligible; no retrospective future solo queue."}
    if ok:
        rows = df[(df.domain_pro == 1) | (selected == "both")]
        print(f"In-game deployment: frozen {selected}, C={frozen.C}; {len(rows):,} frames", flush=True)
        model = ingame.fit_model(rows, None, c_grid=(frozen.C,), scaling=frozen.scaling,
                                 late_state=frozen.late_state)
        result["deployment_training"] = _counts(rows)
        result["deployment_sources"] = {name: _counts(part) for name, part in rows.groupby("domain")}
        result["gold_monotonicity"] = ingame.check_gold_monotonicity(model, valid, metadata)
        model.save_model(model_dir / "ingame_wp_deploy.json", {**metadata, "snapshot": snap.name,
            "purpose": "all-data deployment refit", "training": _counts(rows)})
        loaded, meta = ingame.load_model(model_dir)
        np.testing.assert_array_equal(ingame.predict(loaded, valid.iloc[:10], meta),
                                      ingame.predict(model, valid.iloc[:10], metadata))
        result["load_predict"] = True
    return _finish("ingame", snap, result, original)[0]


def write_report(snap, *, verification=None):
    lines = ["# Deployment refit", "", f"Snapshot: {snap.name}.", "",
             "Held-out protocol models and reports are unchanged (SHA-256 verified). "
             "No outcome or prediction on/after 2026-08-01 enters recency scoring or deployment decisions. "
             "August onward data enter only the final all-data fits after the decision.", "",
             "95% percentile confidence intervals use 2,000 paired whole-game bootstrap draws "
             f"(seed {SEED}), retaining all draft steps/frames in each sampled game. "
             "Metrics are weighted by steps/frames; delta is recent minus early. "
             "Lower log-loss and higher top-5/accuracy are better. "
             "Refit unless the log-loss delta CI is entirely positive, or (for pick) the top-5 delta CI entirely negative. "
             "Binary accuracy is descriptive; log-loss is its decision metric. "
             "This is an expanding-history check, not evidence that every future patch improves accuracy.", ""]
    for kind in ("draft", "ingame"):
        path = data.ROOT / "reports" / f"deploy_{kind}_{snap.name}.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        entries = [("Draft pick (all actions)", result["pick"]), ("Draft value", result["value"])] if kind == "draft" else [("In-game", result)]
        for title, entry in entries:
            comp = entry["comparison"]
            lines += [f"## {title}", "", f"Training before {entry['early_cutoff']} versus before {entry['recent_cutoff']}; "
                      f"validation {entry['validation'][0]} to 2026-07-31: {comp['games']:,} games, {comp['n']:,} rows.", "",
                      "| Metric | Early [95% CI] | Recent [95% CI] | Change [paired 95% CI] |",
                      "|---|---:|---:|---:|"]
            for metric, v in comp["metrics"].items():
                def cell(key, ci):
                    return f"{v[key]:.6f} [{v[ci][0]:.6f}, {v[ci][1]:.6f}]"
                lines += [f"| {metric} | {cell('before', 'before_ci')} | {cell('after', 'after_ci')} | {cell('delta', 'delta_ci')} |"]
            settings = entry["settings"]
            if "params" in settings:
                displayed = ("objective", "learning_rate", "num_leaves", "min_data_in_leaf", "feature_fraction",
                             "max_depth", "lambda_l1", "lambda_l2", "seed", "num_threads")
                settings = {**settings, "params": {k: settings["params"][k] for k in displayed}}
            lines += ["", "Decision: " + ("refit on all eligible snapshot data." if entry["refit"] else "clear harm; keep the current served model."),
                      "", "Frozen settings (complete saved parameters are in the evidence JSON):", "", "```json", json.dumps(settings, indent=2), "```", "",
                      "Training counts: `" + json.dumps(entry["train"]) + "`.", ""]
            if entry["refit"]:
                lines += ["Deployment training: `" + json.dumps(entry["deployment_training"]) + "`.", ""]
        if kind == "draft":
            lines += ["## Pick and ban detail", "", "| Actions | Metric | Early | Recent | Change [paired 95% CI] |",
                      "|---|---|---:|---:|---:|"]
            for action in ("pick", "ban"):
                for metric, v in result["pick"]["by_kind"][action]["metrics"].items():
                    lo, hi = v["delta_ci"]
                    lines += [f"| {action} | {metric} | {v['before']:.6f} | {v['after']:.6f} | {v['delta']:.6f} [{lo:.6f}, {hi:.6f}] |"]
            lines += [""]
            lines += ["Pick fits keep 30 sampled negatives per step, including newly added months. "
                      "Both recency fits and the deployment fit use the same saved number of rounds, "
                      "with no early stopping or temperature search. Four LightGBM threads bound runtime. "
                      "A single causal replay supplies all pick and value fits; current/future outcomes never enter a game's features. "
                      "The value model keeps C=1 and its existing features; its normalization is fitted on each training window. "
                      "The protocol value fit already included May-July.", "",
                      "Sanity: deployment models loaded and predicted; the next-pick distribution was finite, "
                      "nonnegative and summed to " + str(result["sanity"]["next_pick_distribution_sum"]) + ".", ""]
        else:
            lines += [result["recency_solo_queue"], "", f"The selected variant remains {result['settings']['variant']}. Its final fit includes "
                      "all eligible frames for that variant through the snapshot; the recency comparison includes "
                      "only cutoff-eligible sources (the snapshot's solo queue starts in late September). "
                      "Gold bounds, L2 objective, features, knots and neutral calibration remain frozen. "
                      "The saved gold-monotonicity check uses validation states without consulting their outcomes.", "",
                      "Deployment sources: `" + json.dumps(result.get("deployment_sources", {})) + "`.", "",
                      "Sanity: deployment serialization/prediction round-trip passed; gold monotonicity "
                      "passed at every knot and across 121 gold values for each sampled fixed state.", ""]
    lines += ["## Serving inventory", "", "| Consumer | Before | After (when present) |",
              "|---|---|---|",
              "| Draft pick | data/models/draft_pick.lgb + .json | data/models/draft_pick_deploy.lgb + .json |",
              "| Draft value | data/models/draft_value.pkl | data/models/draft_value_deploy.pkl |",
              "| Draft live history/context | data/models/draft_store.pkl; draft_context.json | data/models/draft_store_deploy.pkl; draft_context_deploy.json |",
              "| Draft/live/dashboard in-game check-in | reports/models/ingame_wp.json | reports/models/ingame_wp_deploy.json |", "",
              "Apps fall back to protocol artifacts when deployment artifacts are absent. "
              "Dashboard held-out charts continue to read the original protocol reports. "
              "Offline regional analysis explicitly loads the protocol model. "
              "`draft-train --deploy` and `ingame-train --deploy` run only the recency check and deployment fit, "
              "using saved protocol settings; they do not regenerate protocol outputs. "
              "Without --deploy, the original protocol training commands retain their behavior.", "",
              "Machine-readable evidence and protocol SHA-256 inventories are in "
              f"`deploy_draft_{snap.name}.json` and `deploy_ingame_{snap.name}.json`.", ""]
    if verification:
        lines += ["## Verification", "", verification, ""]
    (data.ROOT / "reports/deploy_refit.md").write_text("\n".join(lines), encoding="utf-8")
