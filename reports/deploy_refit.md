# Deployment refit

Snapshot: 2026-10-30.

Held-out protocol models and reports are unchanged (SHA-256 verified). No outcome or prediction on/after 2026-08-01 enters recency scoring or deployment decisions. August onward data enter only the final all-data fits after the decision.

95% percentile confidence intervals use 2,000 paired whole-game bootstrap draws (seed 20261030), retaining all draft steps/frames in each sampled game. Metrics are weighted by steps/frames; delta is recent minus early. Lower log-loss and higher top-5/accuracy are better. Refit unless the log-loss delta CI is entirely positive, or (for pick) the top-5 delta CI entirely negative. Binary accuracy is descriptive; log-loss is its decision metric. This is an expanding-history check, not evidence that every future patch improves accuracy.

## Draft pick (all actions)

Training before 2026-03-01 versus before 2026-05-01; validation 2026-05-01 to 2026-07-31: 892 games, 17,836 rows.

| Metric | Early [95% CI] | Recent [95% CI] | Change [paired 95% CI] |
|---|---:|---:|---:|
| top5 | 0.556739 [0.548308, 0.565445] | 0.563411 [0.554662, 0.571957] | 0.006672 [0.002861, 0.010596] |
| logloss | 2.945708 [2.920174, 2.972068] | 2.909164 [2.882121, 2.935582] | -0.036544 [-0.040519, -0.032300] |

Decision: refit on all eligible snapshot data.

Frozen settings (complete saved parameters are in the evidence JSON):

```json
{
  "rounds": 136,
  "temperature": 1.0,
  "params": {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "max_depth": -1,
    "lambda_l1": 0,
    "lambda_l2": 0,
    "seed": 0,
    "num_threads": 4
  },
  "negatives_per_step": 30,
  "seed": 0
}
```

Training counts: `{"before": {"rows": 69524, "games": 3478, "from": "2025-01-12 09:24:17", "through": "2026-02-28 23:06:24"}, "after": {"rows": 80943, "games": 4049, "from": "2025-01-12 09:24:17", "through": "2026-04-30 18:01:57"}}`.

Deployment training: `{"rows": 114438, "games": 5724, "from": "2025-01-12 09:24:17", "through": "2026-10-29 20:59:39", "sampled_rows": 3547578}`.

## Draft value

Training before 2026-03-01 versus before 2026-05-01; validation 2026-05-01 to 2026-07-31: 892 games, 892 rows.

| Metric | Early [95% CI] | Recent [95% CI] | Change [paired 95% CI] |
|---|---:|---:|---:|
| accuracy | 0.664798 [0.632287, 0.696188] | 0.671525 [0.639013, 0.701794] | 0.006726 [-0.008969, 0.022450] |
| logloss | 0.623990 [0.598304, 0.651685] | 0.623127 [0.597242, 0.650737] | -0.000863 [-0.005313, 0.003446] |

Decision: refit on all eligible snapshot data.

Frozen settings (complete saved parameters are in the evidence JSON):

```json
{
  "C": 1.0,
  "features": [
    "prof",
    "share",
    "fit",
    "champ_wr",
    "synergy",
    "team_comfort",
    "lane",
    "counter",
    "elo",
    "first_blue"
  ],
  "standardization": "fit on training rows only"
}
```

Training counts: `{"before": {"rows": 3478, "games": 3478, "from": "2025-01-12 09:24:17", "through": "2026-02-28 23:06:24"}, "after": {"rows": 4049, "games": 4049, "from": "2025-01-12 09:24:17", "through": "2026-04-30 18:01:57"}}`.

Deployment training: `{"rows": 5724, "games": 5724, "from": "2025-01-12 09:24:17", "through": "2026-10-29 20:59:39"}`.

## Pick and ban detail

| Actions | Metric | Early | Recent | Change [paired 95% CI] |
|---|---|---:|---:|---:|
| pick | top5 | 0.542937 | 0.549776 | 0.006839 [0.001570, 0.012220] |
| pick | logloss | 3.001176 | 2.957764 | -0.043412 [-0.048850, -0.037600] |
| ban | top5 | 0.570547 | 0.577052 | 0.006505 [0.000449, 0.012110] |
| ban | logloss | 2.890215 | 2.860543 | -0.029673 [-0.036052, -0.023395] |

Pick fits keep 30 sampled negatives per step, including newly added months. Both recency fits and the deployment fit use the same saved number of rounds, with no early stopping or temperature search. Four LightGBM threads bound runtime. A single causal replay supplies all pick and value fits; current/future outcomes never enter a game's features. The value model keeps C=1 and its existing features; its normalization is fitted on each training window. The protocol value fit already included May-July.

Sanity: deployment models loaded and predicted; the next-pick distribution was finite, nonnegative and summed to 1.0.

## In-game

Training before 2026-03-01 versus before 2026-06-01; validation 2026-06-01 to 2026-07-31: 279 games, 8,709 rows.

| Metric | Early [95% CI] | Recent [95% CI] | Change [paired 95% CI] |
|---|---:|---:|---:|
| accuracy | 0.753014 [0.717757, 0.787770] | 0.755885 [0.721207, 0.790501] | 0.002871 [-0.001264, 0.007338] |
| logloss | 0.483245 [0.433067, 0.538388] | 0.479839 [0.430573, 0.533293] | -0.003406 [-0.006935, 0.000151] |

Decision: refit on all eligible snapshot data.

Frozen settings (complete saved parameters are in the evidence JSON):

```json
{
  "variant": "both",
  "C": 0.003,
  "knots": [
    0.0,
    5.0,
    10.0,
    15.0,
    20.0,
    25.0,
    30.0,
    40.0,
    60.0
  ],
  "features": [
    "gold_diff",
    "kill_diff",
    "cs_diff",
    "level_diff",
    "tower_diff",
    "dragon_diff",
    "baron_diff",
    "inhib_diff",
    "soul_diff",
    "elder_diff",
    "baron_buff_diff",
    "inhib_down_diff",
    "prior_logit"
  ],
  "scaling": false,
  "calibration": {
    "intercept": 0.0,
    "slope": 1.0
  },
  "gold_lower_bound": 0
}
```

Training counts: `{"2026-03-01": {"rows": 83460, "games": 2609, "from": "2025-01-12 09:24:17", "through": "2026-02-28 23:06:24"}, "2026-06-01": {"rows": 107470, "games": 3367, "from": "2025-01-12 09:24:17", "through": "2026-05-31 21:55:09"}}`.

Deployment training: `{"rows": 199381, "games": 6832, "from": "2025-01-12 09:24:17", "through": "2026-10-30 05:37:39.763000"}`.

Only games dated before each cutoff are eligible; no retrospective future solo queue.

The selected variant remains both. Its final fit includes all eligible frames for that variant through the snapshot; the recency comparison includes only cutoff-eligible sources (the snapshot's solo queue starts in late September). Gold bounds, L2 objective, features, knots and neutral calibration remain frozen. The saved gold-monotonicity check uses validation states without consulting their outcomes.

Deployment sources: `{"pro_frames": {"rows": 135022, "games": 4245, "from": "2025-01-12 09:24:17", "through": "2026-10-29 20:59:39"}, "soloq": {"rows": 64359, "games": 2587, "from": "2026-09-28 12:06:07.928000", "through": "2026-10-30 05:37:39.763000"}}`.

Sanity: deployment serialization/prediction round-trip passed; gold monotonicity passed at every knot and across 121 gold values for each sampled fixed state.

## Serving inventory

| Consumer | Before | After (when present) |
|---|---|---|
| Draft pick | data/models/draft_pick.lgb + .json | data/models/draft_pick_deploy.lgb + .json |
| Draft value | data/models/draft_value.pkl | data/models/draft_value_deploy.pkl |
| Draft live history/context | data/models/draft_store.pkl; draft_context.json | data/models/draft_store_deploy.pkl; draft_context_deploy.json |
| Draft/live/dashboard in-game check-in | reports/models/ingame_wp.json | reports/models/ingame_wp_deploy.json |

Apps fall back to protocol artifacts when deployment artifacts are absent. Dashboard held-out charts continue to read the original protocol reports. Offline regional analysis explicitly loads the protocol model. `draft-train --deploy` and `ingame-train --deploy` run only the recency check and deployment fit, using saved protocol settings; they do not regenerate protocol outputs. Without --deploy, the original protocol training commands retain their behavior.

Machine-readable evidence and protocol SHA-256 inventories are in `deploy_draft_2026-10-30.json` and `deploy_ingame_2026-10-30.json`.

## Verification

The required command .venv/Scripts/python -m pytest -q tests -p no:cacheprovider passed: 223 tests in 27.95 seconds. This includes live/offline derived-feature parity and saved-game replay prediction parity using the deployment model, deployment preference/fallback, gold monotonicity, frozen-C refits without validation scoring, and byte preservation of protocol reports during both deployment entry points. The actual draft deployment sanity check loaded both deployment models and produced a finite, nonnegative next-pick distribution summing to 1.0. Every original protocol model/report SHA-256 was rechecked after training and tests and matched. The shared tmp_path test fixture uses inherited workspace ACLs because the sandbox cannot access the system pytest temporary directory. No network requests, package installation, raw/frame writes, or git commits were performed.
