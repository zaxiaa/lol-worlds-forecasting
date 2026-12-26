# Strategic draft features

Snapshot: 2026-10-30T0939. One replay: 376.7s.

Training: 2025-01-01 through 2026-04-30; validation: May–July 2026; final test: August onward.

The validation phase predicts only validation rows. Early stopping and softmax temperature use validation only. Each group must individually lower validation log-loss; selection chooses the best of eligible singles and their union. Value fits use C=1 and training-only normalization. Final value fits expand through July, matching the existing protocol.

95% paired percentile CIs use 2,000 draws, seed 20261030: whole games retaining all action rows for next action, whole series retaining all games for value. Metrics retain action/game weights. Positive gain is better for every metric. CIs condition on the fitted models and do not include training or selection uncertainty.

Adoption was fixed before validation: overall log-loss gain CI lower bound must exceed zero. Veto if any overall/pick/ban metric CI wholly favors baseline, any top-k/accuracy point decline exceeds 0.5 percentage points, or any log-loss point increase exceeds .01.

## Validation ablations

All top-k values and gains are fractions; log-loss is in nats.

Each named group is added to baseline. `all` adds all five groups; `qualified` adds only individually improving groups.

| Group | Actions | Top-1 | Top-5 | Top-10 | Log-loss | Top-1 gain [95% CI] | Top-5 gain [95% CI] | Top-10 gain [95% CI] | LL gain [95% CI] |
|---|---|---:|---:|---:|---:|---|---|---|---|
| baseline | all | 0.20498 | 0.56341 | 0.75235 | 2.90916 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | -0.00000 [-0.00000, -0.00000] |
| baseline | pick | 0.20818 | 0.54978 | 0.73935 | 2.95776 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | -0.00000 [-0.00000, -0.00000] |
| baseline | ban | 0.20177 | 0.57705 | 0.76537 | 2.86054 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] | -0.00000 [-0.00000, -0.00000] |
| duos | all | 0.21244 | 0.57468 | 0.75886 | 2.87217 | +0.00746 [+0.00353, +0.01172] | +0.01127 [+0.00734, +0.01509] | +0.00650 [+0.00342, +0.00942] | +0.03699 [+0.03260, +0.04126] |
| duos | pick | 0.21996 | 0.56547 | 0.74955 | 2.90070 | +0.01177 [+0.00549, +0.01816] | +0.01570 [+0.00964, +0.02175] | +0.01020 [+0.00549, +0.01491] | +0.05706 [+0.04951, +0.06464] |
| duos | ban | 0.20491 | 0.58389 | 0.76817 | 2.84363 | +0.00314 [-0.00213, +0.00853] | +0.00684 [+0.00157, +0.01200] | +0.00280 [-0.00090, +0.00650] | +0.01691 [+0.01209, +0.02154] |
| timing | all | 0.20874 | 0.56464 | 0.75297 | 2.90832 | +0.00376 [-0.00017, +0.00751] | +0.00123 [-0.00258, +0.00521] | +0.00062 [-0.00247, +0.00353] | +0.00085 [-0.00245, +0.00443] |
| timing | pick | 0.21267 | 0.55314 | 0.73778 | 2.95786 | +0.00448 [-0.00146, +0.01020] | +0.00336 [-0.00202, +0.00886] | -0.00157 [-0.00594, +0.00258] | -0.00010 [-0.00509, +0.00543] |
| timing | ban | 0.20480 | 0.57616 | 0.76817 | 2.85875 | +0.00303 [-0.00202, +0.00808] | -0.00090 [-0.00606, +0.00415] | +0.00280 [-0.00101, +0.00684] | +0.00179 [-0.00308, +0.00635] |
| safety | all | 0.20537 | 0.56162 | 0.75146 | 2.91827 | +0.00039 [-0.00359, +0.00448] | -0.00179 [-0.00549, +0.00191] | -0.00090 [-0.00415, +0.00213] | -0.00910 [-0.01271, -0.00535] |
| safety | pick | 0.20953 | 0.54753 | 0.73733 | 2.97149 | +0.00135 [-0.00415, +0.00718] | -0.00224 [-0.00729, +0.00269] | -0.00202 [-0.00684, +0.00258] | -0.01372 [-0.01882, -0.00852] |
| safety | ban | 0.20121 | 0.57571 | 0.76559 | 2.86502 | -0.00056 [-0.00595, +0.00471] | -0.00135 [-0.00651, +0.00393] | +0.00022 [-0.00393, +0.00426] | -0.00448 [-0.00949, +0.00045] |
| ban_intent | all | 0.20823 | 0.56375 | 0.75286 | 2.92052 | +0.00325 [-0.00107, +0.00740] | +0.00034 [-0.00342, +0.00426] | +0.00050 [-0.00280, +0.00364] | -0.01136 [-0.01503, -0.00767] |
| ban_intent | pick | 0.21244 | 0.54753 | 0.73778 | 2.98034 | +0.00426 [-0.00123, +0.00975] | -0.00224 [-0.00751, +0.00336] | -0.00157 [-0.00605, +0.00291] | -0.02258 [-0.02734, -0.01751] |
| ban_intent | ban | 0.20402 | 0.57997 | 0.76795 | 2.86068 | +0.00224 [-0.00370, +0.00785] | +0.00292 [-0.00258, +0.00841] | +0.00258 [-0.00202, +0.00707] | -0.00013 [-0.00561, +0.00541] |
| flex | all | 0.21098 | 0.56997 | 0.75583 | 2.88704 | +0.00600 [+0.00213, +0.00987] | +0.00656 [+0.00303, +0.01032] | +0.00348 [+0.00062, +0.00634] | +0.02212 [+0.01881, +0.02556] |
| flex | pick | 0.21502 | 0.55706 | 0.74428 | 2.93398 | +0.00684 [+0.00101, +0.01289] | +0.00729 [+0.00224, +0.01244] | +0.00493 [+0.00078, +0.00908] | +0.02379 [+0.01896, +0.02860] |
| flex | ban | 0.20693 | 0.58288 | 0.76738 | 2.84008 | +0.00516 [+0.00000, +0.01043] | +0.00583 [+0.00045, +0.01110] | +0.00202 [-0.00213, +0.00605] | +0.02046 [+0.01565, +0.02555] |
| all | all | 0.21922 | 0.57765 | 0.76704 | 2.84273 | +0.01424 [+0.00982, +0.01862] | +0.01424 [+0.00987, +0.01861] | +0.01469 [+0.01110, +0.01822] | +0.06643 [+0.06026, +0.07212] |
| all | pick | 0.22365 | 0.56558 | 0.75695 | 2.87969 | +0.01547 [+0.00886, +0.02209] | +0.01581 [+0.00975, +0.02197] | +0.01760 [+0.01244, +0.02298] | +0.07807 [+0.06940, +0.08700] |
| all | ban | 0.21478 | 0.58973 | 0.77714 | 2.80575 | +0.01301 [+0.00718, +0.01941] | +0.01267 [+0.00662, +0.01862] | +0.01178 [+0.00706, +0.01638] | +0.05479 [+0.04741, +0.06187] |
| qualified | all | 0.21894 | 0.57743 | 0.75942 | 2.85931 | +0.01396 [+0.00987, +0.01817] | +0.01402 [+0.00981, +0.01805] | +0.00706 [+0.00359, +0.01043] | +0.04985 [+0.04514, +0.05474] |
| qualified | pick | 0.22814 | 0.56794 | 0.75011 | 2.88561 | +0.01996 [+0.01345, +0.02623] | +0.01816 [+0.01222, +0.02422] | +0.01076 [+0.00561, +0.01603] | +0.07216 [+0.06441, +0.08032] |
| qualified | ban | 0.20974 | 0.58692 | 0.76873 | 2.83300 | +0.00796 [+0.00269, +0.01346] | +0.00987 [+0.00437, +0.01514] | +0.00336 [-0.00068, +0.00763] | +0.02754 [+0.02197, +0.03304] |

## Validation draft value

| Group | Log-loss | Gain [95% series CI] | Accuracy |
|---|---:|---|---:|
| baseline | 0.623127 | -0.00000 [-0.00000, -0.00000] | 0.67152 |
| duos | 0.625180 | -0.00205 [-0.00475, +0.00082] | 0.66928 |
| timing | 0.622032 | +0.00109 [-0.00037, +0.00261] | 0.67265 |
| safety | 0.623304 | -0.00018 [-0.00112, +0.00069] | 0.66928 |
| ban_intent | 0.623616 | -0.00049 [-0.00199, +0.00107] | 0.66816 |
| flex | 0.623859 | -0.00073 [-0.00189, +0.00043] | 0.67489 |
| all | 0.625513 | -0.00239 [-0.00637, +0.00140] | 0.66592 |

Frozen validation selections: next action **qualified** (['duos', 'timing', 'flex']); value **timing** (['timing']).

The all-groups fit has the lowest validation next-action log-loss, but includes groups that individually worsen validation. It is ineligible under the frozen individual-improvement selection rule.

## Feature definitions

- Duos: 120-day decayed bot/support and jungle/mid role-pair counts and wins. Lift is support-shrunk PMI; win log-odds use ten pseudo-games at 50%. Candidate scores integrate inferred current role assignments. Value sums expected pair lift/win differences.
- Timing: lane log-odds when filling the last open role (team's fifth pick), with a separate second-team final-pick interaction; expected opponent lane reveal and total reveal count. Value records lane signal at the actual pick prefix.
- Safety: support-weighted negative lane-logit RMS and variance, with an early-pick safety interaction. The matchup matrix uses 180-day decay and ten pseudo-games; opponent weights shrink toward zero with ten pseudo-games. Value weights safety at the first three own picks.
- Ban intent: positive lane threat to known own picks and to an available expected future pool (team comfort, player signatures and global popularity), plus the opponent's 21-day decayed first-own-pick share, with five pseudo-opportunities. Opponent signature share stays in baseline. Value sums protective threat and priority denied by actual bans.
- Flex: role entropy times early-pick weight, plus an exact injective-assignment posterior indicator (most likely full assignment below .8) after this pick. Value sums these at actual pick prefixes.

All statistics update only after the game. Current realized roles/outcomes are never read by feature extraction. Earlier completed games, including in the same series and held-out period, update history as in live use. A champion's first-pick priority means its team's first own pick, including when the team drafts second.

Duo weights use marginal inferred role probabilities as an approximation to their joint assignment; completed-draft duo weights exclude self-pairs. The last-role timing indicator means the team's fifth own pick. Flex ambiguity uses the exact injective-assignment posterior. These choices are fixed for this experiment.

## Final held-out comparison (evaluated once after freezing selection)

| Model | Cohort | Current | Selected | Gain [95% CI] |
|---|---|---:|---:|---|
| pick: top1 | all | 0.208123 | 0.217830 | +0.00971 [+0.00530, +0.01437] |
| pick: top5 | all | 0.559678 | 0.561466 | +0.00179 [-0.00307, +0.00702] |
| pick: top10 | all | 0.745705 | 0.746791 | +0.00109 [-0.00262, +0.00485] |
| pick: logloss | all | 2.911643 | 2.883108 | +0.02854 [+0.02338, +0.03370] |
| pick: top1 | pick | 0.219157 | 0.237037 | +0.01788 [+0.01137, +0.02516] |
| pick: top5 | pick | 0.554789 | 0.566028 | +0.01124 [+0.00421, +0.01877] |
| pick: top10 | pick | 0.730779 | 0.738314 | +0.00754 [+0.00192, +0.01354] |
| pick: logloss | pick | 2.953700 | 2.890208 | +0.06349 [+0.05485, +0.07263] |
| pick: top1 | ban | 0.197088 | 0.198621 | +0.00153 [-0.00409, +0.00690] |
| pick: top5 | ban | 0.564568 | 0.556904 | -0.00766 [-0.01379, -0.00115] |
| pick: top10 | ban | 0.760634 | 0.755269 | -0.00536 [-0.01047, -0.00013] |
| pick: logloss | ban | 2.869581 | 2.876008 | -0.00643 [-0.01211, -0.00046] |
| value: accuracy | all | 0.623244 | 0.615581 | -0.00766 [-0.02030, +0.00513] |
| value: logloss | all | 0.635382 | 0.636187 | -0.00080 [-0.00305, +0.00133] |

Selected value vs elo-only: 0.636187 vs 0.637151; gain +0.00096 [-0.00855, +0.01046].

Decision: adopt next-action features **False**; adopt value features **False**. These are independent gates. A failed gate leaves the current default and saved models in place.

The next-action set clears the overall log-loss gate: gain +0.028535 [0.023384, 0.033702]. It fails the no-harm gate on bans: top-5 falls 0.766 percentage points [0.115, 1.379 points of harm], top-10 falls 0.536 points [0.013, 1.047 points of harm], and ban log-loss rises 0.006426 [0.000461, 0.012109]. The ban top-k declines exceed the predeclared 0.5-point threshold and their CIs favor baseline. The overall improvement is concentrated in picks, so adopting the shared model would hide a ban regression.

The value timing set fails the log-loss gate: gain -0.000805 [-0.003045, 0.001332], and accuracy falls 0.766 percentage points. Keep the existing draft+elo model (0.635382 test log-loss) and its existing comparison with elo-only (0.637151).

No feature groups were adopted for either model. No protocol or deployment refits were run because both adoption gates failed. No fallback feature set or hybrid model was evaluated on test after seeing these results. All existing protocol and deployment artifacts remain byte-for-byte unchanged.

Validation: 17,836 actions in 892 games; value clustering uses 328 series. Test: 15,659 actions in 783 games; value clustering uses 289 series.

## Verification and refits

- `.venv/Scripts/python -m pytest -q tests -p no:cacheprovider`: **236 passed in 50.23s**. This includes all 13 new strategy tests: current/future outcome and realized-role leakage, end-of-game updates, duo roles/shrinkage/decay, exact timing multiplication, sparse safety, ban intent and priority decay, flex posterior ambiguity, legacy artifacts, cluster bootstrap/adoption gates, cache parity, batch scoring/mask parity, and Streamlit.
- Streamlit `AppTest` loaded `src/lolworlds/draft/app.py` and locked in a champion, with no app exceptions. The test uses workspace temporary files to preserve inherited Windows sandbox ACLs.
- SHA-256 checks preserve all ten existing protocol/deployment draft model, metadata, history and context artifacts. `draft-train` and `draft-train --deploy` were correctly skipped after failed adoption gates.
- Live-style timing compares the original engine and feature implementation against the final serving implementation with the retained default models. Each estimate uses top-8 recommendations with 16 rollouts each, three paired repetitions, four LightGBM threads and cleared role caches. Median ratios at action prefixes 0/10/16 are **0.801× / 0.826× / 0.713×** (maximum **0.826×**, below 1.5×). Every distribution was finite and normalized; recommendation probabilities were finite. These timings describe the retained defaults, not the rejected strategic models.
- The engine now scores feature-equivalent rollout states once and applies individual legal masks afterward. A regression test ensures unavailable champions remain distinct when protective future-pool ban features need them. Saved model feature names select serving columns, and legacy stores remain loadable.
- Exactly one feature replay took **376.7s**; all ablations reused column subsets. The exact timing interaction columns were corrected algebraically from cached baseline lane scores before final validation selection, without another replay. A roughly 39-minute host interruption extended wall-clock time; active work stayed within the approximate one-hour compute budget. No network, installations, forbidden-file edits, raw/frame writes or commits were performed.

## Reproduce

```powershell
.venv/Scripts/python -m lolworlds.draft.strategy --phase validation --snapshot 2026-10-30T0939
.venv/Scripts/python -m lolworlds.draft.strategy --phase holdout
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```

The holdout command refuses a second evaluation, and validation refuses reselection after holdout. When a gate passes, `draft-train --strategy-cache` followed by `draft-train --deploy --strategy-cache` reuses the same walk-forward columns; the cache is checked against snapshot, feature schema and splits. No network, package installation, raw/frame writes, or git commits are needed.
