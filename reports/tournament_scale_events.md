# Tournament uncertainty: leave one international event out

Offline snapshot `2026-10-29`; grid 1, 1.25, 1.5, 2, 2.5, 3.

Each fold removes the entire held-out event (all teams, both checkpoints), then selects the smallest multiplier minimizing team-weighted pooled RPS averaged equally across checkpoints. Ratings, calibration and series noise are re-fitted strictly before the event's first series, using the existing cutoff pipeline. One content-addressed fit per event and model variant is reused across checkpoints, both reports and all grid values. Selection uses 10,000 draws; all choices are frozen before 20,000-draw reporting runs. Shared seeds are as in tournament_events.md. Selection simulations and reporting simulations share seeds; held-out results never enter that fold's selection. This is retrospective cross-validation: training folds may include chronologically later events, whose cutoff-fitted ratings can include earlier held-out games as history; it is not a chronological deployment test.

Stages and normalized RPS match tournament_events.md. First Stand has coincident main/top-four thresholds. Uniform uses exact equal-skill probabilities with identical format slots. Outcomes within tournaments are dependent; Monte Carlo error remains, and this is not evidence of statistical significance.

## Event folds

| Held-out event | Chosen scale | Pre-event RPS | Pre-knockout RPS |
|---|---:|---:|---:|
| ewc_2024 | 1.5 | 0.144102 | 0.143025 |
| first_stand_2026 | 1.5 | 0.227678 | 0.111219 |
| msi_2023 | 1.5 | 0.106682 | 0.092846 |
| msi_2024 | 1.5 | 0.076378 | 0.055404 |
| msi_2025 | 2.5 | 0.053997 | 0.044173 |
| msi_2026 | 1.5 | 0.065757 | 0.074772 |
| worlds_2023 | 1.5 | 0.114885 | 0.082297 |
| worlds_2024 | 1.25 | 0.117246 | 0.079228 |
| worlds_2025 | 2 | 0.102861 | 0.053124 |

## Pooled held-out scores

| Pool | Checkpoint | Model | Teams | RPS | Main LL | Top-four LL | Final LL | Champion LL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| worlds | pre_event | loeo | 48 | 0.111664 | 0.435412 | 0.367211 | 0.381663 | 0.309053 |
| worlds | pre_event | scale_1 | 48 | 0.111954 | 0.422769 | 0.359276 | 0.383061 | 0.311214 |
| worlds | pre_event | uniform | 48 | 0.151367 | 0.693147 | 0.562335 | 0.376770 | 0.233792 |
| worlds | pre_knockout | loeo | 48 | 0.071550 | -0.000000 | 0.291951 | 0.389621 | 0.315624 |
| worlds | pre_knockout | scale_1 | 48 | 0.071740 | -0.000000 | 0.281854 | 0.396058 | 0.319832 |
| worlds | pre_knockout | uniform | 48 | 0.068359 | -0.000000 | 0.346574 | 0.281168 | 0.188385 |
| non_worlds | pre_event | loeo | 62 | 0.105499 | 0.195249 | 0.366211 | 0.466592 | 0.280702 |
| non_worlds | pre_event | scale_1 | 62 | 0.103185 | 0.185013 | 0.354470 | 0.460930 | 0.268562 |
| non_worlds | pre_event | uniform | 62 | 0.136963 | 0.345239 | 0.575009 | 0.450539 | 0.290890 |
| non_worlds | pre_knockout | loeo | 62 | 0.083387 | -0.000000 | 0.286993 | 0.461539 | 0.274185 |
| non_worlds | pre_knockout | scale_1 | 62 | 0.082054 | -0.000000 | 0.279739 | 0.456964 | 0.262060 |
| non_worlds | pre_knockout | uniform | 62 | 0.095262 | -0.000000 | 0.447192 | 0.407516 | 0.279357 |
| all | pre_event | loeo | 110 | 0.108189 | 0.300047 | 0.366647 | 0.429532 | 0.293073 |
| all | pre_event | scale_1 | 110 | 0.107012 | 0.288761 | 0.356567 | 0.426951 | 0.287174 |
| all | pre_event | uniform | 110 | 0.143248 | 0.497053 | 0.569479 | 0.418349 | 0.265974 |
| all | pre_knockout | loeo | 110 | 0.078222 | -0.000000 | 0.289156 | 0.430157 | 0.292267 |
| all | pre_knockout | scale_1 | 110 | 0.077553 | -0.000000 | 0.280662 | 0.430387 | 0.287269 |
| all | pre_knockout | uniform | 110 | 0.083523 | -0.000000 | 0.403286 | 0.352382 | 0.239660 |

## All-event selection

| Scale | Selection mean RPS |
|---:|---:|
| 1 | 0.092230 |
| 1.25 | 0.091547 |
| 1.5 | 0.091158 |
| 2 | 0.091177 |
| 2.5 | 0.091897 |
| 3 | 0.092952 |

All-event selected scale: **1.5**. The pooled held-out RPS gate does not support a non-1 scale at both checkpoints; **forecast default remains 1.0**.

The all-event fit is a deployment candidate; its in-sample scores are kept separately in JSON. The gate uses all-event held-out results, with Worlds-only and non-Worlds pools shown separately above.

Skipped events: first_stand_2025: First Stand 2025: five-team Bo3 round robin is complete, but the three-way 1-3 qualification tie has no tiebreak rule in the snapshot stage/round/best-of fields; ewc_2025: 2025: ambiguous or missing ID for AG.AL: []; ewc_2026: 2026: ambiguous or missing ID for MIBR.LOS: []

See tournament_events.md for every reconstructed format and the full cutoff audit. See JSON for each fold's training event list, per-event stage scores, grid losses, fitted parameters and training-ID hashes.

Calibration runtime (using shared fit cache): 4.04 minutes.

## Reproduce

```powershell
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29 --events worlds,msi,first_stand,ewc --skip-unreconstructable
```
