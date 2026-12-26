# Tournament uncertainty: leave one international event out

Offline snapshot `2026-10-30T0939`; grid 1, 1.25, 1.5, 2, 2.5, 3.

Each fold removes the entire held-out event (all teams, both checkpoints), then selects the smallest multiplier minimizing team-weighted pooled RPS averaged equally across checkpoints. Ratings, calibration and series noise are re-fitted strictly before the event's first series, using the existing cutoff pipeline. One content-addressed fit per event and model variant is reused across checkpoints, both reports and all grid values. Selection uses 10,000 draws; all choices are frozen before 20,000-draw reporting runs. Shared seeds are as in tournament_events_all.md. Selection simulations and reporting simulations share seeds; held-out results never enter that fold's selection. This is retrospective cross-validation: training folds may include chronologically later events, whose cutoff-fitted ratings can include earlier held-out games as history; it is not a chronological deployment test.

Stages and normalized RPS match tournament_events_all.md. First Stand has coincident main/top-four thresholds. Uniform uses exact equal-skill probabilities with identical format slots. Outcomes within tournaments are dependent; Monte Carlo error remains, and this is not evidence of statistical significance.

## Event folds

| Held-out event | Chosen scale | Pre-event RPS | Pre-knockout RPS |
|---|---:|---:|---:|
| ewc_2024 | 1 | 0.152829 | 0.151433 |
| first_stand_2026 | 1 | 0.227678 | 0.111219 |
| msi_2017 | 1 | 0.050942 | 0.003348 |
| msi_2018 | 1 | 0.043871 | 0.027835 |
| msi_2019 | 1 | 0.198638 | 0.184975 |
| msi_2021 | 1 | 0.090367 | 0.024233 |
| msi_2022 | 1 | 0.072037 | 0.027320 |
| msi_2023 | 1 | 0.106682 | 0.092846 |
| msi_2024 | 1 | 0.081348 | 0.061017 |
| msi_2025 | 1 | 0.026706 | 0.022443 |
| msi_2026 | 1 | 0.065757 | 0.074772 |
| worlds_2017 | 1 | 0.076151 | 0.022495 |
| worlds_2018 | 1 | 0.096491 | 0.075744 |
| worlds_2019 | 1 | 0.090047 | 0.049752 |
| worlds_2020 | 1 | 0.076240 | 0.047980 |
| worlds_2021 | 1 | 0.096919 | 0.034885 |
| worlds_2022 | 1 | 0.086276 | 0.060621 |
| worlds_2023 | 1 | 0.114885 | 0.082297 |
| worlds_2024 | 1 | 0.120483 | 0.082272 |
| worlds_2025 | 1 | 0.100493 | 0.050650 |

## Pooled held-out scores

| Pool | Checkpoint | Model | Teams | RPS | Main LL | Top-four LL | Final LL | Champion LL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| worlds | pre_event | loeo | 180 | 0.093545 | 0.410106 | 0.364585 | 0.278608 | 0.197649 |
| worlds | pre_event | scale_1 | 180 | 0.093545 | 0.410106 | 0.364585 | 0.278608 | 0.197649 |
| worlds | pre_event | uniform | 180 | 0.126464 | 0.625693 | 0.475885 | 0.307399 | 0.193231 |
| worlds | pre_knockout | loeo | 180 | 0.054862 | -0.000000 | 0.273397 | 0.264174 | 0.195685 |
| worlds | pre_knockout | scale_1 | 180 | 0.054862 | -0.000000 | 0.273397 | 0.264174 | 0.195685 |
| worlds | pre_knockout | uniform | 180 | 0.054688 | -0.000000 | 0.277259 | 0.224934 | 0.150708 |
| non_worlds | pre_event | loeo | 117 | 0.091045 | 0.225410 | 0.301897 | 0.357217 | 0.271889 |
| non_worlds | pre_event | scale_1 | 117 | 0.091045 | 0.225410 | 0.301897 | 0.357217 | 0.271889 |
| non_worlds | pre_event | uniform | 117 | 0.129872 | 0.363005 | 0.528249 | 0.424498 | 0.279260 |
| non_worlds | pre_knockout | loeo | 117 | 0.061517 | -0.000000 | 0.148238 | 0.343401 | 0.258705 |
| non_worlds | pre_knockout | scale_1 | 117 | 0.061517 | -0.000000 | 0.148238 | 0.343401 | 0.258705 |
| non_worlds | pre_knockout | uniform | 117 | 0.069177 | -0.000000 | 0.236973 | 0.334435 | 0.244161 |
| all | pre_event | loeo | 297 | 0.092560 | 0.337347 | 0.339890 | 0.309575 | 0.226895 |
| all | pre_event | scale_1 | 297 | 0.092560 | 0.337347 | 0.339890 | 0.309575 | 0.226895 |
| all | pre_event | uniform | 297 | 0.127807 | 0.522210 | 0.496513 | 0.353529 | 0.227121 |
| all | pre_knockout | loeo | 297 | 0.057484 | -0.000000 | 0.224092 | 0.295385 | 0.220511 |
| all | pre_knockout | scale_1 | 297 | 0.057484 | -0.000000 | 0.224092 | 0.295385 | 0.220511 |
| all | pre_knockout | uniform | 297 | 0.060396 | -0.000000 | 0.261389 | 0.268071 | 0.187523 |

## All-event selection

| Scale | Selection mean RPS |
|---:|---:|
| 1 | 0.075023 |
| 1.25 | 0.075401 |
| 1.5 | 0.075757 |
| 2 | 0.076569 |
| 2.5 | 0.077427 |
| 3 | 0.078235 |

All-event selected scale: **1**. The pooled held-out RPS gate does not support a non-1 scale at both checkpoints; **forecast default remains 1.0**.

The all-event fit is a deployment candidate; its in-sample scores are kept separately in JSON. The gate uses all-event held-out results, with Worlds-only and non-Worlds pools shown separately above.

Skipped events: msi_2020: MSI 2020 was cancelled; first_stand_2025: First Stand 2025: five-team Bo3 round robin is complete, but the three-way 1-3 qualification tie has no tiebreak rule in the snapshot stage/round/best-of fields; ewc_2025: 2025: ambiguous or missing ID for AG.AL: []; ewc_2026: 2026: ambiguous or missing ID for MIBR.LOS: []

See tournament_events_all.md for every reconstructed format and the full cutoff audit. See JSON for each fold's training event list, per-event stage scores, grid losses, fitted parameters and training-ID hashes.

Calibration runtime (using shared fit cache): 0.84 minutes.

## Reproduce

```powershell
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-30T0939 --events worlds,msi,first_stand,ewc --since 2017 --skip-unreconstructable
```
