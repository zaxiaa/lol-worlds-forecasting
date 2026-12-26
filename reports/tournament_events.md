# International tournament backtest: 2023–2026

Offline snapshot `2026-10-29`; 20,000 draws per model/event/checkpoint; seed 2026.

## Protocol

- **cutoff:** Reuse fit_before_cutoff, strictly before each event's first series; frozen at both checkpoints
- **stages:** reach main bracket (8 MSI/EWC, 4 First Stand), top four, final, champion
- **rps:** Four-boundary normalized RPS; First Stand duplicates main/top-four boundary to retain the existing four-stage score
- **pooling:** Team-event weighted, all original entrants including known eliminated teams
- **uniform:** Exact equal-skill probabilities through the verified formats; direct seeds retain guaranteed qualification
- **seeds:** Worlds: seed + year*10 + checkpoint index; others add 100000*event family index
- **limitations:** Retrospective snapshot; structural draw slots fixed before event; unresolved formats/identities raise unless explicitly excluded; no significance claim

Worlds-only CLI defaults and its original reports remain unchanged. Expanded results use separate report files.
Ratings, tuning, calibration, identity evidence, region assignment and series noise use only games strictly before the first series. Qualification results condition only the later checkpoint; ratings remain frozen. Natural-log stage losses clip realized probabilities at 1e-6. RPS equals the average of the four nested stage Brier scores. Because formats and field sizes differ, pooled scores describe this event mix; the separate Worlds pool preserves the original benchmark.

## Reconstructed events

| Event | Teams | Series | Exclusive UTC cutoff | Knockout start | Champion |
|---|---:|---:|---|---|---|
| worlds_2023 | 16 | 40 | 2023-10-19T05:00:00 | 2023-11-02T08:00:00 | T1 |
| worlds_2024 | 16 | 40 | 2024-10-03T12:00:00 | 2024-10-17T12:00:00 | T1 |
| worlds_2025 | 16 | 40 | 2025-10-15T05:00:00 | 2025-10-28T07:00:00 | T1 |
| msi_2023 | 13 | 25 | 2023-05-02T12:00:00 | 2023-05-09T12:00:00 | JD Gaming |
| msi_2024 | 12 | 24 | 2024-05-01T08:00:00 | 2024-05-07T09:00:00 | Gen.G |
| msi_2025 | 10 | 19 | 2025-06-27T19:00:00 | 2025-07-02T00:00:00 | Gen.G |
| msi_2026 | 11 | 20 | 2026-06-28T03:00:00 | 2026-07-03T03:00:00 | Hanwha Life Esports |
| first_stand_2026 | 8 | 13 | 2026-03-16T13:00:00 | 2026-03-21T13:00:00 | Bilibili Gaming |
| ewc_2024 | 8 | 7 | 2024-07-04T15:00:00 | 2024-07-04T15:00:00 | T1 |

Skipped events: listed below; each raises by default.

- **first_stand_2025:** First Stand 2025: five-team Bo3 round robin is complete, but the three-way 1-3 qualification tie has no tiebreak rule in the snapshot stage/round/best-of fields
- **ewc_2025:** 2025: ambiguous or missing ID for AG.AL: []
  Format-only replay verified (12 teams, 18 series); no forecast/scoring.
  Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
  Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
  Third-place match verified and included in records; third/fourth share an RPS category, so it is not simulated.
  Two four-team GSL groups, all Bo1; two advance per group, plus four direct quarterfinal seeds.
- **ewc_2026:** 2026: ambiguous or missing ID for MIBR.LOS: []
  Format-only replay verified (16 teams, 28 series); no forecast/scoring.
  Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
  Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
  Third-place match verified and included in records; third/fourth share an RPS category, so it is not simulated.
  Four four-team GSL groups; opening/winners matches Bo1, elimination/deciders Bo3; two advance per group.

Worlds 2026 is outside the completed Worlds 2023–2025 benchmark; showmatches, online qualifiers and regional Road to MSI events are excluded.

### worlds_2023

- Existing Worlds Swiss and knockout implementation, unchanged.

### worlds_2024

- Existing Worlds Swiss and knockout implementation, unchanged.

### worlds_2025

- Existing Worlds Swiss and knockout implementation, unchanged.

### msi_2023

- Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
- Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
- Eight-team Bo5 double elimination, no grand-final reset; top four includes both upper-final teams and both lower-round-3 teams.
- Two four-team GSL Bo3 groups: each winner qualifies; the runners-up play a Bo5 last-chance qualifier (three advance).

### msi_2024

- Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
- Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
- Eight-team Bo5 double elimination, no grand-final reset; top four includes both upper-final teams and both lower-round-3 teams.
- Two four-team GSL Bo3 groups, two advance from each (four direct main-bracket seeds).

### msi_2025

- Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
- Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
- Eight-team Bo5 double elimination, no grand-final reset; top four includes both upper-final teams and both lower-round-3 teams.
- One four-team GSL Bo5 group, two advance (six direct seeds).

### msi_2026

- Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
- Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
- Eight-team Bo5 double elimination, no grand-final reset; top four includes both upper-final teams and both lower-round-3 teams.
- Four-team Bo5 double-elimination play-in with an additional final: only its winner advances (seven direct seeds).

### first_stand_2026

- Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
- Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
- Two four-team GSL groups, all Bo5; two advance per group to cross-group Bo5 semifinals.

### ewc_2024

- Feeder slots inferred from chronological winner/loser progression; replay verified against every result.
- Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs.
- Eight-team single elimination; no group stage, so both checkpoints have the same information.

## Pooled scores

| Pool | Checkpoint | Model | Teams | RPS | Main LL | Top-four LL | Final LL | Champion LL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| worlds | pre_event | region_elo | 48 | 0.111954 | 0.422769 | 0.359276 | 0.383061 | 0.311214 |
| worlds | pre_event | plain_elo | 48 | 0.145504 | 0.628614 | 0.543052 | 0.418277 | 0.271597 |
| worlds | pre_event | uniform | 48 | 0.151367 | 0.693147 | 0.562335 | 0.376770 | 0.233792 |
| worlds | pre_knockout | region_elo | 48 | 0.071740 | -0.000000 | 0.281854 | 0.396058 | 0.319832 |
| worlds | pre_knockout | plain_elo | 48 | 0.076993 | -0.000000 | 0.354534 | 0.343718 | 0.237089 |
| worlds | pre_knockout | uniform | 48 | 0.068359 | -0.000000 | 0.346574 | 0.281168 | 0.188385 |
| non_worlds | pre_event | region_elo | 62 | 0.103185 | 0.185013 | 0.354470 | 0.460930 | 0.268562 |
| non_worlds | pre_event | plain_elo | 62 | 0.130138 | 0.348897 | 0.534655 | 0.424765 | 0.271859 |
| non_worlds | pre_event | uniform | 62 | 0.136963 | 0.345239 | 0.575009 | 0.450539 | 0.290890 |
| non_worlds | pre_knockout | region_elo | 62 | 0.082054 | -0.000000 | 0.279739 | 0.456964 | 0.262060 |
| non_worlds | pre_knockout | plain_elo | 62 | 0.083520 | -0.000000 | 0.387267 | 0.371433 | 0.247047 |
| non_worlds | pre_knockout | uniform | 62 | 0.095262 | -0.000000 | 0.447192 | 0.407516 | 0.279357 |
| all | pre_event | region_elo | 110 | 0.107012 | 0.288761 | 0.356567 | 0.426951 | 0.287174 |
| all | pre_event | plain_elo | 110 | 0.136843 | 0.470955 | 0.538319 | 0.421934 | 0.271744 |
| all | pre_event | uniform | 110 | 0.143248 | 0.497053 | 0.569479 | 0.418349 | 0.265974 |
| all | pre_knockout | region_elo | 110 | 0.077553 | -0.000000 | 0.280662 | 0.430387 | 0.287269 |
| all | pre_knockout | plain_elo | 110 | 0.080672 | -0.000000 | 0.372983 | 0.359339 | 0.242702 |
| all | pre_knockout | uniform | 110 | 0.083523 | -0.000000 | 0.403286 | 0.352382 | 0.239660 |

## Interpretation

The scored pool has 9 events and 110 team-event observations per checkpoint. Pre-event RPS is 0.107012 for RegionElo, 0.136843 for plain Elo and 0.143248 for uniform. Before knockouts the corresponding values are 0.077553, 0.080672 and 0.083523.

The all-event knockout champion log-loss is 0.287269 for RegionElo versus 0.239660 for uniform; an RPS gain does not establish good title calibration. Lower knockout RPS also benefits from known qualification outcomes, rather than updated ratings. The separate Worlds pool preserves the original benchmark exactly.

The sample still has dependent outcomes within events and repeated teams across events. Format and field-size differences affect pooled scores, and 3 exclusions constrain coverage. At 20,000 draws a single Monte Carlo probability has at most about 0.35 percentage points standard error. Fixed structural draw slots, the original Worlds draw approximations, and retrospective snapshot revisions remain limitations. No statistical significance claim is made. See tournament_scale_events.md for the held-out uncertainty-selection gate.

## Per-event scores

| Pool | Checkpoint | Model | Teams | RPS | Main LL | Top-four LL | Final LL | Champion LL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| worlds_2023 | pre_event | region_elo | 16 | 0.114885 | 0.424844 | 0.330254 | 0.498731 | 0.506031 |
| worlds_2023 | pre_event | plain_elo | 16 | 0.141543 | 0.562640 | 0.526897 | 0.458256 | 0.282726 |
| worlds_2023 | pre_event | uniform | 16 | 0.151367 | 0.693147 | 0.562335 | 0.376770 | 0.233792 |
| worlds_2023 | pre_knockout | region_elo | 16 | 0.082297 | -0.000000 | 0.349348 | 0.535668 | 0.537470 |
| worlds_2023 | pre_knockout | plain_elo | 16 | 0.084096 | -0.000000 | 0.365868 | 0.392168 | 0.259336 |
| worlds_2023 | pre_knockout | uniform | 16 | 0.068359 | -0.000000 | 0.346574 | 0.281168 | 0.188385 |
| worlds_2024 | pre_event | region_elo | 16 | 0.120483 | 0.463230 | 0.408816 | 0.323011 | 0.245703 |
| worlds_2024 | pre_event | plain_elo | 16 | 0.152628 | 0.690946 | 0.565630 | 0.392603 | 0.306050 |
| worlds_2024 | pre_event | uniform | 16 | 0.151367 | 0.693147 | 0.562335 | 0.376770 | 0.233792 |
| worlds_2024 | pre_knockout | region_elo | 16 | 0.082272 | -0.000000 | 0.305248 | 0.366870 | 0.257585 |
| worlds_2024 | pre_knockout | plain_elo | 16 | 0.074015 | -0.000000 | 0.341908 | 0.316493 | 0.263927 |
| worlds_2024 | pre_knockout | uniform | 16 | 0.068359 | -0.000000 | 0.346574 | 0.281168 | 0.188385 |
| worlds_2025 | pre_event | region_elo | 16 | 0.100493 | 0.380234 | 0.338756 | 0.327442 | 0.181908 |
| worlds_2025 | pre_event | plain_elo | 16 | 0.142342 | 0.632257 | 0.536627 | 0.403971 | 0.226014 |
| worlds_2025 | pre_event | uniform | 16 | 0.151367 | 0.693147 | 0.562335 | 0.376770 | 0.233792 |
| worlds_2025 | pre_knockout | region_elo | 16 | 0.050650 | -0.000000 | 0.190967 | 0.285636 | 0.164442 |
| worlds_2025 | pre_knockout | plain_elo | 16 | 0.072866 | -0.000000 | 0.355825 | 0.322493 | 0.188004 |
| worlds_2025 | pre_knockout | uniform | 16 | 0.068359 | -0.000000 | 0.346574 | 0.281168 | 0.188385 |
| msi_2023 | pre_event | region_elo | 13 | 0.106682 | 0.176071 | 0.040039 | 0.781431 | 0.448731 |
| msi_2023 | pre_event | plain_elo | 13 | 0.138020 | 0.583455 | 0.467140 | 0.428267 | 0.211799 |
| msi_2023 | pre_event | uniform | 13 | 0.126390 | 0.407116 | 0.507168 | 0.430248 | 0.230588 |
| msi_2023 | pre_knockout | region_elo | 13 | 0.092846 | -0.000000 | 0.030526 | 0.782208 | 0.440278 |
| msi_2023 | pre_knockout | plain_elo | 13 | 0.060107 | -0.000000 | 0.276065 | 0.316514 | 0.163165 |
| msi_2023 | pre_knockout | uniform | 13 | 0.084135 | -0.000000 | 0.426552 | 0.346052 | 0.231859 |
| msi_2024 | pre_event | region_elo | 12 | 0.081348 | 0.248424 | 0.264491 | 0.301282 | 0.095410 |
| msi_2024 | pre_event | plain_elo | 12 | 0.117676 | 0.418535 | 0.484738 | 0.330884 | 0.225199 |
| msi_2024 | pre_event | uniform | 12 | 0.129557 | 0.462098 | 0.514388 | 0.368017 | 0.249695 |
| msi_2024 | pre_knockout | region_elo | 12 | 0.061017 | -0.000000 | 0.272829 | 0.302401 | 0.094725 |
| msi_2024 | pre_knockout | plain_elo | 12 | 0.071498 | -0.000000 | 0.383656 | 0.293526 | 0.206410 |
| msi_2024 | pre_knockout | uniform | 12 | 0.091146 | -0.000000 | 0.462098 | 0.374890 | 0.251180 |
| msi_2025 | pre_event | region_elo | 10 | 0.026706 | 0.073118 | 0.216083 | 0.107767 | 0.085316 |
| msi_2025 | pre_event | plain_elo | 10 | 0.128531 | 0.259388 | 0.593460 | 0.442855 | 0.268382 |
| msi_2025 | pre_event | uniform | 10 | 0.138672 | 0.277259 | 0.640822 | 0.445744 | 0.300525 |
| msi_2025 | pre_knockout | region_elo | 10 | 0.022443 | -0.000000 | 0.204181 | 0.110567 | 0.086330 |
| msi_2025 | pre_knockout | plain_elo | 10 | 0.100239 | -0.000000 | 0.518267 | 0.428739 | 0.259424 |
| msi_2025 | pre_knockout | uniform | 10 | 0.109375 | -0.000000 | 0.554518 | 0.449868 | 0.301416 |
| msi_2026 | pre_event | region_elo | 11 | 0.065757 | 0.037560 | 0.429196 | 0.191534 | 0.148941 |
| msi_2026 | pre_event | plain_elo | 11 | 0.090405 | 0.127896 | 0.432840 | 0.322789 | 0.260538 |
| msi_2026 | pre_event | uniform | 11 | 0.110884 | 0.204486 | 0.489651 | 0.406287 | 0.273420 |
| msi_2026 | pre_knockout | region_elo | 11 | 0.074772 | -0.000000 | 0.488159 | 0.217829 | 0.159088 |
| msi_2026 | pre_knockout | plain_elo | 11 | 0.088471 | -0.000000 | 0.467256 | 0.336813 | 0.263647 |
| msi_2026 | pre_knockout | uniform | 11 | 0.099432 | -0.000000 | 0.504107 | 0.408971 | 0.274015 |
| first_stand_2026 | pre_event | region_elo | 8 | 0.227678 | 0.632054 | 0.632054 | 0.887295 | 0.559184 |
| first_stand_2026 | pre_event | plain_elo | 8 | 0.182904 | 0.627943 | 0.627943 | 0.540753 | 0.344263 |
| first_stand_2026 | pre_event | uniform | 8 | 0.199219 | 0.693147 | 0.693147 | 0.562335 | 0.376770 |
| first_stand_2026 | pre_knockout | region_elo | 8 | 0.111219 | -0.000000 | -0.000000 | 0.818565 | 0.510328 |
| first_stand_2026 | pre_knockout | plain_elo | 8 | 0.056679 | -0.000000 | -0.000000 | 0.368809 | 0.265312 |
| first_stand_2026 | pre_knockout | uniform | 8 | 0.054688 | -0.000000 | -0.000000 | 0.346574 | 0.281168 |
| ewc_2024 | pre_event | region_elo | 8 | 0.152829 | -0.000000 | 0.793040 | 0.565096 | 0.338428 |
| ewc_2024 | pre_event | plain_elo | 8 | 0.139895 | -0.000000 | 0.692444 | 0.561511 | 0.386954 |
| ewc_2024 | pre_event | uniform | 8 | 0.136719 | -0.000000 | 0.693147 | 0.562335 | 0.376770 |
| ewc_2024 | pre_knockout | region_elo | 8 | 0.151433 | -0.000000 | 0.782685 | 0.560492 | 0.336434 |
| ewc_2024 | pre_knockout | plain_elo | 8 | 0.138738 | -0.000000 | 0.686922 | 0.556130 | 0.387748 |
| ewc_2024 | pre_knockout | uniform | 8 | 0.136719 | -0.000000 | 0.693147 | 0.562335 | 0.376770 |

## Cutoff audits

| Event | Model | Fit seconds | Games | Latest training UTC | Latest calibration UTC | On/after cutoff |
|---|---|---:|---:|---|---|---:|
| worlds_2023 | region_elo | 41.9 | 53308 | 2023-10-18T19:32:35 | 2022-10-29T23:50:51 | 0 |
| worlds_2023 | plain_elo | 12.7 | 53308 | 2023-10-18T19:32:35 | 2022-10-29T23:50:51 | 0 |
| worlds_2024 | region_elo | 51.4 | 63101 | 2024-10-02T19:10:52 | 2023-11-19T10:44:06 | 0 |
| worlds_2024 | plain_elo | 14.3 | 63101 | 2024-10-02T19:10:52 | 2023-11-19T10:44:06 | 0 |
| worlds_2025 | region_elo | 58.5 | 73707 | 2025-10-14T11:19:25 | 2024-11-02T17:53:48 | 0 |
| worlds_2025 | plain_elo | 17.5 | 73707 | 2025-10-14T11:19:25 | 2024-11-02T17:53:48 | 0 |
| msi_2023 | region_elo | 108.0 | 47716 | 2023-05-01T12:50:36 | 2022-10-29T23:50:51 | 0 |
| msi_2023 | plain_elo | 11.4 | 47716 | 2023-05-01T12:50:36 | 2022-10-29T23:50:51 | 0 |
| msi_2024 | region_elo | 38.6 | 57952 | 2024-05-01T07:41:32 | 2023-11-19T10:44:06 | 0 |
| msi_2024 | plain_elo | 11.3 | 57952 | 2024-05-01T07:41:32 | 2023-11-19T10:44:06 | 0 |
| msi_2025 | region_elo | 52.6 | 70247 | 2025-06-26T17:05:26 | 2024-11-02T17:53:48 | 0 |
| msi_2025 | plain_elo | 14.8 | 70247 | 2025-06-26T17:05:26 | 2024-11-02T17:53:48 | 0 |
| msi_2026 | region_elo | 55.3 | 80013 | 2026-06-21T11:38:09 | 2025-11-02T09:00:36 | 0 |
| msi_2026 | plain_elo | 17.0 | 80013 | 2026-06-21T11:38:09 | 2025-11-02T09:00:36 | 0 |
| first_stand_2026 | region_elo | 50.2 | 76204 | 2026-03-15T19:09:37 | 2025-11-02T09:00:36 | 0 |
| first_stand_2026 | plain_elo | 15.7 | 76204 | 2026-03-15T19:09:37 | 2025-11-02T09:00:36 | 0 |
| ewc_2024 | region_elo | 40.3 | 60362 | 2024-07-04T12:55:13 | 2023-11-19T10:44:06 | 0 |
| ewc_2024 | plain_elo | 11.7 | 60362 | 2024-07-04T12:55:13 | 2023-11-19T10:44:06 | 0 |

Full reconstruction nodes, per-team records/probabilities, identity evidence, tuning grids and training-ID hashes are in the JSON.

## Reproduce

```powershell
.venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot 2026-10-29 --events worlds,msi,first_stand,ewc --skip-unreconstructable
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29 --events worlds,msi,first_stand,ewc --skip-unreconstructable
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```
