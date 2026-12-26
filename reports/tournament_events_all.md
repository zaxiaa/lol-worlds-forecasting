# International tournament backtest: 2017-2026

Offline snapshot `2026-10-30T0939`; 20,000 draws per model/event/checkpoint; seed 2026.

## Protocol

- **cutoff:** Reuse fit_before_cutoff, strictly before each event's first series; frozen at both checkpoints
- **stages:** reach main bracket (8 MSI/EWC, 4 First Stand), top four, final, champion
- **rps:** Four-boundary normalized RPS; First Stand duplicates main/top-four boundary to retain the existing four-stage score
- **pooling:** Team-event weighted, all original entrants including known eliminated teams
- **uniform:** Exact equal-skill probabilities through the verified formats; direct seeds retain guaranteed qualification
- **seeds:** Worlds: seed + year*10 + checkpoint index; others add 100000*event family index
- **limitations:** Retrospective snapshot; structural draw slots fixed before event; unresolved formats/identities raise unless explicitly excluded; no significance claim
- **training_start_year:** 2014 for pre-2023 events; 2019 for the original pool, preserving its fits
- **old_msi_stages:** 2017-22: main six-team round robin, top four, final, champion; 2021-22 first groups precede main/rumble

Worlds-only CLI defaults and its original reports remain unchanged. Expanded results use separate report files.
Ratings, tuning, calibration, identity evidence, region assignment and series noise use only games strictly before the first series. Qualification results condition only the later checkpoint; ratings remain frozen. Natural-log stage losses clip realized probabilities at 1e-6. RPS equals the average of the four nested stage Brier scores. Because formats and field sizes differ, pooled scores describe this event mix; the Worlds pool now includes the earlier events.

## Reconstructed events

| Event | Teams | Series | Exclusive UTC cutoff | Knockout start | Champion |
|---|---:|---:|---|---|---|
| worlds_2017 | 24 | 88 | 2017-09-23T05:30:00 | 2017-10-19T08:00:00 | Samsung Galaxy |
| worlds_2018 | 24 | 88 | 2018-10-01T08:00:00 | 2018-10-20T04:00:00 | Invictus Gaming |
| worlds_2019 | 16 | 57 | 2019-10-12T12:00:00 | 2019-10-26T10:00:00 | FunPlus Phoenix |
| worlds_2020 | 22 | 84 | 2020-09-25T08:00:00 | 2020-10-15T10:00:00 | DAMWON Gaming |
| worlds_2021 | 22 | 87 | 2021-10-05T11:00:00 | 2021-10-22T12:00:00 | EDward Gaming |
| worlds_2022 | 24 | 94 | 2022-09-29T20:00:00 | 2022-10-20T21:00:00 | DRX |
| worlds_2023 | 16 | 40 | 2023-10-19T05:00:00 | 2023-11-02T08:00:00 | T1 |
| worlds_2024 | 16 | 40 | 2024-10-03T12:00:00 | 2024-10-17T12:00:00 | T1 |
| worlds_2025 | 16 | 40 | 2025-10-15T05:00:00 | 2025-10-28T07:00:00 | T1 |
| msi_2017 | 13 | 61 | 2017-04-28T18:00:00 | 2017-05-19T18:00:00 | SK Telecom T1 |
| msi_2018 | 14 | 61 | 2018-05-03T11:00:00 | 2018-05-18T10:00:00 | Royal Never Give Up |
| msi_2019 | 6 | 33 | 2019-05-10T10:00:00 | 2019-05-17T10:00:00 | G2 Esports |
| msi_2021 | 11 | 70 | 2021-05-06T13:00:00 | 2021-05-21T13:00:00 | Royal Never Give Up |
| msi_2022 | 11 | 69 | 2022-05-10T08:00:00 | 2022-05-27T08:00:00 | Royal Never Give Up |
| msi_2023 | 13 | 25 | 2023-05-02T12:00:00 | 2023-05-09T12:00:00 | JD Gaming |
| msi_2024 | 12 | 24 | 2024-05-01T08:00:00 | 2024-05-07T09:00:00 | Gen.G |
| msi_2025 | 10 | 19 | 2025-06-27T19:00:00 | 2025-07-02T00:00:00 | Gen.G |
| msi_2026 | 11 | 20 | 2026-06-28T03:00:00 | 2026-07-03T03:00:00 | Hanwha Life Esports |
| first_stand_2026 | 8 | 13 | 2026-03-16T13:00:00 | 2026-03-21T13:00:00 | Bilibili Gaming |
| ewc_2024 | 8 | 7 | 2024-07-04T15:00:00 | 2024-07-04T15:00:00 | T1 |

Skipped events: listed below; each raises by default.

- **msi_2020:** MSI 2020 was cancelled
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

Worlds 2026 is outside the completed Worlds 2017–2025 benchmark; showmatches, online qualifiers and regional Road to MSI events are excluded.

### worlds_2017

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### worlds_2018

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### worlds_2019

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Play-in excluded; main event retained: 2019: no pre-Swiss domestic region for MEGA

### worlds_2020

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### worlds_2021

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### worlds_2022

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### worlds_2023

- Existing Worlds Swiss and knockout implementation, unchanged.

### worlds_2024

- Existing Worlds Swiss and knockout implementation, unchanged.

### worlds_2025

- Existing Worlds Swiss and knockout implementation, unchanged.

### msi_2017

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### msi_2018

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.
- Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.

### msi_2019

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- Play-in excluded; main event retained: 2019: ambiguous or missing ID for MEGA: []

### msi_2021

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.

### msi_2022

- Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.
- Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.
- Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized.
- MSI 2022: excluded the three voided initial RNG games, retaining their replays; IDs: 2022 Mid-Season Invitational_Groups Day 2_6, 2022 Mid-Season Invitational_Groups Day 3_4, 2022 Mid-Season Invitational_Groups Day 1_5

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
| worlds | pre_event | region_elo | 180 | 0.093545 | 0.410106 | 0.364585 | 0.278608 | 0.197649 |
| worlds | pre_event | plain_elo | 180 | 0.121454 | 0.607512 | 0.469107 | 0.307554 | 0.202662 |
| worlds | pre_event | uniform | 180 | 0.126464 | 0.625693 | 0.475885 | 0.307399 | 0.193231 |
| worlds | pre_knockout | region_elo | 180 | 0.054862 | -0.000000 | 0.273397 | 0.264174 | 0.195685 |
| worlds | pre_knockout | plain_elo | 180 | 0.054023 | -0.000000 | 0.264749 | 0.232753 | 0.165887 |
| worlds | pre_knockout | uniform | 180 | 0.054688 | -0.000000 | 0.277259 | 0.224934 | 0.150708 |
| non_worlds | pre_event | region_elo | 117 | 0.091045 | 0.225410 | 0.301897 | 0.357217 | 0.271889 |
| non_worlds | pre_event | plain_elo | 117 | 0.121033 | 0.359851 | 0.474829 | 0.393177 | 0.267139 |
| non_worlds | pre_event | uniform | 117 | 0.129872 | 0.363005 | 0.528249 | 0.424498 | 0.279260 |
| non_worlds | pre_knockout | region_elo | 117 | 0.061517 | -0.000000 | 0.148238 | 0.343401 | 0.258705 |
| non_worlds | pre_knockout | plain_elo | 117 | 0.063456 | -0.000000 | 0.205219 | 0.312426 | 0.233938 |
| non_worlds | pre_knockout | uniform | 117 | 0.069177 | -0.000000 | 0.236973 | 0.334435 | 0.244161 |
| all | pre_event | region_elo | 297 | 0.092560 | 0.337347 | 0.339890 | 0.309575 | 0.226895 |
| all | pre_event | plain_elo | 297 | 0.121288 | 0.509949 | 0.471361 | 0.341284 | 0.228062 |
| all | pre_event | uniform | 297 | 0.127807 | 0.522210 | 0.496513 | 0.353529 | 0.227121 |
| all | pre_knockout | region_elo | 297 | 0.057484 | -0.000000 | 0.224092 | 0.295385 | 0.220511 |
| all | pre_knockout | plain_elo | 297 | 0.057739 | -0.000000 | 0.241297 | 0.264139 | 0.192695 |
| all | pre_knockout | uniform | 297 | 0.060396 | -0.000000 | 0.261389 | 0.268071 | 0.187523 |

## Interpretation

The scored pool has 20 events and 297 team-event observations per checkpoint. Pre-event RPS is 0.092560 for RegionElo, 0.121288 for plain Elo and 0.127807 for uniform. Before knockouts the corresponding values are 0.057484, 0.057739 and 0.060396.

The all-event knockout champion log-loss is 0.220511 for RegionElo versus 0.187523 for uniform; an RPS gain does not establish good title calibration. Lower knockout RPS also benefits from known qualification outcomes, rather than updated ratings. The original nine-event fits and probabilities are retained exactly.

The sample still has dependent outcomes within events and repeated teams across events. Format and field-size differences affect pooled scores, and 4 exclusions constrain coverage. At 20,000 draws a single Monte Carlo probability has at most about 0.35 percentage points standard error. Fixed structural draw slots, the original Worlds draw approximations, and retrospective snapshot revisions remain limitations. No statistical significance claim is made. See tournament_scale_all.md for the held-out uncertainty-selection gate.

## Per-event scores

| Pool | Checkpoint | Model | Teams | RPS | Main LL | Top-four LL | Final LL | Champion LL |
|---|---|---|---:|---:|---:|---:|---:|---:|
| worlds_2017 | pre_event | region_elo | 24 | 0.076151 | 0.453699 | 0.275374 | 0.095406 | 0.093752 |
| worlds_2017 | pre_event | plain_elo | 24 | 0.118895 | 0.697618 | 0.433278 | 0.205239 | 0.151041 |
| worlds_2017 | pre_event | uniform | 24 | 0.115994 | 0.638914 | 0.424586 | 0.250205 | 0.155631 |
| worlds_2017 | pre_knockout | region_elo | 24 | 0.022495 | -0.000000 | 0.110489 | 0.072475 | 0.102615 |
| worlds_2017 | pre_knockout | plain_elo | 24 | 0.034043 | -0.000000 | 0.188049 | 0.119957 | 0.113395 |
| worlds_2017 | pre_knockout | uniform | 24 | 0.045573 | -0.000000 | 0.231049 | 0.187445 | 0.125590 |
| worlds_2018 | pre_event | region_elo | 24 | 0.096491 | 0.372169 | 0.549820 | 0.255331 | 0.066975 |
| worlds_2018 | pre_event | plain_elo | 24 | 0.113382 | 0.616209 | 0.490513 | 0.217933 | 0.126361 |
| worlds_2018 | pre_event | uniform | 24 | 0.119466 | 0.638914 | 0.478722 | 0.250205 | 0.155631 |
| worlds_2018 | pre_knockout | region_elo | 24 | 0.075744 | -0.000000 | 0.565602 | 0.252078 | 0.083905 |
| worlds_2018 | pre_knockout | plain_elo | 24 | 0.044494 | -0.000000 | 0.252933 | 0.160252 | 0.104932 |
| worlds_2018 | pre_knockout | uniform | 24 | 0.045573 | -0.000000 | 0.231049 | 0.187445 | 0.125590 |
| worlds_2019 | pre_event | region_elo | 16 | 0.090047 | 0.423450 | 0.354944 | 0.261479 | 0.109507 |
| worlds_2019 | pre_event | plain_elo | 16 | 0.113036 | 0.549844 | 0.431979 | 0.277573 | 0.170004 |
| worlds_2019 | pre_event | uniform | 16 | 0.151367 | 0.693147 | 0.562335 | 0.376770 | 0.233792 |
| worlds_2019 | pre_knockout | region_elo | 16 | 0.049752 | -0.000000 | 0.244110 | 0.245326 | 0.110392 |
| worlds_2019 | pre_knockout | plain_elo | 16 | 0.057172 | -0.000000 | 0.290871 | 0.240289 | 0.159041 |
| worlds_2019 | pre_knockout | uniform | 16 | 0.068359 | -0.000000 | 0.346574 | 0.281168 | 0.188385 |
| worlds_2020 | pre_event | region_elo | 22 | 0.076240 | 0.337503 | 0.312090 | 0.239948 | 0.146235 |
| worlds_2020 | pre_event | plain_elo | 22 | 0.103775 | 0.510951 | 0.418339 | 0.291701 | 0.150915 |
| worlds_2020 | pre_event | uniform | 22 | 0.101030 | 0.479509 | 0.404556 | 0.273051 | 0.169804 |
| worlds_2020 | pre_knockout | region_elo | 22 | 0.047980 | -0.000000 | 0.223856 | 0.221505 | 0.134696 |
| worlds_2020 | pre_knockout | plain_elo | 22 | 0.049453 | -0.000000 | 0.246357 | 0.225633 | 0.116868 |
| worlds_2020 | pre_knockout | uniform | 22 | 0.049716 | -0.000000 | 0.252054 | 0.204486 | 0.137007 |
| worlds_2021 | pre_event | region_elo | 22 | 0.096919 | 0.506125 | 0.374337 | 0.209110 | 0.129982 |
| worlds_2021 | pre_event | plain_elo | 22 | 0.115455 | 0.609251 | 0.439388 | 0.254542 | 0.170810 |
| worlds_2021 | pre_event | uniform | 22 | 0.114666 | 0.605536 | 0.404556 | 0.273051 | 0.169804 |
| worlds_2021 | pre_knockout | region_elo | 22 | 0.034885 | -0.000000 | 0.193308 | 0.147669 | 0.101857 |
| worlds_2021 | pre_knockout | plain_elo | 22 | 0.042148 | -0.000000 | 0.221277 | 0.168190 | 0.127719 |
| worlds_2021 | pre_knockout | uniform | 22 | 0.049716 | -0.000000 | 0.252054 | 0.204486 | 0.137007 |
| worlds_2022 | pre_event | region_elo | 24 | 0.086276 | 0.348762 | 0.324791 | 0.386745 | 0.373012 |
| worlds_2022 | pre_event | plain_elo | 24 | 0.111300 | 0.591874 | 0.434173 | 0.361160 | 0.291120 |
| worlds_2022 | pre_event | uniform | 24 | 0.111654 | 0.571854 | 0.424586 | 0.299771 | 0.203219 |
| worlds_2022 | pre_knockout | region_elo | 24 | 0.060621 | -0.000000 | 0.265534 | 0.362675 | 0.351019 |
| worlds_2022 | pre_knockout | plain_elo | 24 | 0.050568 | -0.000000 | 0.212988 | 0.256807 | 0.221414 |
| worlds_2022 | pre_knockout | uniform | 24 | 0.045573 | -0.000000 | 0.231049 | 0.187445 | 0.125590 |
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
| msi_2017 | pre_event | region_elo | 13 | 0.050942 | 0.357253 | 0.241071 | 0.099968 | 0.013005 |
| msi_2017 | pre_event | plain_elo | 13 | 0.073521 | 0.334115 | 0.249798 | 0.255971 | 0.157437 |
| msi_2017 | pre_event | uniform | 13 | 0.075671 | 0.284832 | 0.282380 | 0.284182 | 0.205958 |
| msi_2017 | pre_knockout | region_elo | 13 | 0.003348 | -0.000000 | -0.000000 | 0.056257 | 0.013087 |
| msi_2017 | pre_knockout | plain_elo | 13 | 0.028865 | -0.000000 | -0.000000 | 0.185550 | 0.152556 |
| msi_2017 | pre_knockout | uniform | 13 | 0.033654 | -0.000000 | -0.000000 | 0.213276 | 0.173026 |
| msi_2018 | pre_event | region_elo | 14 | 0.043871 | 0.114428 | 0.160450 | 0.106139 | 0.189470 |
| msi_2018 | pre_event | plain_elo | 14 | 0.058954 | 0.157192 | 0.221585 | 0.252393 | 0.187395 |
| msi_2018 | pre_event | uniform | 14 | 0.071243 | 0.175325 | 0.322513 | 0.265234 | 0.191512 |
| msi_2018 | pre_knockout | region_elo | 14 | 0.027835 | -0.000000 | -0.000000 | 0.098037 | 0.209580 |
| msi_2018 | pre_knockout | plain_elo | 14 | 0.037069 | -0.000000 | -0.000000 | 0.233079 | 0.175424 |
| msi_2018 | pre_knockout | uniform | 14 | 0.031250 | -0.000000 | -0.000000 | 0.198042 | 0.160667 |
| msi_2019 | pre_event | region_elo | 6 | 0.198638 | -0.000000 | 0.315451 | 1.223950 | 1.142236 |
| msi_2019 | pre_event | plain_elo | 6 | 0.155825 | -0.000000 | 0.613099 | 0.717796 | 0.493551 |
| msi_2019 | pre_event | uniform | 6 | 0.145833 | -0.000000 | 0.636514 | 0.636514 | 0.450561 |
| msi_2019 | pre_knockout | region_elo | 6 | 0.184975 | -0.000000 | -0.000000 | 1.316348 | 1.001487 |
| msi_2019 | pre_knockout | plain_elo | 6 | 0.091594 | -0.000000 | -0.000000 | 0.572780 | 0.426909 |
| msi_2019 | pre_knockout | uniform | 6 | 0.072917 | -0.000000 | -0.000000 | 0.462098 | 0.374890 |
| msi_2021 | pre_event | region_elo | 11 | 0.090367 | 0.426433 | 0.377157 | 0.222369 | 0.207071 |
| msi_2021 | pre_event | plain_elo | 11 | 0.152624 | 0.625579 | 0.571632 | 0.385763 | 0.301339 |
| msi_2021 | pre_event | uniform | 11 | 0.175505 | 0.677702 | 0.664515 | 0.461338 | 0.284444 |
| msi_2021 | pre_knockout | region_elo | 11 | 0.024233 | -0.000000 | -0.000000 | 0.129438 | 0.183233 |
| msi_2021 | pre_knockout | plain_elo | 11 | 0.038870 | -0.000000 | -0.000000 | 0.218245 | 0.233019 |
| msi_2021 | pre_knockout | uniform | 11 | 0.039773 | -0.000000 | -0.000000 | 0.252054 | 0.204486 |
| msi_2022 | pre_event | region_elo | 11 | 0.072037 | 0.360470 | 0.174837 | 0.058311 | 0.291577 |
| msi_2022 | pre_event | plain_elo | 11 | 0.154309 | 0.640496 | 0.553663 | 0.386815 | 0.313984 |
| msi_2022 | pre_event | uniform | 11 | 0.174242 | 0.677702 | 0.621787 | 0.493763 | 0.313394 |
| msi_2022 | pre_knockout | region_elo | 11 | 0.027320 | -0.000000 | -0.000000 | 0.038220 | 0.262913 |
| msi_2022 | pre_knockout | plain_elo | 11 | 0.034067 | -0.000000 | -0.000000 | 0.182939 | 0.226365 |
| msi_2022 | pre_knockout | uniform | 11 | 0.039773 | -0.000000 | -0.000000 | 0.252054 | 0.204486 |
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
| worlds_2017 | region_elo | 5.0 | 12221 | 2017-09-23T05:02:38 | 2016-10-23T00:06:36 | 0 |
| worlds_2017 | plain_elo | 1.3 | 12221 | 2017-09-23T05:02:38 | 2016-10-23T00:06:36 | 0 |
| worlds_2018 | region_elo | 6.0 | 18834 | 2018-10-01T07:45:21 | 2017-10-29T10:23:09 | 0 |
| worlds_2018 | plain_elo | 2.1 | 18834 | 2018-10-01T07:45:21 | 2017-10-29T10:23:09 | 0 |
| worlds_2019 | region_elo | 9.4 | 26987 | 2019-10-12T10:54:38 | 2018-11-03T09:34:26 | 0 |
| worlds_2019 | plain_elo | 3.3 | 26987 | 2019-10-12T10:54:38 | 2018-11-03T09:34:26 | 0 |
| worlds_2020 | region_elo | 13.8 | 36046 | 2020-09-25T07:42:21 | 2019-11-10T14:26:06 | 0 |
| worlds_2020 | plain_elo | 4.7 | 36046 | 2020-09-25T07:42:21 | 2019-11-10T14:26:06 | 0 |
| worlds_2021 | region_elo | 18.0 | 48386 | 2021-10-04T20:35:16 | 2020-10-31T13:23:26 | 0 |
| worlds_2021 | plain_elo | 5.8 | 48386 | 2021-10-04T20:35:16 | 2020-10-31T13:23:26 | 0 |
| worlds_2022 | region_elo | 23.9 | 60799 | 2022-09-29T01:57:20 | 2021-11-06T16:03:26 | 0 |
| worlds_2022 | plain_elo | 8.2 | 60799 | 2022-09-29T01:57:20 | 2021-11-06T16:03:26 | 0 |
| worlds_2023 | region_elo | 41.9 | 53308 | 2023-10-18T19:32:35 | 2022-10-29T23:50:51 | 0 |
| worlds_2023 | plain_elo | 12.7 | 53308 | 2023-10-18T19:32:35 | 2022-10-29T23:50:51 | 0 |
| worlds_2024 | region_elo | 51.4 | 63101 | 2024-10-02T19:10:52 | 2023-11-19T10:44:06 | 0 |
| worlds_2024 | plain_elo | 14.3 | 63101 | 2024-10-02T19:10:52 | 2023-11-19T10:44:06 | 0 |
| worlds_2025 | region_elo | 58.5 | 73707 | 2025-10-14T11:19:25 | 2024-11-02T17:53:48 | 0 |
| worlds_2025 | plain_elo | 17.5 | 73707 | 2025-10-14T11:19:25 | 2024-11-02T17:53:48 | 0 |
| msi_2017 | region_elo | 4.4 | 9489 | 2017-04-27T11:59:58 | 2016-10-23T00:06:36 | 0 |
| msi_2017 | plain_elo | 1.1 | 9489 | 2017-04-27T11:59:58 | 2016-10-23T00:06:36 | 0 |
| msi_2018 | region_elo | 5.1 | 15446 | 2018-05-03T10:39:09 | 2017-10-29T10:23:09 | 0 |
| msi_2018 | plain_elo | 1.8 | 15446 | 2018-05-03T10:39:09 | 2017-10-29T10:23:09 | 0 |
| msi_2019 | region_elo | 8.1 | 22781 | 2019-05-10T09:12:20 | 2018-11-03T09:34:26 | 0 |
| msi_2019 | plain_elo | 2.6 | 22781 | 2019-05-10T09:12:20 | 2018-11-03T09:34:26 | 0 |
| msi_2021 | region_elo | 14.7 | 42545 | 2021-05-06T12:16:47 | 2020-10-31T13:23:26 | 0 |
| msi_2021 | plain_elo | 4.8 | 42545 | 2021-05-06T12:16:47 | 2020-10-31T13:23:26 | 0 |
| msi_2022 | region_elo | 19.5 | 54873 | 2022-05-10T07:29:00 | 2021-11-06T16:03:26 | 0 |
| msi_2022 | plain_elo | 6.5 | 54873 | 2022-05-10T07:29:00 | 2021-11-06T16:03:26 | 0 |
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
.venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot 2026-10-30T0939 --events worlds,msi,first_stand,ewc --since 2017 --skip-unreconstructable
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-30T0939 --events worlds,msi,first_stand,ewc --since 2017 --skip-unreconstructable
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```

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

## Expanded-pool conclusion and verification

Pre-event RegionElo improves pooled RPS over plain Elo and uniform; knockout advantage over plain Elo is small. No tournament significance claim. Every LOEO fold and the all-event fit selects 1.0, so the earlier uncertainty-scale null persists; the former in-sample preference for 1.5 disappears.

240 tests passed; all fit and identity dates strictly before cutoff; all nine existing events reproduce every probability and metric exactly; original production outputs byte-identical to HEAD.

No model or scale is adopted. Forecast changes: **0 percentage points for every team**. Backtest and forecast outputs were verified unchanged.
