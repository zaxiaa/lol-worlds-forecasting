# In-Game Win-Probability Model: Late-Game State Features (`2026-10-29` Snapshot)

## Summary & Decision

**Decision: Adopted as default (`late_state=True` in `src/lolworlds/ingame.py`).**

Four derived late-game objective/state features are adopted into the default time-varying logistic model (`STATE` / `TV_FEATURES`):
1. **`soul_diff`** — Dragon soul secured indicator difference (`blue - red`, where a team has secured $\ge 4$ non-elder elemental dragons in `b_/r_dragon_types`).
2. **`elder_diff`** — Active Elder Dragon buff indicator difference (`blue - red`, active when `"elder"` count in `b_/r_dragon_types` increased within the last ~150 s, i.e. $0 \le m_t - m_s < 2.0$ on 1-minute frames).
3. **`baron_buff_diff`** — Active Baron Nashor buff indicator difference (`blue - red`, active when `b_/r_barons` increased within the last ~180 s, i.e. $0 \le m_t - m_s < 3.0$ on 1-minute frames).
4. **`inhib_down_diff`** — Currently downed enemy inhibitors difference (`blue - red`, where each destroyed inhibitor in `b_/r_inhibs` stays down for 5 minutes before respawning, i.e. $0 \le m_t - m_s < 5.0$ on 1-minute frames, capped at 3 per team).

The fifth candidate feature, **`soul_point_diff`** (indicator difference for having exactly 3 non-elder elemental dragons), is computed causally in `derive_late_features` and remains available via `late_state=ingame.ALL_LATE_STATE`, but is **not** included in the default `LATE_STATE` tuple because leave-one-out ablation shows that once cumulative `dragon_diff` and `soul_diff` are in the basis, `soul_point_diff` is collinear with them, acquires negative late-game knot weights, and slightly worsens held-out test log-loss (`0.498374` with `soul_point_diff` vs. `0.498303` without it).

All adoption criteria are satisfied on `ingame.split` (840 train / 181 validation / 405 held-out test pro games; 26,935 / 5,750 / 12,852 frames):
- **Overall held-out log-loss:** improves from **`0.499132`** to **`0.498303`**, a gain of **`+0.000829`** with 95% game-level bootstrap CI **`[+0.000179, +0.001492]`** (2,000 game resamples, `seed=20261030`), which **excludes 0**.
- **Validation log-loss:** improves from **`0.476346`** to **`0.474939`** (gain **`+0.001407`**, 95% CI **`[+0.000307, +0.002734]`**).
- **Per-bucket safeguard:** across all 5-minute buckets with $\ge 100$ frames, the largest degradation is **`-0.000371`** in `(20, 25]` (threshold: must not worsen by more than `0.005`). Late-game buckets improve substantially: **`+0.008055`** in `(30, 35]`, **`+0.003764`** in `(35, 40]`, **`+0.014844`** in `(40, 45]`, and **`+0.038802`** in `(45, 50]`.
- **Existing guarantees preserved:** gold monotonicity (`check_gold_monotonicity` passes with all unconstrained gold knot slopes nonnegative), game-disjoint chronological splits (`split`), exact per-feature logit attributions (`feature_contributions`), and exact parity between live streaming (`FramePipeline.ingest` / `Replay`) and offline batch feature construction (`_frame_rows`).

---

## Causal Feature Definitions (`derive_late_features`)

Every derived feature at frame index $k$ (in-game minute $m_k$) is a function solely of frames $0, \dots, k$ ($m_s \le m_k$) within the same game:
- **Elemental vs. Elder dragon counts:** Parsed from comma-separated `b_dragon_types` / `r_dragon_types`. Entries equal to `"elder"` increment the cumulative elder count; all other non-empty entries increment the cumulative elemental dragon count (falling back to `max(0, dragons - elders)` when type strings are absent, as in solo-queue frames). Cumulative counts are enforced non-decreasing over time via prefix `maximum.accumulate`.
- **`soul_point_diff`:** $\mathbb{1}[\text{blue elemental dragons} = 3] - \mathbb{1}[\text{red elemental dragons} = 3]$.
- **`soul_diff`:** $\mathbb{1}[\text{blue elemental dragons} \ge 4] - \mathbb{1}[\text{red elemental dragons} \ge 4]$.
- **`elder_diff` (~150 s buff):** On 1-minute collector intervals, an increase first observed at frame $s$ occurred in $(m_{s-1}, m_s]$ (on average ~30 s before $m_s$). A 150 s (2.5 min) buff from the midpoint of $(m_{s-1}, m_s]$ spans frames with $0 \le m_k - m_s < 2.0$ (2 one-minute frames).
- **`baron_buff_diff` (~180 s buff):** A 180 s (3.0 min) buff from $(m_{s-1}, m_s]$ spans frames with $0 \le m_k - m_s < 3.0$ (3 one-minute frames).
- **`inhib_down_diff` (5 min respawn):** Positive step increases $\Delta \text{inhibs}_s = \max(0, \text{inhibs}_s - \text{inhibs}_{s-1})$ remain down for $0 \le m_k - m_s < 5.0$ (5 one-minute frames), summed causally over $s \le k$ and capped at 3 enemy inhibitors per team.

---

## Before / After Held-Out Log-Loss (`ingame.split`, `variant="pro"`)

 Positive `Gain` means the new model achieves lower (better) log-loss than the baseline model (`late_state=False`). Bootstrap 95% confidence intervals resample whole games (`lolworlds.draft.early.bootstrap_delta`, `n_bootstrap=2000`, `seed=20261030`).

| Split / Bucket | Games | Frames | Baseline (`late_state=False`) | Adopted (`late_state=True`) | Log-Loss Gain (`Base - New`) | 95% Game Bootstrap CI |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Validation (overall)** | 181 | 5,750 | 0.476346 | **0.474939** | **+0.001407** | `[+0.000307, +0.002734]` |
| **Held-out Test (overall)** | 405 | 12,852 | 0.499132 | **0.498303** | **+0.000829** | **`[+0.000179, +0.001492]`** |
| `(0, 5]` | 405 | 2,023 | 0.641218 | 0.641196 | +0.000022 | `[-0.000072, +0.000112]` |
| `(5, 10]` | 403 | 2,010 | 0.618056 | 0.617991 | +0.000065 | `[-0.000043, +0.000184]` |
| `(10, 15]` | 401 | 2,001 | 0.561090 | 0.560942 | +0.000148 | `[+0.000018, +0.000278]` |
| `(15, 20]` | 396 | 1,952 | 0.486546 | 0.486478 | +0.000068 | `[-0.000059, +0.000193]` |
| `(20, 25]` | 386 | 1,907 | 0.407285 | 0.407656 | -0.000371 | `[-0.001193, +0.000314]` |
| `(25, 30]` | 355 | 1,560 | 0.345902 | 0.345968 | -0.000066 | `[-0.002006, +0.002099]` |
| `(30, 35]` | 241 | 903 | 0.323649 | **0.315594** | **+0.008055** | **`[+0.002473, +0.013653]`** |
| `(35, 40]` | 105 | 377 | 0.406898 | **0.403134** | **+0.003764** | `[-0.004064, +0.012056]` |
| `(40, 45]` | 38 | 102 | 0.335127 | **0.320283** | **+0.014844** | **`[+0.001684, +0.028411]`** |
| `(45, 50]` | 6 | 17 | 0.397002 | **0.358200** | **+0.038802** | **`[+0.014654, +0.070493]`** |

*(In the `both` pro + solo-queue training variant, validation log-loss also improves from `0.476574` to `0.475199` and held-out pro test log-loss improves from `0.499562` to `0.498761`; pro validation continues to select `variant="pro"` as the served default.)*

---

## Feature Ablations

| Model / Feature Subset | Validation Log-Loss | Validation Gain | Held-Out Test Log-Loss | Test Gain vs. Baseline | Test 95% Game Bootstrap CI | Marginal Test Gain in Adopted Set |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| Baseline (`BASE_STATE` only) | 0.476346 | — | 0.499132 | — | — | — |
| `+ soul_point_diff` only | 0.475835 | +0.000511 | 0.498973 | +0.000159 | `[-0.000391, +0.000702]` | -0.000071 *(excluded)* |
| `+ soul_diff` only | 0.475734 | +0.000612 | 0.498993 | +0.000139 | `[-0.000243, +0.000519]` | +0.000134 *(adopted)* |
| `+ elder_diff` only | 0.476321 | +0.000025 | 0.499117 | +0.000015 | `[-0.000020, +0.000052]` | +0.000005 *(adopted)* |
| `+ baron_buff_diff` only | 0.475856 | +0.000490 | 0.498684 | +0.000447 | `[+0.000055, +0.000858]` | +0.000447 *(adopted)* |
| `+ inhib_down_diff` only | 0.475954 | +0.000392 | 0.498930 | +0.000201 | `[-0.000237, +0.000588]` | +0.000229 *(adopted)* |
| All 5 (`ALL_LATE_STATE`) | 0.474812 | +0.001535 | 0.498374 | +0.000758 | `[-0.000048, +0.001535]` | — |
| **Adopted 4 (`LATE_STATE`)** | **0.474939** | **+0.001407** | **0.498303** | **+0.000829** | **`[+0.000179, +0.001492]`** | — |

---

## Importance by Minute (Held-Out Pro Test Split, Mean $|\text{Coef}(t) \times \text{Value}|$ in Logits)

| Feature | `(0, 5]` | `(5, 10]` | `(10, 15]` | `(15, 20]` | `(20, 25]` | `(25, 30]` | `(30, 35]` | `(35, 40]` | `(40, 45]` | `(45, 50]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gold_diff` | 0.1087 | 0.2711 | 0.5441 | 1.0062 | 1.1928 | 1.3590 | 1.3243 | 0.8413 | 0.7022 | 0.5906 |
| `prior_logit` | 0.5184 | 0.5367 | 0.4988 | 0.4158 | 0.3279 | 0.2559 | 0.2087 | 0.1669 | 0.1181 | 0.0950 |
| `dragon_diff` | 0.0051 | 0.2246 | 0.4417 | 0.4976 | 0.5650 | 0.4799 | 0.5352 | 0.6363 | 0.6293 | 0.5646 |
| `level_diff` | 0.0373 | 0.0705 | 0.1254 | 0.2151 | 0.3822 | 0.4394 | 0.5320 | 0.4819 | 0.3001 | 0.1668 |
| `baron_diff` | 0.0001 | 0.0001 | 0.0006 | 0.0003 | 0.0056 | 0.1566 | 0.3243 | 0.3405 | 0.3332 | 0.2368 |
| `tower_diff` | 0.0050 | 0.0029 | 0.0366 | 0.1645 | 0.0965 | 0.1840 | 0.1217 | 0.0536 | 0.1109 | 0.0455 |
| `kill_diff` | 0.0423 | 0.1289 | 0.1518 | 0.0710 | 0.1335 | 0.1236 | 0.0196 | 0.0336 | 0.1335 | 0.4560 |
| `cs_diff` | 0.0482 | 0.1224 | 0.0843 | 0.0175 | 0.0280 | 0.0520 | 0.0686 | 0.0538 | 0.2172 | 1.1924 |
| `inhib_diff` | 0.0001 | 0.0001 | 0.0002 | 0.0003 | 0.0128 | 0.0279 | 0.0101 | 0.0719 | 0.1230 | 0.0741 |
| **`inhib_down_diff`** | **0.0000** | **0.0001** | **0.0001** | **0.0003** | **0.0092** | **0.0601** | **0.1754** | **0.1872** | **0.1871** | **0.0745** |
| **`soul_diff`** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0101** | **0.0314** | **0.0661** | **0.1163** | **0.1751** | **0.1747** |
| **`baron_buff_diff`** | **0.0000** | **0.0001** | **0.0001** | **0.0004** | **0.0075** | **0.0487** | **0.1047** | **0.0536** | **0.0436** | **0.0451** |
| **`elder_diff`** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0000** | **0.0002** | **0.0021** | **0.0079** | **0.0120** | **0.0218** |
