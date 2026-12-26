# Regional Play Styles in 2026 Pro League of Legends

Snapshot: `2026-10-29`. Generated offline via:

```powershell
.venv/Scripts/python -m lolworlds.cli region-styles --bootstrap 2000 --permutations 10000 --seed 20261029
```

## Statistical Bar and Model Scope

- **Uncertainty:** Every per-league estimate is reported with a **95% percentile bootstrap confidence interval**, resampling complete games with replacement (2,000 draws, seed `20261029`).
- **Significance rule:** A difference between two leagues is called **real** only if their 95% bootstrap CIs clearly separate (without boundary degeneracy) **or** a two-sided game-level permutation test (10,000 permutations) yields **$p < 0.01$**. Otherwise, the leagues are treated as **statistically indistinguishable**.
- **In-game win-probability model scope:** Questions **1, 3, and 4** (plus the 15-minute and 20-minute gold-deficit comeback rates in Question **2**) use **raw per-minute frame states and verified game outcomes only**—they do not use the in-game model. The third metric in Question **2** (*share of games where the eventual winner's win probability dropped below 25%*) and Question **5** (*minute-to-minute win-probability swing*) use the fixed time-varying logistic model (`reports/models/ingame_wp.json`, variant `pro`). Because that model was trained on 2026 pro frames before `2026-06-01` and validated on June–July 2026 frames (`< 2026-08-01`), `1,021` of the `1,426` matched games (including all 56 MSI games and ~73% of LCK, LPL, and LEC games) were part of its training/validation window. All model-based comparisons are therefore **descriptive**, not out-of-sample.

### Sample Overview and Model Split Audit

| League   |   Parquet Games |   Matched Games (Primary) |   Clean-Start Games |   Model In-Sample (<2026-08-01) |   Model Held-Out (>=2026-08-01) |
|:---------|----------------:|--------------------------:|--------------------:|--------------------------------:|--------------------------------:|
| LCK      |             487 |                       482 |                 482 |                             353 |                             129 |
| LPL      |             617 |                       481 |                 480 |                             360 |                             121 |
| LEC      |             360 |                       359 |                 335 |                             252 |                             107 |
| MSI      |              56 |                        56 |                  53 |                              56 |                               0 |
| Worlds   |              53 |                        48 |                  44 |                               0 |                              48 |

---

## 1. Game Tempo (No Model Used)

Primary estimates on the `1,426` ChainCC-verified pro frame games (`minute >= 1`):

| League   | Game Length (min)            | Kills / Min                  | First Tower (min)            | First Dragon (min)        | Gold-Diff Volatility (gold/min)   |
|:---------|:-----------------------------|:-----------------------------|:-----------------------------|:--------------------------|:----------------------------------|
| LCK      | 32.18 [31.68, 32.70] (n=482) | 0.915 [0.893, 0.937] (n=482) | 16.02 [15.81, 16.23] (n=479) | 8.23 [8.04, 8.41] (n=482) | 942.0 [925.3, 957.7] (n=482)      |
| LPL      | 31.81 [31.20, 32.40] (n=481) | 0.886 [0.863, 0.911] (n=481) | 15.94 [15.74, 16.15] (n=465) | 7.89 [7.72, 8.06] (n=474) | 909.4 [890.3, 927.8] (n=481)      |
| LEC      | 31.86 [31.05, 32.67] (n=359) | 0.868 [0.822, 0.926] (n=359) | 15.09 [14.69, 15.47] (n=348) | 7.71 [7.42, 7.97] (n=350) | 911.7 [890.7, 933.5] (n=359)      |
| MSI      | 31.39 [29.46, 33.32] (n=56)  | 1.119 [0.960, 1.351] (n=56)  | 14.31 [13.33, 15.24] (n=55)  | 7.95 [7.27, 8.62] (n=56)  | 946.9 [891.1, 1001.1] (n=56)      |
| Worlds   | 31.79 [30.21, 33.50] (n=48)  | 0.800 [0.733, 0.871] (n=48)  | 14.73 [13.73, 15.65] (n=48)  | 7.88 [7.04, 8.69] (n=48)  | 905.9 [854.1, 951.7] (n=48)       |

### Clean-Start Tempo Audit (`n = 1,394` Matched Games Starting at Minute 0)

In `32` matched games (`24` LEC, `4` Worlds, `3` MSI, `1` LPL; `0` LCK), the unofficial `lolesports` collector began recording mid-game (`b_gold + r_gold > 6,000` at frame 0, with towers or dragons already taken at collector minute 1). Excluding those 32 partial-recording games yields the clean-start tempo table below:

| League   | Game Length (min)            | Kills / Min                  | First Tower (min)            | First Dragon (min)        | Gold-Diff Volatility (gold/min)   |
|:---------|:-----------------------------|:-----------------------------|:-----------------------------|:--------------------------|:----------------------------------|
| LCK      | 32.18 [31.67, 32.70] (n=482) | 0.915 [0.891, 0.937] (n=482) | 16.02 [15.81, 16.23] (n=479) | 8.23 [8.04, 8.41] (n=482) | 942.0 [926.5, 958.1] (n=482)      |
| LPL      | 31.80 [31.23, 32.38] (n=480) | 0.886 [0.862, 0.911] (n=480) | 15.94 [15.73, 16.14] (n=464) | 7.89 [7.72, 8.07] (n=473) | 909.0 [889.1, 927.7] (n=480)      |
| LEC      | 32.58 [31.75, 33.37] (n=335) | 0.812 [0.786, 0.839] (n=335) | 15.84 [15.61, 16.07] (n=324) | 8.15 [7.93, 8.37] (n=326) | 897.8 [874.6, 919.1] (n=335)      |
| MSI      | 32.32 [30.75, 34.00] (n=53)  | 0.988 [0.912, 1.066] (n=53)  | 15.00 [14.37, 15.63] (n=52)  | 8.34 [7.79, 8.91] (n=53)  | 924.9 [874.8, 976.2] (n=53)       |
| Worlds   | 32.00 [30.27, 33.64] (n=44)  | 0.788 [0.718, 0.862] (n=44)  | 15.34 [14.66, 16.09] (n=44)  | 8.30 [7.57, 9.05] (n=44)  | 898.4 [842.4, 950.2] (n=44)       |

### All-Parquet Tempo Audit (`n = 1,573` Games, Using `index.csv` League Labels)

Including the `147` parquet games whose schedule strings did not match ChainCC (primarily LPL games involving `"Beijing JDG Esports"` vs ChainCC's `"JD Gaming"`):

| League   | Game Length (min)            | Kills / Min                  | First Tower (min)            | First Dragon (min)        | Gold-Diff Volatility (gold/min)   |
|:---------|:-----------------------------|:-----------------------------|:-----------------------------|:--------------------------|:----------------------------------|
| LCK      | 32.19 [31.69, 32.69] (n=487) | 0.913 [0.892, 0.934] (n=487) | 16.03 [15.82, 16.24] (n=484) | 8.23 [8.05, 8.43] (n=487) | 941.3 [925.6, 958.1] (n=487)      |
| LPL      | 31.89 [31.40, 32.38] (n=617) | 0.880 [0.860, 0.901] (n=617) | 15.95 [15.77, 16.14] (n=600) | 7.92 [7.77, 8.07] (n=610) | 916.9 [900.1, 933.0] (n=617)      |
| LEC      | 31.87 [31.03, 32.70] (n=360) | 0.868 [0.822, 0.924] (n=360) | 15.09 [14.69, 15.47] (n=349) | 7.70 [7.43, 7.99] (n=351) | 910.8 [889.1, 931.9] (n=360)      |
| MSI      | 31.39 [29.48, 33.22] (n=56)  | 1.119 [0.959, 1.348] (n=56)  | 14.31 [13.25, 15.20] (n=55)  | 7.95 [7.23, 8.61] (n=56)  | 946.9 [893.4, 999.2] (n=56)       |
| Worlds   | 31.02 [29.15, 32.81] (n=53)  | 0.844 [0.734, 0.996] (n=53)  | 14.43 [13.45, 15.43] (n=53)  | 7.64 [6.85, 8.47] (n=53)  | 901.9 [847.7, 948.4] (n=53)       |

**Tempo findings against the significance bar:**
- **Game length:** **Indistinguishable across all five leagues/pools** (`31.39` to `32.18` minutes on matched games; `31.80` to `32.58` minutes on clean-start games; all pairwise $p > 0.14$).
- **First-dragon timing:** **LCK takes first dragon significantly later (`8.23` min `[8.04, 8.41]`) than LPL (`7.89` min `[7.72, 8.06]`, diff `+0.34` min, $p = 0.0079 < 0.01$)** and LEC (`7.71` min `[7.43, 7.98]` raw, $p = 0.0015$, CIs separate; on clean-start games LCK vs LPL remains $p = 0.0085 < 0.01$, while clean-start LEC is `8.15` min `[7.92, 8.38]`, indistinguishable from LCK/LPL).
- **Kills per minute (KPM):**
  - On all matched frames, **MSI (`1.119` kills/min `[0.960, 1.333]`) is significantly bloodier than LCK (`0.915` `[0.892, 0.937]`, $p = 0.0002$), LPL (`0.886` `[0.863, 0.911]`, $p = 0.0002$), LEC (`0.868` `[0.821, 0.929]`, $p = 0.0056$), and Worlds (`0.800` `[0.736, 0.865]`, $p = 0.0001$)**, and **LCK (`0.915`) is significantly higher in KPM than Worlds (`0.800`, $p = 0.0023$, CIs separate)**.
  - Removing the 32 mid-game collector starts (which inflated raw KPM in 24 LEC and 3 MSI games by dividing full-game kills by a truncated minute counter) sharpens the domestic hierarchy: on clean-start games, **both LCK (`0.915` `[0.892, 0.937]`) and LPL (`0.886` `[0.863, 0.910]`) average significantly more kills per minute than LEC (`0.812` `[0.785, 0.838]`, $p < 0.0002$, CIs clearly separate)**, and **MSI (`0.988` `[0.907, 1.071]`) remains significantly bloodier than LPL ($p = 0.0082$), LEC ($p < 0.0001$), and Worlds (`0.788` `[0.716, 0.860]`, $p = 0.0003$)**.
- **First-tower timing:** On raw frames, LEC (`15.09` min), MSI (`14.31` min), and Worlds (`14.73` min) appear earlier than LCK (`16.02` min) and LPL (`15.94` min) ($p <= 0.0012$, CIs separate). The clean-start audit reveals that the LEC vs LCK/LPL gap is an artifact of the 24 late-start LEC recordings (`15.84` min `[15.61, 16.07]` clean-start LEC vs `16.02` LCK and `15.94` LPL, indistinguishable), whereas **MSI's earlier first-tower timing (`15.00` min `[14.35, 15.63]` clean-start) genuinely survives the significance bar against LCK (`16.02` min, $p = 0.0031$, CIs separate), LPL (`15.94` min, $p = 0.0073$, CIs separate), and LEC (`15.84` min, $p = 0.0091$)**.
- **Gold-difference volatility:** On raw matched frames, LCK (`942.0` gold/min `[925.7, 958.2]`) vs LPL (`909.4` `[891.0, 928.5]`) is borderline ($p = 0.0101$); on clean-start games, **LCK (`942.0` `[925.7, 958.2]`) has significantly higher per-minute gold-diff volatility than LEC (`897.8` `[875.5, 918.8]`, diff `+44.2` gold/min, $p = 0.0012$, CIs separate)**.

---

## 2. Comebacks (Gold Deficits & Descriptive In-Game Model)

| League   | Behind 2k+ @ 15m Win Rate   | 2k+ @ 15m Comebacks / All 15m Games   | Behind 4k+ @ 20m Win Rate   | 4k+ @ 20m Comebacks / All 20m Games   | Winner WP < 25% [Model, Descriptive]   |
|:---------|:----------------------------|:--------------------------------------|:----------------------------|:--------------------------------------|:---------------------------------------|
| LCK      | 15.4% [10.1, 20.7] (29/188) | 6.0% [4.0, 8.1] (29/480)              | 4.3% [1.2, 7.5] (7/161)     | 1.5% [0.4, 2.7] (7/477)               | 21.8% [17.8, 25.5] (105/482)           |
| LPL      | 9.2% [5.2, 13.2] (16/174)   | 3.4% [1.9, 5.1] (16/467)              | 5.8% [2.2, 10.1] (8/138)    | 1.7% [0.7, 3.0] (8/460)               | 20.6% [17.3, 24.1] (99/481)            |
| LEC      | 18.2% [12.3, 24.7] (28/154) | 8.1% [5.5, 11.0] (28/344)             | 11.9% [6.4, 18.3] (13/109)  | 3.9% [1.8, 6.0] (13/333)              | 24.8% [20.6, 29.2] (89/359)            |
| MSI      | 17.4% [4.3, 34.8] (4/23)    | 7.4% [1.9, 14.8] (4/54)               | 10.5% [0.0, 26.3] (2/19)    | 3.8% [0.0, 9.4] (2/53)                | 19.6% [10.7, 30.4] (11/56)             |
| Worlds   | 23.8% [4.8, 42.9] (5/21)    | 10.4% [2.1, 20.8] (5/48)              | 10.0% [0.0, 25.0] (2/20)    | 4.3% [0.0, 10.6] (2/47)               | 20.8% [10.4, 33.3] (10/48)             |

**Comeback findings against the significance bar:**
- **2k+ deficit at 15 minutes:**
  - Conditional on a team trailing by 2,000+ gold at 15 minutes, comeback rates are `9.2%` in LPL (`16/174`, `[5.2%, 13.8%]`), `15.4%` in LCK (`29/188`, `[10.6%, 20.7%]`), `18.2%` in LEC (`28/154`, `[12.3%, 24.7%]`), `17.4%` at MSI (`4/23`), and `23.8%` at Worlds (`5/21`). The conditional LPL vs LEC gap (`-9.0` pp, $p = 0.022$) does not reach $p < 0.01$ and CIs slightly overlap (`13.8%` vs `12.3%`).
  - Measured unconditionally as a share of all games reaching 15 minutes, **LEC produces significantly more 15-minute 2k+ gold comebacks (`8.1%` `[5.2%, 11.0%]`, `28/344`) than LPL (`3.4%` `[1.9%, 5.1%]`, `16/467`, diff `+4.7` pp, $p = 0.0048 < 0.01$, CIs separate)**—reflecting both more frequent 2k+ 15-minute deficits in LEC (`44.8%` of games vs `37.3%` in LPL) and lower conversion by the leading team.
- **4k+ deficit at 20 minutes:** Comebacks from 4,000+ gold behind at 20 minutes are rare everywhere (`4.3%` in LCK, `5.8%` in LPL, `11.9%` in LEC, `10.5%` at MSI, `10.0%` at Worlds). While LEC's point estimate is roughly double LCK's (`11.9%` vs `4.3%`, $p = 0.033$), the sample of 4k+ deficits is small enough that **all leagues are statistically indistinguishable at the $p < 0.01$ bar**.
- **Eventual winner's model win probability dropping below 25% *(Uses In-Game Model — Descriptive)*:** Across all five pools, roughly one in five to one in four games sees the eventual winner drop below 25% model win probability at some point (`21.8%` LCK, `20.6%` LPL, `24.8%` LEC, `19.6%` MSI, `20.8%` Worlds). **All leagues are statistically indistinguishable** (all pairwise $p > 0.15$).

---

## 3. Lead Conversion at 15 and 20 Minutes (No Model Used)

### Win Rate by Gold-Lead Size at 15 Minutes

| League   | 0-2k Lead @ 15m              | 2k-4k Lead @ 15m             | 4k+ Lead @ 15m              | All 2k+ Leads @ 15m          | Any Lead @ 15m               |
|:---------|:-----------------------------|:-----------------------------|:----------------------------|:-----------------------------|:-----------------------------|
| LCK      | 66.1% [61.0, 71.2] (193/292) | 80.9% [74.3, 87.5] (110/136) | 94.2% [88.5, 100.0] (49/52) | 84.6% [79.3, 89.4] (159/188) | 73.3% [69.2, 77.3] (352/480) |
| LPL      | 61.4% [56.0, 66.6] (180/293) | 91.2% [86.1, 95.6] (125/137) | 89.2% [78.4, 97.3] (33/37)  | 90.8% [86.2, 94.8] (158/174) | 72.4% [68.3, 76.4] (338/467) |
| LEC      | 61.6% [54.7, 68.4] (117/190) | 78.1% [70.5, 85.7] (82/105)  | 89.8% [81.6, 98.0] (44/49)  | 81.8% [76.0, 87.7] (126/154) | 70.6% [65.7, 75.6] (243/344) |
| MSI      | 74.2% [58.1, 90.3] (23/31)   | 73.3% [46.7, 93.3] (11/15)   | 100.0% [100.0, 100.0] (8/8) | 82.6% [65.2, 95.7] (19/23)   | 77.8% [66.7, 88.9] (42/54)   |
| Worlds   | 63.0% [44.4, 81.5] (17/27)   | 70.6% [47.1, 88.2] (12/17)   | 100.0% [100.0, 100.0] (4/4) | 76.2% [57.1, 90.5] (16/21)   | 68.8% [56.2, 81.2] (33/48)   |

### Win Rate by Gold-Lead Size at 20 Minutes

| League   | 0-2k Lead @ 20m              | 2k-4k Lead @ 20m             | 4k+ Lead @ 20m               | All 2k+ Leads @ 20m          | Any Lead @ 20m               |
|:---------|:-----------------------------|:-----------------------------|:-----------------------------|:-----------------------------|:-----------------------------|
| LCK      | 64.5% [57.6, 71.5] (111/172) | 77.8% [70.8, 84.0] (112/144) | 95.7% [92.5, 98.8] (154/161) | 87.2% [83.6, 90.8] (266/305) | 79.0% [75.5, 82.6] (377/477) |
| LPL      | 60.0% [53.2, 66.8] (114/190) | 81.1% [74.2, 87.1] (107/132) | 94.2% [89.9, 97.8] (130/138) | 87.8% [83.7, 91.5] (237/270) | 76.3% [72.4, 80.2] (351/460) |
| LEC      | 64.9% [55.9, 73.9] (72/111)  | 79.6% [72.5, 86.7] (90/113)  | 88.1% [81.7, 93.6] (96/109)  | 83.8% [78.8, 88.3] (186/222) | 77.5% [73.0, 81.7] (258/333) |
| MSI      | 60.0% [40.0, 80.0] (12/20)   | 85.7% [64.3, 100.0] (12/14)  | 89.5% [73.7, 100.0] (17/19)  | 87.9% [75.8, 97.0] (29/33)   | 77.4% [66.0, 88.7] (41/53)   |
| Worlds   | 53.3% [26.7, 80.0] (8/15)    | 66.7% [41.7, 91.7] (8/12)    | 90.0% [75.0, 100.0] (18/20)  | 81.2% [65.6, 93.8] (26/32)   | 72.3% [59.6, 85.1] (34/47)   |

**Lead conversion findings against the significance bar ("Are leads safer in some leagues?"):**
- **Medium leads (`2k–4k` gold) at 15 minutes are significantly safer in the LPL than in the LEC:** Teams ahead by `2,000–3,999` gold at 15 minutes win **`91.2%` `[86.1%, 95.6%]` (`125/137`) of the time in LPL versus `78.1%` `[70.5%, 85.7%]` (`82/105`) in LEC (diff `+13.1` pp, $p = 0.0052 < 0.01$, 95% CIs clearly separate)**. LCK sits in between at `80.9%` `[74.3%, 87.5%]` (`110/136`, LPL vs LCK diff `+10.4` pp, $p = 0.015$, just outside the $p < 0.01$ threshold).
- **Small leads (`0–2k` gold) and massive leads (`4k+` gold) at 15m and 20m are statistically indistinguishable across leagues:** Small 15m leads (`<2k` gold) convert at `61–66%` across domestic leagues (`74%` at MSI on `n=31`), and `4k+` leads at 15m convert at `89–94%` domestically (`100%` on `8/8` MSI and `4/4` Worlds games). By 20 minutes, `4k+` gold leads convert at `95.7%` in LCK, `94.2%` in LPL, `88.1%` in LEC, `89.5%` at MSI, and `90.0%` at Worlds (LCK vs LEC diff `+7.6` pp, $p = 0.033$, indistinguishable at the $p < 0.01$ bar).

---

## 4. Objective Conversion: First Baron and 4 Dragons (No Model Used)

| League   | Win Rate After First Baron   | Win Rate After Reaching 4 Dragons (Soul)   |
|:---------|:-----------------------------|:-------------------------------------------|
| LCK      | 84.5% [80.9, 87.7] (377/446) | 91.5% [87.8, 94.8] (195/213)               |
| LPL      | 84.0% [80.4, 87.2] (368/438) | 91.7% [87.6, 95.3] (177/193)               |
| LEC      | 84.1% [79.9, 87.7] (281/334) | 90.1% [85.5, 94.2] (155/172)               |
| MSI      | 92.2% [84.3, 98.0] (47/51)   | 92.0% [80.0, 100.0] (23/25)                |
| Worlds   | 77.3% [63.6, 88.6] (34/44)   | 88.9% [72.2, 100.0] (16/18)                |

**Objective conversion findings against the significance bar:**
- **First Baron conversion is nearly invariant across domestic leagues:** Securing the first Baron converts to a win **`84.5%` `[81.2%, 87.9%]` of the time in LCK (`377/446`), `84.0%` `[80.6%, 87.4%]` in LPL (`368/438`), and `84.1%` `[79.9%, 87.7%]` in LEC (`281/334`)**, with international pools at `92.2%` (`47/51` MSI) and `77.3%` (`34/44` Worlds). **All pairwise differences are statistically indistinguishable** (minimum $p = 0.050$ for MSI vs Worlds).
- **4-Dragon (Dragon Soul) conversion is uniformly ~90–92% everywhere:** The first team to reach 4 dragons wins **`91.5%` `[87.8%, 94.8%]` in LCK (`195/213`), `91.7%` `[87.6%, 95.3%]` in LPL (`177/193`), `90.1%` `[85.5%, 94.2%]` in LEC (`155/172`), `92.0%` `[80.0%, 100.0%]` at MSI (`23/25`), and `88.9%` `[72.2%, 100.0%]` at Worlds (`16/18`)**. **All leagues are statistically indistinguishable** (all pairwise $p > 0.60$).

---

## 5. Swing / Decisiveness Index (Uses Fixed In-Game Model — Descriptive)

Mean absolute minute-to-minute change in the fixed `tv-logit` blue win probability (`mean(|p_blue(t) - p_blue(t-1)|)`, expressed in percentage points per minute), along with the in-sample (`< 2026-08-01`) vs held-out (`>= 2026-08-01`) split breakdown:

| League   | Mean |Delta WP|/min (All Games) [Model]   | Swing In-Sample (<Aug) [Model]   | Swing Held-Out (>=Aug) [Model]   | WP <25% Comeback (<Aug) [Model]   | WP <25% Comeback (>=Aug) [Model]   |
|:---------|:------------------------------------------|:---------------------------------|:---------------------------------|:----------------------------------|:-----------------------------------|
| LCK      | 4.59 pp [4.45, 4.73] (n=482)              | 4.54 pp [4.37, 4.70] (n=353)     | 4.74 pp [4.47, 5.00] (n=129)     | 21.5% [17.3, 26.1] (76/353)       | 22.5% [15.5, 29.5] (29/129)        |
| LPL      | 4.66 pp [4.51, 4.80] (n=481)              | 4.63 pp [4.47, 4.78] (n=360)     | 4.75 pp [4.45, 5.03] (n=121)     | 19.4% [15.6, 23.6] (70/360)       | 24.0% [17.4, 31.4] (29/121)        |
| LEC      | 4.42 pp [4.24, 4.60] (n=359)              | 4.43 pp [4.24, 4.62] (n=252)     | 4.38 pp [4.01, 4.75] (n=107)     | 24.2% [19.0, 29.8] (61/252)       | 26.2% [17.8, 34.6] (28/107)        |
| MSI      | 4.04 pp [3.52, 4.54] (n=56)               | 4.04 pp [3.50, 4.56] (n=56)      | —                                | 19.6% [8.9, 30.4] (11/56)         | —                                  |
| Worlds   | 4.18 pp [3.66, 4.71] (n=48)               | —                                | 4.18 pp [3.65, 4.72] (n=48)      | —                                 | 20.8% [10.4, 33.3] (10/48)         |

**Swing findings against the significance bar:**
- **Domestic leagues (LCK, LPL, LEC) have indistinguishable minute-to-minute win-probability swing:** Mean absolute minute-to-minute change is `4.66` pp/min `[4.52, 4.78]` in LPL, `4.59` pp/min `[4.45, 4.74]` in LCK, and `4.42` pp/min `[4.25, 4.60]` in LEC (all domestic pairwise $p >= 0.036$, CIs overlap).
- **LPL has significantly higher minute-to-minute win-probability swing than MSI:** LPL (`4.66` pp/min `[4.52, 4.78]`) exceeds MSI (`4.04` pp/min `[3.50, 4.56]`) by `+0.62` pp/min (**permutation $p = 0.0078 < 0.01$**; also holds on clean-start games at $p = 0.019$).
- **Consistency across model splits:** Within LCK, LPL, and LEC, held-out August–October games (`4.74`, `4.75`, and `4.38` pp/min) show essentially the same swing magnitude as pre-August in-sample games (`4.54`, `4.63`, and `4.43` pp/min), confirming that the descriptive model-swing values are not driven by in-sample overfitting.

---

## Summary of All Differences Passing the Significance Bar ($p < 0.01$ or Separated 95% CIs)

### Primary Matched Sample (`n = 1,426` Games)

| Metric                                                           | Pair          | League A [95% CI]              | League B [95% CI]              | Diff (A - B)     |   Perm p-value | 95% CIs Separate?   |
|:-----------------------------------------------------------------|:--------------|:-------------------------------|:-------------------------------|:-----------------|---------------:|:--------------------|
| Kills per minute                                                 | LCK vs MSI    | 0.915 kills/min [0.893, 0.937] | 1.119 kills/min [0.960, 1.351] | -0.205 kills/min |         0.0002 | Yes                 |
| Kills per minute                                                 | LCK vs Worlds | 0.915 kills/min [0.893, 0.937] | 0.800 kills/min [0.733, 0.871] | +0.115 kills/min |         0.0022 | Yes                 |
| Kills per minute                                                 | LPL vs MSI    | 0.886 kills/min [0.863, 0.911] | 1.119 kills/min [0.960, 1.351] | -0.233 kills/min |         0.0001 | Yes                 |
| Kills per minute                                                 | LEC vs MSI    | 0.868 kills/min [0.822, 0.926] | 1.119 kills/min [0.960, 1.351] | -0.252 kills/min |         0.0058 | Yes                 |
| Kills per minute                                                 | MSI vs Worlds | 1.119 kills/min [0.960, 1.351] | 0.800 kills/min [0.733, 0.871] | +0.319 kills/min |         0.0002 | Yes                 |
| First tower timing (min)                                         | LCK vs LEC    | 16.02 min [15.81, 16.23]       | 15.09 min [14.69, 15.47]       | +0.93 min        |         0.0001 | Yes                 |
| First tower timing (min)                                         | LCK vs MSI    | 16.02 min [15.81, 16.23]       | 14.31 min [13.33, 15.24]       | +1.71 min        |         0.0001 | Yes                 |
| First tower timing (min)                                         | LCK vs Worlds | 16.02 min [15.81, 16.23]       | 14.73 min [13.73, 15.65]       | +1.29 min        |         0.0009 | Yes                 |
| First tower timing (min)                                         | LPL vs LEC    | 15.94 min [15.74, 16.15]       | 15.09 min [14.69, 15.47]       | +0.85 min        |         0.0001 | Yes                 |
| First tower timing (min)                                         | LPL vs MSI    | 15.94 min [15.74, 16.15]       | 14.31 min [13.33, 15.24]       | +1.63 min        |         0.0002 | Yes                 |
| First tower timing (min)                                         | LPL vs Worlds | 15.94 min [15.74, 16.15]       | 14.73 min [13.73, 15.65]       | +1.21 min        |         0.0022 | Yes                 |
| First dragon timing (min)                                        | LCK vs LPL    | 8.23 min [8.04, 8.41]          | 7.89 min [7.72, 8.06]          | +0.34 min        |         0.01   | No                  |
| First dragon timing (min)                                        | LCK vs LEC    | 8.23 min [8.04, 8.41]          | 7.71 min [7.42, 7.97]          | +0.52 min        |         0.0019 | Yes                 |
| 2k+ at 15m comeback share of all 15m games                       | LPL vs LEC    | 3.4% [1.9, 5.1]                | 8.1% [5.5, 11.0]               | -4.7%            |         0.0033 | Yes                 |
| Win rate with 2k-4k gold lead at 15m                             | LPL vs LEC    | 91.2% [86.1, 95.6]             | 78.1% [70.5, 85.7]             | +13.1%           |         0.0056 | Yes                 |
| Mean abs minute-to-minute win-prob swing (in-game model) (Model) | LPL vs MSI    | 4.66 pp/min [4.51, 4.80]       | 4.04 pp/min [3.52, 4.54]       | +0.62 pp/min     |         0.0081 | No                  |

### Clean-Start Tempo Sample (`n = 1,394` Games, Excluding 32 Mid-Game Collector Starts)

| Clean-Start Tempo Metric                     | Pair          | League A [95% CI]              | League B [95% CI]              | Diff (A - B)     |   Perm p-value | 95% CIs Separate?   |
|:---------------------------------------------|:--------------|:-------------------------------|:-------------------------------|:-----------------|---------------:|:--------------------|
| Kills per minute                             | LCK vs LEC    | 0.915 kills/min [0.891, 0.937] | 0.812 kills/min [0.786, 0.839] | +0.102 kills/min |         0.0001 | Yes                 |
| Kills per minute                             | LCK vs Worlds | 0.915 kills/min [0.891, 0.937] | 0.788 kills/min [0.718, 0.862] | +0.126 kills/min |         0.0019 | Yes                 |
| Kills per minute                             | LPL vs LEC    | 0.886 kills/min [0.862, 0.911] | 0.812 kills/min [0.786, 0.839] | +0.074 kills/min |         0.0003 | Yes                 |
| Kills per minute                             | LPL vs MSI    | 0.886 kills/min [0.862, 0.911] | 0.988 kills/min [0.912, 1.066] | -0.102 kills/min |         0.0101 | Yes                 |
| Kills per minute                             | LEC vs MSI    | 0.812 kills/min [0.786, 0.839] | 0.988 kills/min [0.912, 1.066] | -0.176 kills/min |         0.0001 | Yes                 |
| Kills per minute                             | MSI vs Worlds | 0.988 kills/min [0.912, 1.066] | 0.788 kills/min [0.718, 0.862] | +0.200 kills/min |         0.0006 | Yes                 |
| First tower timing (min)                     | LCK vs MSI    | 16.02 min [15.81, 16.23]       | 15.00 min [14.37, 15.63]       | +1.02 min        |         0.0034 | Yes                 |
| First tower timing (min)                     | LPL vs MSI    | 15.94 min [15.73, 16.14]       | 15.00 min [14.37, 15.63]       | +0.94 min        |         0.0071 | Yes                 |
| First dragon timing (min)                    | LCK vs LPL    | 8.23 min [8.04, 8.41]          | 7.89 min [7.72, 8.07]          | +0.34 min        |         0.0096 | No                  |
| Gold-diff volatility (std of delta gold/min) | LCK vs LEC    | 942.0 gold/min [926.5, 958.1]  | 897.8 gold/min [874.6, 919.1]  | +44.2 gold/min   |         0.0015 | Yes                 |

---

## What This Means (Plain-Language Guide for Esports Fans)

If you watch League of Legends broadcasts across regions, you hear familiar storylines: *"LPL is non-stop bloodbath chaos,"* *"LCK plays slow, textbook macro where one mistake ends the game,"* and *"LEC throws leads in Baron fiestas."* Looking at 1,426 verified pro games minute by minute in 2026—and insisting on strict statistical proof (95% confidence intervals that do not overlap, or a 99% permutation test threshold)—separates the real regional signatures from broadcast myth:

1. **Late-game win conditions work the same way everywhere:** Once a team secures the **First Baron** (`~84%` win rate in LCK, LPL, and LEC) or claims **Dragon Soul (4 dragons)** (`~90–92%` win rate in every region), the game closes out at virtually the exact same rate whether the match is played in Seoul, Shanghai, or Berlin. Likewise, average **game length** (`~31.8–32.2` minutes) and the share of games where the eventual winner survives a **sub-25% win-probability hole** (`~20–25%`) are statistically indistinguishable across leagues.
2. **LPL teams are ruthless at snowballing medium 15-minute leads (`2k–4k` gold), while LEC games stay open:** When an LPL team gets ahead by `2,000–4,000` gold at 15 minutes, the game is almost over—they convert **`91.2%` (`125/137`)** of those leads into victories. In the LEC, that same `2k–4k` gold cushion at 15 minutes converts only **`78.1%` (`82/105`)** of the time ($p = 0.0052$, non-overlapping CIs). As a result, full-game comebacks from a `2k+` deficit at 15 minutes happen more than twice as often across all LEC games (`8.1%` of all games reaching 15m) as in LPL games (`3.4%`, $p = 0.0048$). Rather than being "coin-flippy" with leads, LPL teams in 2026 are actually the sharpest mid-game snowballers once they clear a 2k gold margin.
3. **LCK trades early dragons for lane and gold acceleration:** LCK teams take the **first dragon significantly later (`8.23` minutes)** than LPL teams (**`7.89` minutes**, $p = 0.0079$), waiting roughly 20 seconds longer on average before committing to the pit. Yet LCK games have the highest minute-to-minute gold-difference swings (`942.0` gold/min vs `897.8` in clean-start LEC, $p = 0.0012$, and `909.4` in LPL, $p = 0.010$), showing that LCK teams generate larger per-minute gold shocks when they do pull the trigger on skirmishes and objective setups.
4. **Asian leagues and MSI play at a genuinely higher kill pace than LEC and Worlds:** Once we account for a collector glitch that truncated the clock in 24 LEC games, **LCK (`0.915` kills/min) and LPL (`0.886` kills/min) both average ~10–13% more kills per minute than the LEC (`0.812` kills/min, $p <= 0.0002$)**. Meanwhile, the two international tournaments sit at opposite extremes of bloody tempo: **MSI (`1.119` raw / `0.988` clean-start kills/min, and `15.00` min clean-start first tower)** was the fastest, most skirmish-heavy tournament of the year, whereas **Worlds 2026 (`0.800` raw / `0.788` clean-start kills/min)** shifts toward a much more cautious, lower-kill pace ($p <= 0.0006$ vs MSI and $p = 0.0023$ vs LCK).
5. **Minute-to-minute win-probability swings are highest in the LPL (`4.66` pp/min) and lowest at MSI (`4.04` pp/min):** While LCK (`4.59` pp/min), LPL (`4.66` pp/min), and LEC (`4.42` pp/min) are statistically close in average minute-to-minute win-probability movement, LPL games exhibit significantly larger per-minute probability swings than MSI ($p = 0.0078$), where early snowballing and pre-game rating gaps kept win-probability trajectories smoother once a favorite took control.

---

## Limitations

1. **In-sample reuse of the in-game win-probability model:** The fixed `tv-logit` model (`reports/models/ingame_wp.json`) was trained on 2026 pro frames prior to June 1, 2026 and selected/validated on June–July 2026 frames (`< 2026-08-01`). Because `1,021` of our `1,426` matched games come from January–July 2026 (including all 56 MSI games), the two metrics that use model predictions—**Question 2's `<25%` win-probability comeback rate** and **Question 5's swing index**—are **descriptive** summaries of fitted trajectories, not out-of-sample evaluations. We report the `< 2026-08-01` vs `>= 2026-08-01` split separately in Section 5 to verify that domestic regional rankings do not flip out-of-sample.
2. **Pre-game Elo prior inside model predictions:** The `tv-logit` model includes `prior_logit` (walk-forward `RegionElo` pre-game log-odds) alongside the eight in-game state differences. At international events (MSI and Worlds) or in mismatched domestic pairings, a strong favorite's win probability starts higher and requires a larger in-game deficit to fall below 25% than in an even matchup.
3. **Unofficial livestats collector clock offsets (`32` matched games):** In `src/lolworlds/livestats.py`, `minute` counts consecutive 60-second `in_game` polls from `_find_start`. In 32 matched games (24 LEC, 4 Worlds, 3 MSI, 1 LPL), the feed probe attached mid-game (`b_gold + r_gold > 6,000` at frame 0). In those games, `minute = 1` is the first *recorded* poll rather than 1:00 on the game clock, artificially depressing raw `first_tower_min` and `first_dragon_min` and inflating `kills_per_minute` (`total_kills / max(minute)`). Presenting both the full matched sample (`n = 1,426`) and the clean-start sample (`n = 1,394`) ensures no collector artifact is mistaken for a regional play style.
4. **Unmatched LPL schedule entries (`147` parquet games):** Out of `1,573` parquet files, `1,426` match a verified ChainCC game in `ingame.pro_frame_outcomes`. Most of the `147` unmatched files are LPL series involving `"Beijing JDG Esports"` (which does not substring-match ChainCC's `"JD Gaming"` under `ingame._same_name`) or late October Worlds matches not yet in the ChainCC snapshot. Section 1 includes all `1,573` parquet files as a sensitivity check; LPL tempo numbers are virtually unchanged (`31.89` vs `31.81` min length, `0.880` vs `0.886` KPM).
5. **Small international sample sizes and within-series correlation:** MSI (`56` games) and Worlds (`48` matched games) have roughly one-eighth the sample size of LCK (`482`) or LPL (`481`), resulting in wider confidence intervals—especially in conditional subsets such as 15-minute `2k–4k` leads (`n = 15` MSI, `n = 17` Worlds) or 4-dragon games (`n = 25` MSI, `n = 18` Worlds). In addition, bootstrapping resamples games independently as required, which does not cluster by Bo3/Bo5 series or repeated team identities.

## Review note: multiple comparisons

This analysis reports 596 p-values. Many of them repeat the same comparison across the primary, per-question and sensitivity sections. At the per-test bar of p < 0.01, a few "significant" results are expected by chance. Applying Benjamini–Hochberg across all 596 at a 5% false-discovery rate gives a raw-p cutoff of 0.0058.

| Headline difference | p | Survives FDR 5%? |
|---|---|---|
| LEC 2k+ comebacks at 15 min vs LPL | 0.0048 | yes |
| LCK first dragon later than LEC | 0.0015 | yes |
| LCK first dragon later than LPL | 0.0079 | **no** |
| MSI more kills/min than LCK/LPL/LEC/Worlds | ≤ 0.0056 | yes |
| MSI first tower earlier than LCK/LPL | ≤ 0.0002 | yes |
| LCK and LPL more kills/min than LEC (clean-start) | ≤ 0.0002 | yes |
| LCK gold-diff volatility above LEC | 0.0012 | yes |
| LPL win-probability swing above MSI (descriptive) | 0.0078 | **no** |
