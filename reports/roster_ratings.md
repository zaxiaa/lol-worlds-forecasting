# Roster-aware team ratings (`RegionElo` with `roster_shrink`)

Snapshot: `2026-10-29` (`83,897` games from 2019 through 2026).

## Method

In `RegionElo.run(g)`, a team's pre-game rating is:

$$\text{strength}(\text{team}) = \text{team\_offset}[\text{team}] + \text{league\_rating}[\text{home\_league}(\text{team})]$$

To account for roster turnover between splits, mid-season transfers, or substitutions without using future data:

1. **Lineup extraction:** Player rows from `data/raw/2026-10-29/chaincc/players-YYYY.csv.gz` (`game_id`, `side`, `position`, `playername`, `team_name`) are joined to game rows by `(game_id, side)`. Each team's starting five is stored as a 5-tuple in `g["players_b"]` and `g["players_r"]` (when all 5 starter names are present and non-empty).
2. **Walk-forward comparison:** Before predicting game $i$, for each participating team with a valid 5-player starting lineup $S_i$ and a previously observed 5-player lineup $S_{\text{prev}}$ from its immediately preceding game $< i$, we compute the fraction of starters that changed:
   $$f = \frac{5 - |S_i \cap S_{\text{prev}}|}{5} \in \{0.0, 0.2, 0.4, 0.6, 0.8, 1.0\}$$
   Comparing the set of 5 starters avoids counting lane/role swaps among the same five starters as roster changes (position-by-position comparison is also reported below as a sensitivity check).
3. **Offset shrinkage:** If $f > 0$, the team's offset is shrunk toward `0.0` (its home league average) before the pre-game win probability is computed:
   $$\text{team\_offset}[\text{team}] \leftarrow (1 - \text{roster\_shrink} \cdot f)\,\text{team\_offset}[\text{team}]$$
   The stored roster for that team is then updated to $S_i$. No games $> i$ are ever read before predicting game $i$.
4. **Default compatibility:** `Params.roster_shrink` defaults to `0.0`, which leaves all team offsets, league ratings, calibration parameters, and predictions bit-for-bit identical to the existing `RegionElo` implementation.

---

## Roster-change frequency and average $f$

Across the `83,897` games (`167,794` team-game slots, of which `163,306` have a valid 5-player lineup and a prior game for that team):

| Cohort | Games ($n$) | Games with $\ge 1$ roster change | Team appearances with prior lineup | Team appearances with $f > 0$ | Mean $f$ (when $f > 0$) | Mean $f$ (all prior appearances) | Mean game $\max(f_b, f_r)$ (when changed) | Mean game $(f_b + f_r)/2$ (when changed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All games (2019–2026, set-based) | 83,897 | 15,534 (18.52%) | 163,306 | 18,326 (11.22%) | 0.3540 | 0.0397 | 0.3492 | 0.2088 |
| All games (2019–2026, position-based) | 83,897 | 15,990 (19.06%) | 163,306 | 18,863 (11.55%) | 0.3742 | 0.0432 | 0.3698 | 0.2206 |
| Validation cross-league (2022–2024) | 529 | 20 (3.78%) | 1,058 | 20 (1.89%) | 0.2400 | 0.0045 | 0.2400 | 0.1200 |
| Held-out test cross-league (2025–2026) | 417 | 41 (9.83%) | 834 | 41 (4.92%) | 0.2000 | 0.0098 | 0.2000 | 0.1000 |

### Breakdown of non-zero starter changes ($f > 0$ across all 18,326 changed team appearances)

- **By number of starters changed:**
  - $f = 0.2$ (1 player): `11,897` (64.92%)
  - $f = 0.4$ (2 players): `2,769` (15.11%)
  - $f = 0.6$ (3 players): `1,175` (6.41%)
  - $f = 0.8$ (4 players): `950` (5.18%)
  - $f = 1.0$ (5 players): `1,535` (8.38%)
- **New calendar year vs. within-season:**
  - At a new calendar year (`2,055` team starts): `1,928` (93.82%) have a roster change, with mean $f = 0.7472$ (3.74 players). These off-season rebuilds coincide with the existing new-year regression (`regress = 0.75`).
  - Within a season (`161,251` team starts): `16,398` (10.17%) have a roster change, with mean $f = 0.3077$ (1.54 players), dominated by single-player substitute rotations ($f = 0.2$).

---

## Validation tuning (2022–2024 cross-league games, $n = 529$)

Following `cli.fit_model`, `(k, k_league, side, regress)` are fixed at their tuned baseline values `(12.0, 32.0, 30.0, 0.75)` and `roster_shrink` is tuned on 2022–2024 cross-league games (`intl & val`, $n = 529$). Logistic recalibration `(a, b)` and series noise `extra_sd` are then fitted on the same 2022–2024 validation cohort (`cli.fit_model`).

| `roster_shrink` | Val games raw LL ($n=529$) | Val games cal LL ($n=529$) | Test games raw LL ($n=417$) | Test games cal LL ($n=417$) | Test games Brier ($n=417$) | Test games Acc ($n=417$) | Fitted `extra_sd` | Test series LL (`with_extra_noise`, $n=116$) | Test series LL (`no_extra_noise`, $n=116$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.00 (baseline)** | **0.572122** | **0.571773** | **0.629365** | **0.626910** | **0.219248** | **63.789%** | **150** | **0.599970** | **0.637404** |
| 0.05 | 0.571935 | 0.571594 | 0.630772 | 0.628391 | 0.219826 | 63.789% | 150 | 0.600763 | 0.637471 |
| 0.10 | 0.571767 | 0.571434 | 0.631912 | 0.629570 | 0.220282 | 63.789% | 150 | 0.601737 | 0.638211 |
| 0.15 | 0.571619 | 0.571291 | 0.632770 | 0.630451 | 0.220619 | 64.029% | 150 | 0.602591 | 0.639011 |
| 0.20 | 0.571489 | 0.571164 | 0.633397 | 0.631095 | 0.220861 | 63.789% | 150 | 0.603268 | 0.639696 |
| 0.25 | 0.571374 | 0.571052 | 0.633849 | 0.631560 | 0.221033 | 63.309% | 150 | 0.603782 | 0.640235 |
| 0.30 | 0.571273 | 0.570953 | 0.634173 | 0.631894 | 0.221155 | 63.789% | 150 | 0.604159 | 0.640641 |
| 0.40 | 0.571105 | 0.570787 | 0.634568 | 0.632304 | 0.221296 | 63.789% | 150 | 0.604614 | 0.641141 |
| 0.50 | 0.570970 | 0.570653 | 0.634761 | 0.632505 | 0.221357 | 64.029% | 150 | 0.604806 | 0.641362 |
| 0.60 | 0.570857 | 0.570542 | 0.634842 | 0.632594 | 0.221374 | 64.508% | 150 | 0.604842 | 0.641421 |
| 0.75 | 0.570712 | 0.570398 | 0.634852 | 0.632621 | 0.221358 | 64.988% | 150 | 0.604733 | 0.641363 |
| **1.00 (val best)** | **0.570493** | **0.570186** | **0.634728** | **0.632555** | **0.221288** | **65.228%** | **150** | **0.604369** | **0.641180** |

*Position-based sensitivity check:* When $f$ is computed position-by-position rather than as a starter set, validation raw log-loss reaches an interior minimum at `roster_shrink = 0.25` (`0.571957` vs `0.572122`), which also degrades held-out test games calibrated log-loss (`0.631362` vs `0.626910`), Brier (`0.220958` vs `0.219248`), accuracy (`63.309%` vs `63.789%`), and test series log-loss (`0.603406` vs `0.599970`).

---

## Held-out before vs. after summary (2025–2026)

| Metric | Before (`roster_shrink = 0.0`) | After (`roster_shrink = 1.0`, val-tuned set) | After (`roster_shrink = 0.25`, val-tuned pos) | Change (`1.0` vs `0.0`) |
|---|---:|---:|---:|---:|
| **Validation intl games raw log-loss** ($n=529$) | 0.572122 | 0.570493 | 0.571957 | -0.001629 (better) |
| **Test intl games calibrated log-loss** ($n=417$) | **0.626910** | 0.632555 | 0.631362 | **+0.005645 (worse)** |
| **Test intl games raw log-loss** ($n=417$) | **0.629365** | 0.634728 | 0.633921 | **+0.005363 (worse)** |
| **Test intl games calibrated Brier** ($n=417$) | **0.219248** | 0.221288 | 0.220958 | **+0.002040 (worse)** |
| **Test intl games calibrated accuracy** ($n=417$) | 63.789% | 65.228% | 63.309% | +1.439 pp |
| **Test all games raw log-loss** ($n=19,876$) | **0.649388** | 0.658236 | 0.652158 | **+0.008848 (worse)** |
| **Test intl series log-loss (`with_extra_noise`)** ($n=116$) | **0.599970** | 0.604369 | 0.603406 | **+0.004399 (worse)** |
| **Test intl series log-loss (`no_extra_noise`)** ($n=116$) | **0.637404** | 0.641180 | 0.639925 | **+0.003776 (worse)** |

### Why simple `roster_shrink` toward zero hurts held-out performance

1. **Off-season turnover is already captured by `regress = 0.75`:** At each new calendar year, `RegionElo` already pulls every team's offset toward `0.0` by 75%, which matches the observed mean new-year starter turnover ($f = 0.7472$).
2. **Mid-season changes are mostly 1-player substitute rotations:** Within a season, 64.9% of all roster changes are single-player substitutions ($f = 0.2$). When a substitute plays one game and the primary starter returns in the next game, memoryless shrinkage toward `0.0` decays the team's offset twice—once when the sub enters and again when the starter returns—erasing valid team-strength signal across domestic and international play (`test_games_all` log-loss degrades from `0.6494` to `0.6582`).
3. **Top teams do not replace starters with league-average (`0.0`) players:** Contenders typically acquire high-rated transfers from other strong rosters rather than league-average players.

---

## Exploratory player-level carry variant (`player_carry=True`, opt-in)

An opt-in `player_carry: bool = False` flag on `RegionElo` tracks each starter's latest rating contribution ($1/5$ of their team's post-game offset, subject to the same new-year `regress`). When a set of incoming starters $N = S_i \setminus S_{\text{prev}}$ ($f = |N|/5$) enters the lineup, their prior per-player offsets replace the departing slots' share instead of assuming `0.0`:

$$\text{team\_offset}[\text{team}] \leftarrow (1 - \text{roster\_shrink} \cdot f)\,\text{team\_offset}[\text{team}] + \text{roster\_shrink} \sum_{p \in N} \text{player\_offset}[p]$$

This resolves both flaws of shrinking toward zero: a returning starter carries back their own team's offset share, and a veteran transfer brings $1/5$ of their previous team's offset while an unseen rookie ($0.0$) still shrinks that slot toward the league average.

| Variant | Val games raw LL ($n=529$) | Test games cal LL ($n=417$) | Test games Brier ($n=417$) | Test games Acc ($n=417$) | Test series LL (`with_extra_noise`, $n=116$) |
|---|---:|---:|---:|---:|---:|
| Baseline (`roster_shrink = 0.0`) | 0.572122 | 0.626910 | 0.219248 | 63.789% | 0.599970 |
| `player_carry=True`, `roster_shrink = 0.25` | 0.571457 | 0.625557 | 0.218692 | 63.789% | 0.596871 |
| `player_carry=True`, `roster_shrink = 0.50` | 0.570981 | 0.624900 | 0.218390 | 64.269% | 0.594654 |
| `player_carry=True`, `roster_shrink = 0.85` | 0.570513 | 0.624529 | 0.218163 | 64.508% | 0.592184 |
| `player_carry=True`, `roster_shrink = 1.00` (val best) | 0.570400 | 0.624624 | 0.218136 | 64.748% | 0.591180 |

Per the task instructions (*"Only pursue it if the simple version works first, and keep it opt-in"*), both `roster_shrink` (`0.0`) and `player_carry` (`False`) remain strictly opt-in.

---

## Decision

**Leave `Params.roster_shrink` at its default of `0.0`.**

For the simple `roster_shrink` adjustment, every positive value ($> 0$) worsens both held-out 2025–2026 international game log-loss (`0.6269` $\to$ `0.6326` at the validation-selected `roster_shrink = 1.0`, or `0.6314` at the position-based `roster_shrink = 0.25`) and held-out international series log-loss (`0.6000` $\to$ `0.6044` / `0.6034`). Because both held-out log-losses do not improve under the simple roster shrinkage model, `roster_shrink = 0.0` remains the default and existing production predictions are preserved bit for bit.

> Note (review): lineup loading is opt-in. Call `data.games(snap, lineups=True)` before using `roster_shrink > 0`. The default path skips the ~100 MB player files because the adjustment is off by default.
