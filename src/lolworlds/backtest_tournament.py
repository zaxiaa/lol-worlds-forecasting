"""Historical Worlds forecasts with all model fitting frozen before Swiss.

GPTilt results are used only to reconstruct the field, score forecasts, and
condition the pre-knockout checkpoint. Identity and region evidence, tuning,
calibration, series noise, and rating updates all use strictly earlier games.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .ratings import RegionElo, log_loss, tune
from .tournament import SeriesResult, Simulator, Team, validate_tournament_scale

YEARS = (2023, 2024, 2025)
STAGES = ("knockouts", "semis", "final", "champion")
PLACEMENTS = ("Swiss exit", "QF loss", "SF loss", "runner-up", "champion")
CHECKPOINTS = ("pre_swiss", "pre_knockout")
VARIANTS = ("region_elo", "plain_elo", "uniform")
LOG_EPS = 1e-6


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _utc(value):
    """Sources store naive UTC; use the same representation for aware inputs."""
    return pd.to_datetime(value, utc=True).tz_localize(None)


def before_cutoff(g: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Filter *before* deriving membership, international flags or model inputs."""
    cutoff = _utc(cutoff)
    dates = pd.to_datetime(g.date, utc=True, format="mixed").dt.tz_localize(None)
    _require(dates.notna().all() and pd.notna(cutoff), "Missing game date or cutoff")
    h = g.loc[dates < cutoff].copy()
    h["date"] = dates[dates < cutoff].to_numpy()
    h["year"] = h.date.dt.year
    h = h.sort_values(["date", "game_id"]).reset_index(drop=True)
    _require(len(h) > 0 and h.date.max() < cutoff, "No strictly pre-cutoff history")
    _require(not h.game_id.duplicated().any(), "Duplicate historical game IDs")
    hl = data.home_leagues(h)
    blue = pd.Series([hl.get((t, y)) for t, y in zip(h.team_id_b, h.year)])
    red = pd.Series([hl.get((t, y)) for t, y in zip(h.team_id_r, h.year)])
    h["cross_league"] = h.league.isin(data.INTERNATIONAL) & blue.notna() & red.notna() & (blue != red)
    return h


@dataclass(frozen=True)
class HistoricalSeries:
    match_id: str
    stage: str
    start: pd.Timestamp
    a: str
    b: str
    a_wins: int
    b_wins: int
    best_of: int

    @property
    def winner(self):
        return self.a if self.a_wins > self.b_wins else self.b

    @property
    def loser(self):
        return self.b if self.a_wins > self.b_wins else self.a

    def result(self):
        return SeriesResult(self.a, self.b, self.a_wins, self.b_wins)

    def report(self):
        return {**asdict(self), "start": self.start.isoformat(), "winner": self.winner}


@dataclass
class HistoricalTournament:
    year: int
    cutoff: pd.Timestamp
    teams: list[Team]
    swiss: list[HistoricalSeries]
    quarterfinals: list[HistoricalSeries]
    semifinals: list[HistoricalSeries]
    final: HistoricalSeries
    records: dict[str, list[int]]
    placements: dict[str, int]
    identity_evidence: dict
    swiss_rematches: list[dict]

    @property
    def knockout_draw(self):
        return [(s.a, s.b) for s in self.quarterfinals]

    def report(self):
        return {
            "year": self.year, "swiss_start_utc": self.cutoff.isoformat(),
            "knockout_start_utc": min(s.start for s in self.quarterfinals).isoformat(),
            "verified": True,
            "teams": [{**asdict(t), **self.identity_evidence[t.name],
                       "swiss_record": self.records[t.name],
                       "placement": PLACEMENTS[self.placements[t.name]]} for t in self.teams],
            "swiss_by_round": {str(r): [s.report() for s in self.swiss if s.stage == f"Round {r}"]
                               for r in range(1, 6)},
            "quarterfinals_bracket_order": [s.report() for s in self.quarterfinals],
            "semifinals_bracket_order": [s.report() for s in self.semifinals],
            "final": self.final.report(),
            "swiss_rematches": self.swiss_rematches,
            "qf_seeding_checks": seeding_checks(self),
        }


def resolve_teams(names, g, gptilt_games, cutoff, year):
    """Map side-aligned Riot IDs using pre-cutoff evidence only; no fuzzy names."""
    h = before_cutoff(g, cutoff)
    pg = gptilt_games.copy()
    pg["datetime_utc"] = pd.to_datetime(pg.datetime_utc, utc=True, format="mixed").dt.tz_localize(None)
    pg = pg[pg.datetime_utc < cutoff]
    joined = pg.dropna(subset=["riot_game_id"]).merge(
        h[["game_id", "date", "team_id_b", "team_id_r"]],
        left_on="riot_game_id", right_on="game_id", validate="many_to_one")
    evidence = pd.concat([
        joined[["team_blue", "team_id_b", "date", "datetime_utc"]]
        .set_axis(["name", "team_id", "date", "source_date"], axis=1),
        joined[["team_red", "team_id_r", "date", "datetime_utc"]]
        .set_axis(["name", "team_id", "date", "source_date"], axis=1),
    ])
    domestic_names = pd.concat([
        h[["team_name_b", "team_id_b", "date"]].set_axis(["name", "team_id", "date"], axis=1),
        h[["team_name_r", "team_id_r", "date"]].set_axis(["name", "team_id", "date"], axis=1),
    ])
    hl, recent_names = data.home_leagues(h), data.team_names(h)
    teams, audit = [], {}
    for name in sorted(names):
        candidates = evidence[(evidence.name == name) & (evidence.date.dt.year == year)
                              & (evidence.source_date.dt.year == year)]
        method = "pre_cutoff_current_year_riot_game_id"
        if candidates.empty:
            candidates = evidence[evidence.name == name]
            method = "pre_cutoff_historical_riot_game_id"
        if candidates.empty:
            candidates = domestic_names[(domestic_names.name == name) & (domestic_names.date.dt.year == year)]
            method = "pre_cutoff_current_year_exact_name"
        ids = candidates.team_id.dropna().unique()
        _require(len(ids) == 1, f"{year}: ambiguous or missing ID for {name}: {list(ids)}")
        tid = ids[0]
        region = hl.get((tid, year))
        _require(region is not None, f"{year}: no pre-Swiss domestic region for {name}")
        teams.append(Team(name, tid, region))
        audit[name] = {"mapping_method": method, "mapping_observations": len(candidates),
                       "mapping_latest_game_utc": candidates.date.max().isoformat(),
                       "chaincc_name_before_cutoff": recent_names[tid]}
    _require(len({t.team_id for t in teams}) == len(names), f"{year}: multiple names map to one team ID")
    return teams, audit


def _read_series(row):
    try:
        a, b, bo, winner = (int(row.team1_score), int(row.team2_score), int(row.best_of), int(row.winner))
        _require(bo in (1, 3, 5) and min(a, b) >= 0 and max(a, b) == bo // 2 + 1
                 and min(a, b) < bo // 2 + 1, f"Invalid completed score in {row.match_id}")
        _require(winner == (1 if a > b else 2), f"Winner/score disagreement in {row.match_id}")
        start = _utc(row.datetime_utc)
        _require(pd.notna(start), f"Missing date in {row.match_id}")
        return HistoricalSeries(row.match_id, row.tab, start, row.team1, row.team2, a, b, bo)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid series {row.match_id}: {exc}") from exc


def validate_swiss(teams, swiss):
    names = {t.name for t in teams}
    _require(len(teams) == len(names) == len({t.team_id for t in teams}) == 16,
             "Swiss field must contain 16 distinct teams and IDs")
    _require(len(swiss) == 33, "Swiss must contain 33 series")
    regions = {t.name: t.region for t in teams}
    records = {t: [0, 0] for t in names}
    met, rematches = {}, []
    previous_end = None
    for rnd, count in enumerate((8, 8, 8, 6, 3), start=1):
        matches = [s for s in swiss if s.stage == f"Round {rnd}"]
        _require(len(matches) == count, f"Round {rnd}: expected {count} series")
        _require(previous_end is None or min(s.start for s in matches) > previous_end,
                 f"Round {rnd}: rounds overlap or dates are out of order")
        previous_end = max(s.start for s in matches)
        active = {t for t, r in records.items() if max(r) < 3}
        participants = [t for s in matches for t in (s.a, s.b)]
        _require(len(participants) == len(set(participants)) and set(participants) == active,
                 f"Round {rnd}: each active team must play exactly once")
        for s in matches:
            _require(records[s.a] == records[s.b] and sum(records[s.a]) == rnd - 1,
                     f"Round {rnd}: inconsistent records for {s.a} vs {s.b}")
            bo = 3 if 2 in records[s.a] else 1
            _require(s.best_of == bo and max(s.a_wins, s.b_wins) == bo // 2 + 1
                     and 0 <= min(s.a_wins, s.b_wins) < bo // 2 + 1,
                     f"Round {rnd}: invalid best-of or score")
            _require(rnd != 1 or regions[s.a] != regions[s.b], "Round 1: same-region pairing")
            pair = frozenset((s.a, s.b))
            if pair in met:
                rematches.append({"teams": [s.a, s.b], "rounds": [met[pair], rnd]})
            met[pair] = rnd
            records[s.winner][0] += 1
            records[s.loser][1] += 1
    expected = Counter({(3, 0): 2, (3, 1): 3, (3, 2): 3, (0, 3): 2, (1, 3): 3, (2, 3): 3})
    _require(Counter(map(tuple, records.values())) == expected,
             "Swiss final records must be two 3-0, three 3-1, three 3-2 and mirrored exits")
    return records, rematches


def reconstruct_tournament(g, matches, gptilt_games, year):
    main = matches[matches.tournament == f"{year} Season World Championship/Main Event"]
    expected = {**{f"Round {r}": n for r, n in enumerate((8, 8, 8, 6, 3), 1)},
                "Quarterfinals": 4, "Semifinals": 2, "Finals": 1}
    _require(main.tab.value_counts().to_dict() == expected, f"{year}: incomplete or unexpected Main Event stages")
    _require(not main.match_id.duplicated().any(), f"{year}: duplicate match IDs")
    series = sorted((_read_series(row) for row in main.itertuples()), key=lambda s: (s.start, s.match_id))
    _require(all(s.start.year == year for s in series), f"{year}: series date outside tournament year")
    swiss = [s for s in series if s.stage.startswith("Round ")]
    cutoff = min(s.start for s in swiss)
    names = {t for s in swiss for t in (s.a, s.b)}
    teams, audit = resolve_teams(names, g, gptilt_games, cutoff, year)
    records, rematches = validate_swiss(teams, swiss)
    qfs = [s for s in series if s.stage == "Quarterfinals"]
    sfs = [s for s in series if s.stage == "Semifinals"]
    final = next(s for s in series if s.stage == "Finals")
    qualifiers = {t for t, (w, _) in records.items() if w == 3}
    _require(len(qualifiers) == 8, f"{year}: expected eight qualifiers")
    previous = qualifiers
    last_date = max(s.start for s in swiss)
    for label, stage in (("QF", qfs), ("SF", sfs), ("final", [final])):
        participants = [t for s in stage for t in (s.a, s.b)]
        _require(set(participants) == previous and len(participants) == len(set(participants)),
                 f"{year}: {label} participants do not match prior-stage winners")
        _require(all(s.best_of == 5 for s in stage), f"{year}: knockouts must be Bo5")
        _require(min(s.start for s in stage) > last_date, f"{year}: knockout stages out of order")
        previous = {s.winner for s in stage}
        last_date = max(s.start for s in stage)
    # Recover the bracket's topology from QF -> SF participants, not QF dates.
    # Winners are reconstruction evidence only; forecasts receive the pairs.
    ordered_qfs = []
    for sf in sfs:
        feeders = [qf for qf in qfs if qf.winner in (sf.a, sf.b)]
        _require(len(feeders) == 2, f"{year}: cannot establish semifinal feeders")
        ordered_qfs.extend(feeders)
    _require(len({s.match_id for s in ordered_qfs}) == 4, f"{year}: ambiguous QF bracket")
    placements = {t: 0 for t in names}
    for category, reached in enumerate((qualifiers, {s.winner for s in qfs},
                                       {s.winner for s in sfs}, {final.winner}), 1):
        for t in reached:
            placements[t] = category
    return HistoricalTournament(year, cutoff, teams, swiss, ordered_qfs, sfs, final,
                                records, placements, audit, rematches)


def seeding_checks(event):
    losses = {t: r[1] for t, r in event.records.items() if r[0] == 3}
    pairs = event.knockout_draw
    perfect = [t for t, n in losses.items() if n == 0]
    halves = [next(i // 2 for i, pair in enumerate(pairs) if t in pair) for t in perfect]
    types = Counter(tuple(sorted((losses[a], losses[b]))) for a, b in pairs)
    regions = {t.name: t.region for t in event.teams}
    same = [[a, b] for a, b in pairs if regions[a] == regions[b]]
    return {"three_zero_opposite_halves": len(set(halves)) == 2,
            "three_zero_vs_three_two": types[(0, 2)] == 2,
            "remaining_three_two_vs_three_one": types[(1, 2)] == 1,
            "three_one_vs_three_one": types[(1, 1)] == 1,
            "any_same_region_qf": bool(same), "same_region_pairings": same}


def fit_before_cutoff(g, cutoff, *, plain=False):
    """Independent re-tuning, calibration and series-noise selection per year."""
    from .cli import _intl_series, _series_prob

    cutoff = _utc(cutoff)
    h = before_cutoff(g, cutoff)
    years = [cutoff.year - 2, cutoff.year - 1]
    val = (h.cross_league & h.year.isin(years)).to_numpy()
    _require(val.any() and h.loc[val, "y"].nunique() == 2, "Insufficient calibration/validation games")
    grid = {"k": [12, 16, 24], "k_league": [0] if plain else [16, 32, 48, 64],
            "side": [30], "regress": [0.25, 0.5, 0.75]}
    params, scores = tune(h, val, grid=grid)
    model = RegionElo(params)
    p_raw = model.run(h)
    model.fit_calibration(p_raw[val], h.y.to_numpy()[val])
    # Restrict even the series-construction input to the two validation years.
    ser = _intl_series(h.loc[val].copy(), p_raw[val], params.side)
    _require(len(ser) > 0 and ser.start.dt.year.isin(years).all()
             and (ser.start < cutoff).all(), "Invalid series-noise validation window")
    losses = {sd: log_loss(ser.y.to_numpy(), _series_prob(model, ser.d.to_numpy(),
              ser.best_of.to_numpy(), sd)) for sd in (0, 50, 100, 150, 200, 250, 300)}
    extra_sd = min(losses, key=losses.get)
    audit = {
        "cutoff_utc_exclusive": cutoff.isoformat(), "validation_years": years,
        "n_games_tuning_and_ratings": len(h), "first_game_utc": h.date.min().isoformat(),
        "latest_game_tuning_and_ratings_utc": h.date.max().isoformat(),
        "training_game_ids_sha256": hashlib.sha256("\n".join(h.game_id.astype(str)).encode()).hexdigest(),
        "n_on_or_after_cutoff_used": int((h.date >= cutoff).sum()),
        "n_validation_and_calibration_games": int(val.sum()),
        "latest_calibration_game_utc": h.loc[val, "date"].max().isoformat(),
        "n_validation_series": len(ser), "latest_validation_series_utc": ser.start.max().isoformat(),
        "params": asdict(params), "calibration": dict(zip(("a", "b"), model.calib)),
        "extra_sd": extra_sd, "team_sd": extra_sd / 2, "league_sd": extra_sd / 2,
        "series_val_logloss_by_extra_sd": {str(k): v for k, v in losses.items()},
        "tuning_grid": scores.to_dict("records"),
    }
    return model, audit


def uniform_probabilities(event, checkpoint):
    _require(checkpoint in CHECKPOINTS, f"Unknown checkpoint: {checkpoint}")
    if checkpoint == "pre_swiss":
        values = np.tile([0.5, 0.25, 0.125, 0.0625], (16, 1))
    else:
        known = np.array([event.records[t.name][0] == 3 for t in event.teams])
        values = known[:, None] * np.array([1, 0.5, 0.25, 0.125])
    return pd.DataFrame(values, index=[t.name for t in event.teams], columns=STAGES)


def placement_probabilities(probabilities):
    p = np.asarray(probabilities, dtype=float)
    _require(p.ndim == 2 and p.shape[1] == 4 and np.isfinite(p).all()
             and (p >= 0).all() and (p <= 1).all(), "Invalid stage probabilities")
    _require((np.diff(p, axis=1) <= 1e-12).all(), "Stage probabilities are not nested")
    return np.column_stack((1 - p[:, 0], p[:, :-1] - p[:, 1:], p[:, -1]))


def score_probabilities(probabilities, placements):
    p = np.asarray(probabilities, dtype=float)
    categories = np.asarray(placements, dtype=int)
    dist = placement_probabilities(p)
    _require(categories.shape == (len(p),) and np.isin(categories, range(5)).all(), "Invalid actual placements")
    actual = categories[:, None] >= np.arange(1, 5)
    metrics = {}
    for i, stage in enumerate(STAGES):
        # Correct deterministic outcomes have loss zero; impossible realized
        # outcomes are clipped at epsilon, including finite-Monte-Carlo zeros.
        realized = np.where(actual[:, i], p[:, i], 1 - p[:, i])
        metrics[stage] = {"log_loss": float(-np.log(np.clip(realized, LOG_EPS, 1)).mean()),
                          "brier": float(np.mean((p[:, i] - actual[:, i]) ** 2))}
    cdf = np.cumsum(dist, axis=1)[:, :-1]
    observed_cdf = categories[:, None] <= np.arange(4)
    return {"n_teams": len(p), "stages": metrics,
            "rps": float(np.mean((cdf - observed_cdf) ** 2))}


def run_backtest(snap: Path, *, n=20000, seed=2026, verbose=True, tournament_scale=1.0,
                 events=("worlds",), skip_unreconstructable=False, since=None):
    from . import backtest_events
    selected = backtest_events.parse_events(events)
    if selected != ("worlds",) or since is not None:
        extra = {} if since is None else {"since": since}
        return backtest_events.run_backtest(
            snap, events=selected, n=n, seed=seed, verbose=verbose,
            tournament_scale=tournament_scale, skip_unreconstructable=skip_unreconstructable, **extra)
    _require(n >= 20000, "Tournament backtest requires at least 20000 simulations per model/checkpoint/year")
    tournament_scale = validate_tournament_scale(tournament_scale)
    g = data.games(snap)
    matches = pd.read_parquet(snap / "gptilt" / "matches.parquet")
    pg = pd.read_parquet(snap / "gptilt" / "games.parquet",
                         columns=["riot_game_id", "datetime_utc", "team_blue", "team_red"])
    report = {
        "schema_version": 1, "snapshot": snap.name, "years": list(YEARS),
        "simulations_per_model_checkpoint_year": n, "seed": seed,
        "protocol": {
            "training_start_year": 2019, "cutoff": "strictly before GPTilt's first Swiss series, UTC",
            "validation": "cross-league games of the two calendar years before the tournament",
            "checkpoints": {"pre_swiss": "No played series or announced pairings; assumed QF seeding",
                            "pre_knockout": "All Swiss results and actual QF draw; same pre-Swiss ratings"},
            "plain_elo": "Independently tuned with k_league=0, same calibration and uncertainty pipeline",
            "uniform": "Exact equal-team probabilities; pre-knockout conditions on known qualifiers",
            "rps": "Mean squared cumulative error over the four boundaries of five ordered placements (normalized by 4)",
            "log_loss": f"Natural logarithms; realized-outcome probabilities clipped below {LOG_EPS}",
            "pooled": "Concatenate 16 teams per year (48 team-tournament observations per checkpoint/model)",
            "snapshot_caveat": "Retrospective 2026-10-29 snapshot, not historical as-published snapshots; source revisions cannot be ruled out",
            "simulator_caveats": ["Uses existing no-rematch pairing policy, with its fallback if a draw is impossible",
                                  "Round-1 draw ignores seed pools and announced pairings",
                                  "Team and league sd = extra_sd / 2, so a cross-league gap has total variance extra_sd**2"],
            "leaky_variants": False,
        },
        "tournaments": {}, "pooled": {},
    }
    pooled = {(cp, variant): [] for cp in CHECKPOINTS for variant in VARIANTS}
    for year in YEARS:
        if verbose:
            print(f"{year}: reconstructing field, Swiss and bracket", flush=True)
        event = reconstruct_tournament(g, matches, pg, year)
        actual = [event.placements[t.name] for t in event.teams]
        entry = {"reconstruction": event.report(), "fits": {},
                 "checkpoints": {cp: {} for cp in CHECKPOINTS}}
        for variant in VARIANTS:
            if variant != "uniform":
                if verbose:
                    print(f"{year}: tuning {variant} before {event.cutoff}", flush=True)
                model, fit = fit_before_cutoff(g, event.cutoff, plain=variant == "plain_elo")
                fit["field_ratings"] = {t.name: model.strength(t.team_id) for t in event.teams}
                entry["fits"][variant] = fit
            for cp_index, cp in enumerate(CHECKPOINTS):
                run_seed = seed + year * 10 + cp_index
                if variant == "uniform":
                    probs = uniform_probabilities(event, cp)
                else:
                    if verbose:
                        print(f"{year}: {variant} {cp}, {n:,} simulations", flush=True)
                    sim = Simulator(model, event.teams, fit["team_sd"], fit["league_sd"], seed=run_seed,
                                    tournament_scale=tournament_scale)
                    probs = sim.run([] if cp == "pre_swiss" else [s.result() for s in event.swiss], n=n,
                                    knockout_draw=None if cp == "pre_swiss" else event.knockout_draw)
                    probs = probs.loc[[t.name for t in event.teams], list(STAGES)]
                _require(np.allclose(probs.sum().to_numpy(), [8, 4, 2, 1]), "Invalid forecast stage totals")
                dist = placement_probabilities(probs)
                entry["checkpoints"][cp][variant] = {
                    "seed": run_seed if variant != "uniform" else None,
                    "metrics": score_probabilities(probs, actual),
                    "teams": [{"name": t.name, "team_id": t.team_id,
                               "actual_placement": PLACEMENTS[actual[i]],
                               "stage_probabilities": probs.loc[t.name].to_dict(),
                               "placement_probabilities": dict(zip(PLACEMENTS, dist[i]))}
                              for i, t in enumerate(event.teams)],
                }
                pooled[(cp, variant)].append((probs.to_numpy(), actual))
        report["tournaments"][str(year)] = entry
    for cp in CHECKPOINTS:
        report["pooled"][cp] = {}
        for variant in VARIANTS:
            observations = pooled[(cp, variant)]
            report["pooled"][cp][variant] = score_probabilities(
                np.concatenate([p for p, _ in observations]), np.concatenate([y for _, y in observations]))
    if tournament_scale != 1.0:
        report["protocol"]["simulator_caveats"][-1] = (
            f"Team and league sd = {tournament_scale:g} * extra_sd / 2; "
            "series extra_sd and all model fitting are unchanged")
        report["tournament_scale"] = tournament_scale
    return report


def markdown_report(report):
    """Render from the saved numbers so the prose and tables stay reproducible."""
    if report.get("schema_version") == 2:
        from .backtest_events import markdown_report as event_report
        return event_report(report)
    lines = ["# Worlds tournament backtest: 2023-2025", "",
             f"Snapshot: `{report['snapshot']}`. {report['simulations_per_model_checkpoint_year']:,} simulations "
             f"per fitted model, checkpoint and year; base seed {report['seed']}. Uniform probabilities are exact.", "",
             "## Protocol", "",
             "Each year independently re-tunes RegionElo and plain Elo (k_league=0), fits logistic calibration, "
             "and selects series extra_sd using cross-league games from the preceding two calendar years. "
             "All tuning inputs, league membership, calibration, noise selection and rating updates are strictly "
             "before the first Swiss series. Ratings start in 2019 and remain frozen at that cutoff for both checkpoints. "
             "No cached 2026 backtest parameters are used.", "",
             "Pre-Swiss simulates the full event with the existing QF seeding assumption, no announced pairings, "
             "and no round-1 seed pools. Pre-knockout conditions on the complete Swiss and actual bracket, without "
             "updating ratings. Uniform gives every team stage probabilities 1/2, 1/4, 1/8, 1/16 before Swiss; "
             "after Swiss it gives each qualifier 1, 1/2, 1/4, 1/8 and each eliminated team zero. " +
             ("Both Elo variants use team_sd = league_sd = extra_sd / 2 (cross-league gap variance = extra_sd**2)."
              if report.get("tournament_scale", 1.0) == 1.0 else
              f"Both Elo variants use team_sd = league_sd = {report['tournament_scale']:g} * extra_sd / 2."), "",
             "Log-loss uses natural logs and clips realized-outcome probabilities below 1e-6; correct certain "
             "outcomes score zero. Brier is mean squared error. RPS uses ordered categories Swiss exit, QF loss, "
             "SF loss, runner-up, champion and divides the sum of cumulative squared errors by four. "
             "For these nested events it equals the mean of the four stage Brier scores. Lower is better for all metrics. "
             "Per-year scores include all 16 teams; pooled scores include all 48 team-tournament observations. "
             "Pre-knockout reach-knockouts scores are zero because qualification is already known.", "",
             "## Reconstruction and cutoff audit", "",
             "All years pass the 16-team, 33-Swiss-series and seven-knockout-series checks. Every active team plays "
             "once per round against an equal record, with the expected Bo1/Bo3 score. Final records are two 3-0, "
             "three 3-1, three 3-2, two 0-3, three 1-3 and three 2-3. QF order is recovered by tracing QF winners "
             "into the actual SF pairings; only the resulting draw, never knockout results, reaches the simulator.", "",
             "| Year | Exclusive Swiss cutoff (UTC) | Latest model game (UTC) | Training games | Validation years | Intl games / series |",
             "|---|---|---|---:|---|---:|"]
    for year, entry in report["tournaments"].items():
        fit = entry["fits"]["region_elo"]
        lines.append(f"| {year} | {fit['cutoff_utc_exclusive']} | {fit['latest_game_tuning_and_ratings_utc']} | "
                     f"{fit['n_games_tuning_and_ratings']} | {', '.join(map(str, fit['validation_years']))} | "
                     f"{fit['n_validation_and_calibration_games']} / {fit['n_validation_series']} |")
    lines += ["", "The JSON records every mapped team ID and region, identity evidence, every series by round, "
              "bracket order, all parameter candidates, cutoff audits and training-ID hashes, team probabilities "
              "and actual placements. Riot game IDs are joined with blue/red orientation using only pre-cutoff games. "
              "LNG uses older matches in 2023/2024; Weibo 2023 uses an unambiguous pre-cutoff exact ChainCC name. "
              "The repository's region aliases apply: PCS -> LCP, LTA N -> LCS, LTA S -> CBLOL.", "",
              "| Year | Model | k | k_league | side | regress | Calibration a / b | extra_sd |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for year, entry in report["tournaments"].items():
        for variant, fit in entry["fits"].items():
            p, c = fit["params"], fit["calibration"]
            lines.append(f"| {year} | {variant} | {p['k']:g} | {p['k_league']:g} | {p['side']:g} | "
                         f"{p['regress']:g} | {c['a']:.4f} / {c['b']:.4f} | {fit['extra_sd']} |")
    for cp in CHECKPOINTS:
        lines += ["", f"## {cp.replace('_', '-').capitalize()} scores", "",
                  "Each stage cell is **log-loss / Brier**.", "",
                  "| Year | Model | Reach knockouts | Reach semis | Reach final | Champion | RPS |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for year in [*report["tournaments"], "Pooled"]:
            for variant in VARIANTS:
                metrics = (report["pooled"][cp][variant] if year == "Pooled" else
                           report["tournaments"][year]["checkpoints"][cp][variant]["metrics"])
                cells = [f"{max(0.0, metrics['stages'][s]['log_loss']):.4f} / {metrics['stages'][s]['brier']:.4f}"
                         for s in STAGES]
                lines.append(f"| {year} | {variant} | " + " | ".join(cells) + f" | {metrics['rps']:.4f} |")
    lines += ["", "## QF seeding assumption versus actual draws", "",
              "QF1/QF2 feed SF1; QF3/QF4 feed SF2. Bracket halves may be mirrored without changing the checks.", "",
              "| Year | 3-0 opposite halves | Both 3-0 vs 3-2 | Other 3-2 vs 3-1 | 3-1 vs 3-1 | Any same-region QF |",
              "|---|---|---|---|---|---|"]
    keys = ("three_zero_opposite_halves", "three_zero_vs_three_two", "remaining_three_two_vs_three_one",
            "three_one_vs_three_one", "any_same_region_qf")
    for year, entry in report["tournaments"].items():
        checks = entry["reconstruction"]["qf_seeding_checks"]
        lines.append(f"| {year} | " + " | ".join("Yes" if checks[k] else "No" for k in keys) + " |")
    lines += ["", "| Year | QF1 | QF2 | QF3 | QF4 |", "|---|---|---|---|---|"]
    for year, entry in report["tournaments"].items():
        rec = entry["reconstruction"]
        records = {t["name"]: "-".join(map(str, t["swiss_record"])) for t in rec["teams"]}
        pairs = [f"{s['a']} ({records[s['a']]}) {s['a_wins']}-{s['b_wins']} {s['b']} ({records[s['b']]})"
                 for s in rec["quarterfinals_bracket_order"]]
        lines.append(f"| {year} | " + " | ".join(pairs) + " |")
    lines += ["", "Same-region QFs: 2024 LNG Esports-Weibo Gaming (LPL); 2025 Gen.G-Hanwha Life Esports (LCK). "
              "There were none in 2023. The observed 2023 KT Rolster-Dplus Kia rematch (rounds 2 and 5) is retained "
              "in the reconstruction. Pre-Swiss simulations retain the existing simulator's no-rematch policy "
              "and its fallback when a draw is impossible; they do not fully reproduce the 2023 format.", "",
              "## Interpretation", ""]
    pre, ko = report["pooled"]["pre_swiss"], report["pooled"]["pre_knockout"]
    comparison = "improves on" if pre["region_elo"]["rps"] < pre["plain_elo"]["rps"] else "does not improve on"
    lines += [f"RegionElo's pooled pre-Swiss RPS is {pre['region_elo']['rps']:.4f}, versus "
              f"{pre['plain_elo']['rps']:.4f} for plain Elo and {pre['uniform']['rps']:.4f} for uniform; "
              f"it {comparison} plain Elo on this placement score, with gains concentrated in predicting "
              "qualifiers and semifinalists. Champion predictions are weaker: pre-Swiss champion log-loss is "
              f"{pre['region_elo']['stages']['champion']['log_loss']:.4f}, worse than uniform's "
              f"{pre['uniform']['stages']['champion']['log_loss']:.4f}. With the actual QF draw, RegionElo's RPS "
              f"of {ko['region_elo']['rps']:.4f} is only slightly better than uniform's {ko['uniform']['rps']:.4f}, "
              f"and champion log-loss remains worse ({ko['region_elo']['stages']['champion']['log_loss']:.4f} "
              f"versus {ko['uniform']['stages']['champion']['log_loss']:.4f}). The later checkpoint benefits from "
              "knowing which teams survived, so its lower RPS is not evidence of better fitted ratings. "
              "There are only 3 tournaments, the teams' outcomes within each "
              "tournament are dependent, and the champion is T1 in all three: these results cannot establish broad "
              "calibration or a statistically reliable ranking of models. The seeding checks support the QF "
              "assumption in these observed draws, not a universal rule. Source revisions in the retrospective "
              "2026-10-29 snapshot cannot be ruled out, so this is a strict event-time cutoff backtest, not proof of "
              "what an unrevised historical snapshot would have predicted. Monte Carlo also adds sampling error "
              "(at 20,000 draws, at most about 0.35 percentage points of standard error for one probability).", "",
              "## Reproduce", "", "```powershell",
              f".venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot {report['snapshot']} "
              f"-n {report['simulations_per_model_checkpoint_year']} --seed {report['seed']}",
              ".venv/Scripts/python -m pytest -q tests", "```", ""]
    return "\n".join(lines)
