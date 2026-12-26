"""Offline LOYO calibration of RegionElo's tournament uncertainty multiplier.

Run with .venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29.
Each historical model is fitted once, using the unchanged cutoff pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import backtest_tournament as bt, data
from .tournament import Simulator, validate_tournament_scale

GRID = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)


def select_scale(training_scores, *, checkpoints=bt.CHECKPOINTS):
    """Select using only the supplied training years; ties favor smaller scales.

    Scores are year -> scale -> checkpoint -> metrics. Pool teams within each
    checkpoint, then average the two checkpoint RPS values with equal weight.
    """
    if not training_scores:
        raise ValueError("At least one training year is required")
    scales = sorted(next(iter(training_scores.values())))
    if not scales or any(set(rows) != set(scales) for rows in training_scores.values()):
        raise ValueError("All training years must have the same nonempty scale grid")
    objectives = {}
    for scale in scales:
        validate_tournament_scale(scale)
        checkpoint_rps = []
        for cp in checkpoints:
            metrics = [rows[scale][cp] for rows in training_scores.values()]
            weights = np.array([m["n_teams"] for m in metrics], dtype=float)
            values = np.array([m["rps"] for m in metrics], dtype=float)
            if not (np.isfinite(values).all() and np.isfinite(weights).all() and (weights > 0).all()):
                raise ValueError("Invalid selection scores or team counts")
            checkpoint_rps.append(float(np.average(values, weights=weights)))
        objectives[scale] = float(np.mean(checkpoint_rps))
    return min(scales, key=lambda scale: (objectives[scale], scale)), objectives


def select_loyo(grid_scores):
    """Remove the held-out year before handing any scores to the selector."""
    if len(grid_scores) < 2:
        raise ValueError("LOYO requires at least two years")
    folds = {}
    for held_out in sorted(grid_scores):
        training = {year: rows for year, rows in grid_scores.items() if year != held_out}
        scale, objectives = select_scale(training)
        folds[held_out] = {"training_years": sorted(training), "selected_scale": scale,
                           "training_mean_rps_by_scale": objectives}
    return folds


def select_loeo(grid_scores):
    """Hold out an entire event, including both checkpoints and all its teams."""
    from .backtest_events import CHECKPOINTS
    if len(grid_scores) < 2:
        raise ValueError("Leave-one-event-out requires at least two events")
    folds = {}
    for held_out in sorted(grid_scores):
        training = {event: scores for event, scores in grid_scores.items() if event != held_out}
        scale, objectives = select_scale(training, checkpoints=CHECKPOINTS)
        folds[held_out] = {"training_events": sorted(training), "selected_scale": scale,
                           "training_mean_rps_by_scale": objectives}
    return folds


def run_calibration(snap: Path, *, selection_n=10000, report_n=20000, seed=2026, grid=GRID,
                    events=("worlds",), skip_unreconstructable=False, since=None):
    from . import backtest_events as be
    if be.parse_events(events) != ("worlds",) or since is not None:
        return run_event_calibration(snap, selection_n=selection_n, report_n=report_n, seed=seed,
                                     grid=grid, events=events, skip_unreconstructable=skip_unreconstructable, since=since)
    if selection_n < 10000 or report_n < 20000:
        raise ValueError("Use at least 10000 selection and 20000 reporting simulations")
    scales = sorted({validate_tournament_scale(s) for s in grid})
    if not scales or 1.0 not in scales:
        raise ValueError("The scale grid must include 1.0")
    start = time.perf_counter()
    g = data.games(snap)
    matches = pd.read_parquet(snap / "gptilt" / "matches.parquet")
    pg = pd.read_parquet(snap / "gptilt" / "games.parquet",
                         columns=["riot_game_id", "datetime_utc", "team_blue", "team_red"])
    fitted, grid_scores, tournaments = {}, {}, {}

    def simulate(event, model, fit, scale, cp, n):
        cp_index = bt.CHECKPOINTS.index(cp)
        probs = Simulator(model, event.teams, fit["team_sd"], fit["league_sd"],
                          seed=seed + event.year * 10 + cp_index, tournament_scale=scale).run(
            [] if cp == "pre_swiss" else [s.result() for s in event.swiss], n=n,
            knockout_draw=None if cp == "pre_swiss" else event.knockout_draw)
        probs = probs.loc[[t.name for t in event.teams], list(bt.STAGES)].to_numpy()
        if not np.allclose(probs.sum(axis=0), [8, 4, 2, 1]):
            raise ValueError("Invalid forecast stage totals")
        return probs

    for year in bt.YEARS:
        event = bt.reconstruct_tournament(g, matches, pg, year)
        print(f"{year}: fitting RegionElo once before {event.cutoff}", flush=True)
        fit_start = time.perf_counter()
        model, fit = bt.fit_before_cutoff(g, event.cutoff)
        fit["field_ratings"] = {t.name: model.strength(t.team_id) for t in event.teams}
        fit_seconds = time.perf_counter() - fit_start
        actual = [event.placements[t.name] for t in event.teams]
        fitted[year] = event, model, fit
        tournaments[year] = {"reconstruction": event.report(), "fit": fit,
                             "fit_seconds": fit_seconds, "checkpoints": {}}
        print(f"{year}: fit completed in {fit_seconds:.1f}s; selecting with {selection_n:,} draws", flush=True)
        grid_scores[year] = {}
        zero_noise = {}
        for scale in scales:
            grid_scores[year][scale] = {}
            for cp in bt.CHECKPOINTS:
                # Multiplication cannot change zero noise; reuse the identical run.
                if fit["extra_sd"] == 0 and cp in zero_noise:
                    probs = zero_noise[cp]
                else:
                    probs = simulate(event, model, fit, scale, cp, selection_n)
                    zero_noise[cp] = probs
                grid_scores[year][scale][cp] = bt.score_probabilities(probs, actual)
            print(f"{year}: scale {scale:g}, mean RPS "
                  f"{np.mean([m['rps'] for m in grid_scores[year][scale].values()]):.6f}", flush=True)

    # Freeze every choice using selection runs before any reporting runs.
    folds = select_loyo(grid_scores)
    final_scale, final_objectives = select_scale(grid_scores)
    variants = ("loyo", "scale_1", "uniform", "all_year_fit")
    pooled = {(cp, variant): [] for cp in bt.CHECKPOINTS for variant in variants}
    for year, (event, model, fit) in fitted.items():
        actual = [event.placements[t.name] for t in event.teams]
        chosen = {"loyo": folds[year]["selected_scale"], "scale_1": 1.0,
                  "uniform": None, "all_year_fit": final_scale}
        print(f"{year}: held-out scale {chosen['loyo']:g}; reporting with {report_n:,} draws", flush=True)
        for cp_index, cp in enumerate(bt.CHECKPOINTS):
            cache = {}
            entries = tournaments[year]["checkpoints"][cp] = {}
            for variant, scale in chosen.items():
                if scale is None:
                    probs = bt.uniform_probabilities(event, cp).to_numpy()
                else:
                    key = 1.0 if fit["extra_sd"] == 0 else scale
                    if key not in cache:
                        cache[key] = simulate(event, model, fit, scale, cp, report_n)
                    probs = cache[key]
                entries[variant] = {
                    "tournament_scale": scale, "seed": None if scale is None else seed + year * 10 + cp_index,
                    "metrics": bt.score_probabilities(probs, actual),
                    "teams": [{"name": t.name, "team_id": t.team_id,
                               "actual_placement": bt.PLACEMENTS[actual[i]],
                               "stage_probabilities": dict(zip(bt.STAGES, probs[i]))}
                              for i, t in enumerate(event.teams)],
                }
                pooled[cp, variant].append((probs, actual))
    pooled_scores = {cp: {variant: bt.score_probabilities(
        np.concatenate([p for p, _ in pooled[cp, variant]]),
        np.concatenate([y for _, y in pooled[cp, variant]])) for variant in variants} for cp in bt.CHECKPOINTS}
    passes = {cp: pooled_scores[cp]["loyo"]["rps"] < pooled_scores[cp]["scale_1"]["rps"]
              for cp in bt.CHECKPOINTS}
    adopt = all(passes.values())
    return {
        "schema_version": 1, "snapshot": snap.name, "years": list(bt.YEARS), "grid": scales,
        "selection_simulations": selection_n, "reporting_simulations": report_n, "seed": seed,
        "protocol": {
            "parameterization": "team_sd = league_sd = tournament_scale * extra_sd / 2; tournament_scale >= 1",
            "criterion": "Pool team RPS within each checkpoint, then average both checkpoints equally",
            "folds": "Select on the other two years only; freeze choices before reporting held-out outcomes",
            "tie_break": "Smallest scale", "fits_per_year": 1,
            "model_fitting": "Unchanged backtest_tournament.fit_before_cutoff; frozen before Swiss for both checkpoints",
            "seeds": "Same seed + year * 10 + checkpoint_index at every scale and simulation count, matching tournament_backtest",
            "reporting": f"{report_n}-draw runs freshly scored after selection; scale 1 uses the original backtest seeds",
            "metrics": "Same normalized placement RPS and binary stage natural-log losses as tournament_backtest, all 16 teams per year",
        },
        "selection_scores": grid_scores, "loyo_folds": folds,
        "final_fit": {"training_years": list(bt.YEARS), "selected_scale": final_scale,
                      "training_mean_rps_by_scale": final_objectives},
        "tournaments": tournaments, "pooled": pooled_scores,
        "decision": {"loyo_beats_scale_1_by_checkpoint": passes,
                     "adopt_all_year_scale": adopt, "forecast_default": final_scale if adopt else 1.0},
        "elapsed_seconds": time.perf_counter() - start,
    }


def markdown_report(report):
    if report.get("schema_version") == 2:
        return event_markdown_report(report)
    lines = ["# Tournament uncertainty calibration: Worlds 2023–2025", "",
             f"Offline snapshot `{report['snapshot']}`. Grid: " + ", ".join(f"{s:g}" for s in report["grid"]) + ".", "",
             "## Method", "",
             "One multiplier, `tournament_scale >= 1`, sets `team_sd = league_sd = tournament_scale * extra_sd / 2`. "
             "Scale 1 preserves the original simulator arithmetic and random-number sequence. "
             "The same simulator parameter is available to historical backtests and the RegionElo forecast; BT's posterior path is unchanged.", "",
             "For each year, call the existing `fit_before_cutoff` once: re-tune ratings, fit calibration and select series noise "
             "using strictly pre-Swiss games. Reuse that frozen model for every scale and both checkpoints. "
             "Pre-knockout conditions on Swiss results and the actual bracket without rating updates. "
             "See `tournament_backtest.md` for reconstruction, cutoff and format details; the JSON includes the full fit audits.", "",
             f"Selection uses {report['selection_simulations']:,} simulations per year, scale and checkpoint. "
             "For held-out year Y, remove Y before selecting the scale with the lowest pooled RPS on the other two years, "
             "averaging pre-Swiss and pre-knockout equally. Ties favor the smaller scale. "
             "Freeze all selections, then score the held-out years, scale 1, and the all-year fit with "
             f"{report['reporting_simulations']:,} simulations. Uniform probabilities are exact. "
             "Identical runs are reused when the fitted noise is zero. "
             f"Seeds are `{report['seed']} + year * 10 + checkpoint_index` and shared across scales "
             "(base seed 2026 matches the original report). Selection draws are a prefix of the reporting draws; "
             "held-out outcomes never enter their fold's selection.", "",
             "RPS is normalized over the four boundaries of five ordered placements. Log-loss is the binary stage loss "
             "with natural logarithms and realized probabilities clipped below 1e-6. All scores include all 16 teams per year "
             "(48 pooled), including known eliminated teams before knockouts. Lower is better.", "",
             "## Leave-one-year-out results", "",
             "| Held-out year | Training years | Chosen scale | Pre-Swiss RPS | Pre-knockout RPS |",
             "|---|---|---:|---:|---:|"]
    for year in report["years"]:
        key = year if year in report["loyo_folds"] else str(year)
        fold = report["loyo_folds"][key]
        cps = report["tournaments"][key]["checkpoints"]
        lines.append(f"| {year} | {', '.join(map(str, fold['training_years']))} | {fold['selected_scale']:g} | "
                     f"{cps['pre_swiss']['loyo']['metrics']['rps']:.6f} | {cps['pre_knockout']['loyo']['metrics']['rps']:.6f} |")
    lines += ["", "| Checkpoint | Model | RPS | Champion log-loss | Reach-final log-loss |",
              "|---|---|---:|---:|---:|"]
    for cp in bt.CHECKPOINTS:
        for variant, label in (("loyo", "LOYO"), ("scale_1", "Scale 1"), ("uniform", "Uniform")):
            m = report["pooled"][cp][variant]
            lines.append(f"| {cp.replace('_', '-')} | {label} | {m['rps']:.6f} | "
                         f"{m['stages']['champion']['log_loss']:.6f} | {m['stages']['final']['log_loss']:.6f} |")
    lines += ["", "## Final fit and decision", "",
              "| Scale | All-year selection mean RPS (10,000 draws) |", "|---:|---:|"]
    for scale, objective in report["final_fit"]["training_mean_rps_by_scale"].items():
        lines.append(f"| {float(scale):g} | {objective:.6f} |")
    decision = report["decision"]
    lines += ["", f"The all-year fit selects **{report['final_fit']['selected_scale']:g}**. " +
              (f"LOYO RPS improves over scale 1 at both checkpoints, so **{decision['forecast_default']:g} becomes the RegionElo forecast default**."
               if decision["adopt_all_year_scale"] else
               "LOYO RPS does not improve over scale 1 at both checkpoints, so **the forecast default stays 1.0**."), "",
              "The all-year fit is a deployment candidate subject to the LOYO gate; its in-sample performance is not the LOYO estimate. "
              f"The JSON includes its {report['reporting_simulations']:,}-draw scores separately as `all_year_fit`. " +
              ("The Worlds 2026 forecast reports are regenerated using the adopted default."
               if decision["adopt_all_year_scale"] else
               "The Worlds 2026 title odds and existing forecast reports are unchanged because the default stays 1.0."), "",
              "## Caveats", "",
              "- Only three tournaments, with dependent team outcomes and T1 champion in all three. LOYO is retrospective cross-validation, "
              "not a chronological deployment backtest: earlier held-out years may select using later tournaments.",
              "- The coarse, prespecified grid and one parameter cannot establish broad calibration. An optimum at a grid edge does not justify extrapolating past that edge.",
              "- In 2023 the series fit chose `extra_sd = 0`; every multiplier gives exactly the same forecast. "
              "This parameter cannot create uncertainty from zero or change the team/league variance ratio.",
              "- Monte Carlo error affects selection and evaluation; shared seeds do not remove it. At 20,000 draws, "
              "one probability has at most about 0.35 percentage points standard error. No significance claim is made.",
              "- Existing Swiss draw approximations, no-rematch policy/fallback, frozen ratings, and retrospective source revisions remain. "
              "Stage log-loss can remain worse than uniform even if placement RPS improves.", "",
              f"One fit per year; total calibration runtime {report['elapsed_seconds'] / 60:.2f} minutes. "
              "A quick pre-run timing measured about 1.2s per rating pass and 0.07s/0.01s for 300 pre-Swiss/pre-knockout simulations, "
              "projecting a few minutes of compute, within the 30-minute budget.", "",
              "## Reproduce", "", "```powershell",
              f".venv/Scripts/python -m lolworlds.tournament_scale --snapshot {report['snapshot']}",
              ".venv/Scripts/python -m pytest -q tests -p no:cacheprovider", "```", ""]
    return "\n".join(lines)


def run_event_calibration(snap, *, events, selection_n=10000, report_n=20000,
                          seed=2026, grid=GRID, skip_unreconstructable=False, since=None,
                          validated_selection_cache=None):
    from . import backtest_events as be

    if selection_n < 10000 or report_n < 20000:
        raise ValueError("Use at least 10000 selection and 20000 reporting simulations")
    scales = sorted({validate_tournament_scale(s) for s in grid})
    if not scales or 1.0 not in scales:
        raise ValueError("The scale grid must include 1.0")
    start = time.perf_counter()
    g, events_list, skipped = be.load_events(snap, events, skip_unreconstructable=skip_unreconstructable, since=since)
    fitted, scores, tournaments = {}, {}, {}
    for event in events_list:
        print(f"{event.key}: RegionElo cached fit and scale grid", flush=True)
        history = g[g.year >= 2019].reset_index(drop=True) if since is not None and event.year >= 2023 else g
        model, fit, seconds, hit = be.cached_fit(history, event.cutoff)
        fitted[event.key] = event, model, fit
        tournaments[event.key] = {"reconstruction": event.report(),
            "fit": {**fit, "fit_seconds": seconds, "cache_hit": hit,
                    "field_ratings": {t.name: model.strength(t.team_id) for t in event.teams}},
            "checkpoints": {cp: {} for cp in be.CHECKPOINTS}}
        scores[event.key] = {}
        if validated_selection_cache is not None and event.key in validated_selection_cache:
            cached = validated_selection_cache[event.key]
            if set(cached) != set(scales) or any(set(row) != set(be.CHECKPOINTS) for row in cached.values()):
                raise ValueError("Invalid validated selection cache")
            scores[event.key] = cached
            continue
        zero_noise = {}
        for scale in scales:
            scores[event.key][scale] = {}
            for cp_index, cp in enumerate(be.CHECKPOINTS):
                if fit["extra_sd"] == 0 and cp in zero_noise:
                    probabilities = zero_noise[cp]
                else:
                    probabilities = be.simulate(event, model, fit, cp, n=selection_n,
                        seed=be.event_seed(event, seed, cp_index), scale=scale)
                    zero_noise[cp] = probabilities
                scores[event.key][scale][cp] = be.forecast_entry(event, probabilities)["metrics"]
        print(f"  fit {seconds:.1f}s, cache={hit}; selection complete", flush=True)
    folds = select_loeo(scores)
    final_scale, objectives = select_scale(scores, checkpoints=be.CHECKPOINTS)
    variants = ("loeo", "scale_1", "uniform", "all_event_fit")
    for key, (event, model, fit) in fitted.items():
        chosen = {"loeo": folds[key]["selected_scale"], "scale_1": 1., "uniform": None,
                  "all_event_fit": final_scale}
        print(f"{key}: reporting held-out scale {chosen['loeo']:g}; all-event scale {final_scale:g}", flush=True)
        for cp_index, cp in enumerate(be.CHECKPOINTS):
            cache = {}
            for variant, scale in chosen.items():
                cache_key = None if scale is None else 1. if fit["extra_sd"] == 0 else scale
                if cache_key not in cache:
                    cache[cache_key] = be.simulate(event, None if scale is None else model, fit, cp,
                        n=report_n, seed=be.event_seed(event, seed, cp_index), scale=scale or 1.)
                tournaments[key]["checkpoints"][cp][variant] = {
                    "tournament_scale": scale, **be.forecast_entry(event, cache[cache_key])}
    pooled = be.pooled_scores(tournaments, variants)
    passes = {cp: pooled["all"][cp]["loeo"]["rps"] < pooled["all"][cp]["scale_1"]["rps"]
              for cp in be.CHECKPOINTS}
    adopt = final_scale != 1. and all(passes.values())
    return {**({"since": since} if since is not None else {}),
            "schema_version": 2, "snapshot": snap.name, "events": list(be.parse_events(events)),
            "skipped": skipped, "grid": scales, "selection_simulations": selection_n,
            "reporting_simulations": report_n, "seed": seed, "selection_scores": scores,
            "loeo_folds": folds, "tournaments": tournaments, "pooled": pooled,
            "final_fit": {"training_events": sorted(scores), "selected_scale": final_scale,
                          "training_mean_rps_by_scale": objectives},
            "decision": {"loeo_beats_scale_1_by_checkpoint": passes,
                         "adopt_all_event_scale": adopt, "forecast_default": final_scale if adopt else 1.},
            "elapsed_seconds": time.perf_counter()-start}


def event_markdown_report(report):
    from . import backtest_events as be
    lines = ["# Tournament uncertainty: leave one international event out", "",
             f"Offline snapshot `{report['snapshot']}`; grid " + ", ".join(f"{s:g}" for s in report['grid']) + ".", "",
             "Each fold removes the entire held-out event (all teams, both checkpoints), then selects the smallest multiplier "
             "minimizing team-weighted pooled RPS averaged equally across checkpoints. Ratings, calibration and series noise "
             "are re-fitted strictly before the event's first series, using the existing cutoff pipeline. One content-addressed "
             "fit per event and model variant is reused across checkpoints, both reports and all grid values. "
             f"Selection uses {report['selection_simulations']:,} draws; all choices are frozen before "
             f"{report['reporting_simulations']:,}-draw reporting runs. Shared seeds are as in tournament_events.md. "
             "Selection simulations and reporting simulations share seeds; held-out results never enter that fold's selection. "
             "This is retrospective cross-validation: training folds may include chronologically later events, "
             "whose cutoff-fitted ratings can include earlier held-out games as history; it is not a chronological deployment test.", "",
             "Stages and normalized RPS match tournament_events.md. First Stand has coincident main/top-four thresholds. "
             "Uniform uses exact equal-skill probabilities with identical format slots. Outcomes within tournaments are dependent; "
             "Monte Carlo error remains, and this is not evidence of statistical significance.", "",
             "## Event folds", "",
             "| Held-out event | Chosen scale | Pre-event RPS | Pre-knockout RPS |",
             "|---|---:|---:|---:|"]
    for key, fold in report["loeo_folds"].items():
        cps = report["tournaments"][key]["checkpoints"]
        lines.append(f"| {key} | {fold['selected_scale']:g} | {cps['pre_event']['loeo']['metrics']['rps']:.6f} | "
                     f"{cps['pre_knockout']['loeo']['metrics']['rps']:.6f} |")
    lines += ["", "## Pooled held-out scores", ""]
    lines += be.metric_table(report["pooled"], ("loeo", "scale_1", "uniform"))
    lines += ["", "## All-event selection", "", "| Scale | Selection mean RPS |", "|---:|---:|"]
    for scale, score in report["final_fit"]["training_mean_rps_by_scale"].items():
        lines.append(f"| {float(scale):g} | {score:.6f} |")
    decision = report["decision"]
    lines += ["", f"All-event selected scale: **{report['final_fit']['selected_scale']:g}**. " +
              (f"Pooled held-out RPS improves at both checkpoints; adopt **{decision['forecast_default']:g}**."
               if decision["adopt_all_event_scale"] else
               "The pooled held-out RPS gate does not support a non-1 scale at both checkpoints; **forecast default remains 1.0**."), "",
              "The all-event fit is a deployment candidate; its in-sample scores are kept separately in JSON. "
              "The gate uses all-event held-out results, with Worlds-only and non-Worlds pools shown separately above.", "",
              "Skipped events: " + ("; ".join(f"{s['event']}: {s['reason']}" for s in report["skipped"]) if report["skipped"] else "none."), "",
              "See tournament_events.md for every reconstructed format and the full cutoff audit. "
              "See JSON for each fold's training event list, per-event stage scores, grid losses, fitted parameters and training-ID hashes.", "",
              f"Calibration runtime (using shared fit cache): {report['elapsed_seconds']/60:.2f} minutes.", "",
              "## Reproduce", "", "```powershell",
              f".venv/Scripts/python -m lolworlds.tournament_scale --snapshot {report['snapshot']} --events worlds,msi,first_stand,ewc" +
              (" --skip-unreconstructable" if report["skipped"] else ""), "```", ""]
    rendered = "\n".join(lines)
    if report.get("since") is not None:
        rendered = rendered.replace("tournament_events.md", "tournament_events_all.md")
        rendered = rendered.replace("--events worlds,msi,first_stand,ewc", f"--events worlds,msi,first_stand,ewc --since {report['since']}")
    return rendered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", default="2026-10-29")
    parser.add_argument("--events", default="worlds")
    parser.add_argument("--since", type=int, default=None)
    parser.add_argument("--skip-unreconstructable", action="store_true")
    args = parser.parse_args()
    report = run_calibration(data.RAW / args.snapshot, events=args.events,
                             skip_unreconstructable=args.skip_unreconstructable, since=args.since)
    out = data.ROOT / "reports"
    out.mkdir(exist_ok=True)
    name = "tournament_scale_events" if report.get("schema_version") == 2 else "tournament_scale"
    if args.since is not None:
        name = "tournament_scale_all"
    (out / f"{name}.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out / f"{name}.md").write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps({"folds": report.get("loeo_folds", report.get("loyo_folds")), "decision": report["decision"],
                      "pooled": report["pooled"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
