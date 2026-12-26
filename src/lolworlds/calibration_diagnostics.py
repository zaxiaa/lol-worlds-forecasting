"""Read-only recovery of the original market-covered calibration diagnostic.

No price histories or individual market probabilities are written to reports.
This is a diagnostic of an already identified cohort, never an adoption gate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import data
from .calibration import (bootstrap_weights, calibration_diagnostic, default_hashes,
                          reliability, write_report)
from .markets import PRE_START, polymarket_fixtures
from .odds import match_fixtures, model_test_items, series_table
from .ratings import log_loss


def recover(odds_dir, *, snapshot="2026-10-30T0939", draws=2000):
    odds_dir = Path(odds_dir)
    events_path = odds_dir / "polymarket/events.json"
    # Pure parsers and read-only file access: don't invoke the market fetcher,
    # report writer, or directory-creation helpers in the production benchmark.
    fixtures = polymarket_fixtures(json.loads(events_path.read_text(encoding="utf-8")))
    items = model_test_items(data.RAW/snapshot)
    series, _ = series_table(items["games_all"])
    matches = match_fixtures(fixtures.dropna(subset=["start_time"]), series)
    matched = matches[matches.status == "matched"].merge(fixtures, on="fixture_id")
    starts = series.set_index("sid")
    probabilities = {}
    for row in matched.itertuples():
        start = starts.at[row.sid, "start"]
        path = odds_dir/"polymarket/prices"/f"{row.token1}.json"
        if not path.exists():
            continue
        cutoff = (start-PRE_START).tz_localize("UTC").timestamp()
        points = [p for p in json.loads(path.read_text(encoding="utf-8")) if p["t"] < cutoff]
        if points:
            p = float(np.clip(max(points, key=lambda p: p["t"])["p"], .01, .99))
            probabilities[row.sid] = 1-p if row.reversed else p
    st = items["series"].merge(series[["sid", "team_a", "team_b", "start"]],
                                on=["team_a", "team_b", "start"], how="left")
    st["p_market"] = st.sid.map(probabilities)
    covered = st[st.p_market.notna()].copy()
    covered["id"] = [f"{s.team_a}|{s.team_b}|{s.start.isoformat()}" for s in covered.itertuples()]
    item = dict(y=covered.y.tolist(), p=covered.p_model.tolist(), cluster=covered.sid.tolist(),
                year=covered.start.dt.year.tolist())
    weights = bootstrap_weights(item, draws)
    metrics = {}
    for name, column in (("original_fixed_model_80", "p_model"), ("polymarket_80", "p_market")):
        p = covered[column].to_numpy()
        metrics[name] = {"n": len(covered), "log_loss": log_loss(covered.y.to_numpy(), p),
                         "calibration": calibration_diagnostic({**item, "p": p.tolist()}, weights),
                         "reliability": reliability(p, covered.y.to_numpy()),
                         "favourite_reliability": reliability(np.maximum(p, 1-p), np.where(p >= .5, covered.y, 1-covered.y))}
    reference = json.loads((data.ROOT/"reports/odds_benchmark_polymarket.json").read_text())
    expected = reference["series_intl_test"]
    if snapshot == reference["snapshot"]:
        assert len(covered) == expected["n_covered"], "Recovered a different coverage sample"
        assert abs(metrics["original_fixed_model_80"]["log_loss"]-expected["metrics"]["model"]["log_loss"]) < 1e-10
        assert abs(metrics["polymarket_80"]["log_loss"]-expected["metrics"]["market"]["log_loss"]) < 1e-10
    return metrics, covered.id.tolist()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--odds-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    start = perf_counter()
    before = default_hashes()
    report = json.loads((data.ROOT/"reports/calibration.json").read_text(encoding="utf-8"))
    metrics, covered_ids = recover(args.odds_dir, draws=args.bootstrap)
    # Report the rolling-model slope on exactly the same covered IDs as well;
    # these probabilities differ from the benchmark's fixed 2022-24 fit.
    for name in ("baseline", "series_slope", "extra_sd", "league_shrink", "recency"):
        source = report["predictions"][name]["series"]
        selected = np.isin(source["ids"], covered_ids)
        item = {k: np.asarray(v)[selected].tolist() for k, v in source.items()}
        metrics["rolling_"+name+"_covered"] = {
            "n": len(item["y"]), "log_loss": log_loss(np.asarray(item["y"]), np.asarray(item["p"])),
            "calibration": calibration_diagnostic(item, bootstrap_weights(item, args.bootstrap)),
            "reliability": reliability(item["p"], item["y"])}
    fixed = metrics["original_fixed_model_80"]["calibration"]
    low, high = fixed["slope_ci95"]
    description = ("Recovered exactly the original 80 Polymarket-covered series, using the original "
                   "2026-10-30T0939 snapshot and the existing benchmark matching/quote cutoff. "
                   "Model and market log-loss reproduce the committed benchmark to 1e-10. "
                   f"The model slope is {fixed['slope']:.3f}, 95% year-stratified series-bootstrap CI "
                   f"[{low:.3f}, {high:.3f}]. "
                   + ("A slope of 1 lies inside this interval: the apparent overconfidence can be sampling noise. "
                      if low <= 1 <= high else "A slope of 1 is outside this conditional interval. ")
                   + "This does not establish persistent miscalibration, nor prove calibration: the cohort was "
                   "selected after noticing the pattern, repeated teams/events remain dependent, and fitting "
                   "uncertainty is omitted. The original benchmark fits 2022-24 once; the rolling probabilities "
                   "fit anew before each year, so their slopes should not be conflated. These subset diagnostics "
                   "are descriptive and do not change adoption.")
    report["small_sample"] = {"description": description, "snapshot": "2026-10-30T0939",
                              "n_recovered": len(covered_ids), "draws": args.bootstrap, "metrics": metrics,
                              "reproduction": ".venv/Scripts/python -m lolworlds.calibration_diagnostics --odds-dir <cached-data/odds>"}
    report["elapsed_seconds"] += perf_counter()-start
    assert before == default_hashes()
    report["default_hashes_after"] = default_hashes()
    write_report(report)
    print(json.dumps(report["small_sample"], indent=2))


if __name__ == "__main__":
    main()
