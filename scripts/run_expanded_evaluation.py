"""Offline orchestration: share reconstruction and verified historical fit caches.

Run with .venv/Scripts/python -u -X utf8 scripts/run_expanded_evaluation.py.
The two public CLIs reproduce the same reports without this optional runner.
"""
from __future__ import annotations

import hashlib
import json
import pickle

import pandas as pd
import numpy as np

from lolworlds import backtest_events as be, backtest_tournament as bt, data, tournament_scale as ts
from lolworlds.ratings import Params, RegionElo


def seed_verified_fits(snap, g):
    """Reuse committed validation fits only for identical canonical game values."""
    source = json.loads((data.ROOT/"reports/tournament_events.json").read_text(encoding="utf-8"))
    previous = data.RAW/source["snapshot"]
    old_g = data.games(previous)
    current = g[g.year >= 2019].reset_index(drop=True)
    for key, entry in source["tournaments"].items():
        for variant, saved in entry["fits"].items():
            cutoff = pd.Timestamp(saved["cutoff_utc_exclusive"])
            path = be._fit_cache_path(current, cutoff, variant == "plain_elo")
            if path.exists():
                continue
            h, old_h = bt.before_cutoff(current, cutoff), bt.before_cutoff(old_g, cutoff)
            pd.testing.assert_frame_equal(h, old_h, check_dtype=False)
            ids = hashlib.sha256("\n".join(h.game_id.astype(str)).encode()).hexdigest()
            if ids != saved["training_game_ids_sha256"]:
                raise ValueError(f"{key}: existing fit's training IDs differ")
            model = RegionElo(Params(**saved["params"]))
            model.run(h)
            model.calib = tuple(saved["calibration"][k] for k in ("a", "b"))
            audit = {k: v for k, v in saved.items() if k not in ("fit_seconds", "cache_hit", "field_ratings")}
            path.write_bytes(pickle.dumps((model, audit, saved["fit_seconds"])))
            print(f"{key}: verified {variant} historical fit cache", flush=True)


def main():
    snap = data.latest_snapshot()
    g, events, skipped = be.load_events(snap, be.EVENTS, since=2017, skip_unreconstructable=True)
    seed_verified_fits(snap, g)
    # Existing current-event simulations have identical fitted inputs and
    # seeds. Reuse them, with fresh simulation for every new event or scale.
    previous = json.loads((data.ROOT/"reports/tournament_events.json").read_text(encoding="utf-8"))
    previous_scale = json.loads((data.ROOT/"reports/tournament_scale_events.json").read_text(encoding="utf-8"))
    assert previous_scale["seed"] == 2026 and previous_scale["selection_simulations"] == 10000
    assert previous_scale["reporting_simulations"] == 20000
    original_simulate = be.simulate
    def simulate(event, model, fit, cp, *, n=20000, seed=2026, scale=1.):
        cached = None
        if n == 20000 and event.key in previous["tournaments"]:
            if scale == 1.:
                variant = "uniform" if model is None else "plain_elo" if model.params.k_league == 0 else "region_elo"
                cached = previous["tournaments"][event.key]["checkpoints"][cp][variant]
            elif model is not None and model.params.k_league != 0:
                for row in previous_scale["tournaments"][event.key]["checkpoints"][cp].values():
                    if row["tournament_scale"] == scale:
                        cached = row
                        break
        if cached is not None:
            by_name = {t["name"]: t for t in cached["teams"]}
            return np.array([[by_name[t.name]["stage_probabilities"][s] for s in be.STAGES] for t in event.teams])
        return original_simulate(event, model, fit, cp, n=n, seed=seed, scale=scale)
    be.simulate = simulate
    # Share exactly the same audited reconstruction between scoring and LOEO.
    be.load_events = lambda *args, **kwargs: (g, events, skipped)
    report = be.run_backtest(snap, events=be.EVENTS, since=2017, skip_unreconstructable=True)
    out = data.ROOT/"reports"
    (out/"tournament_events_all.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out/"tournament_events_all.md").write_text(be.markdown_report(report), encoding="utf-8")
    cached_scores = {key: {float(s): row for s, row in scores.items()}
                     for key, scores in previous_scale["selection_scores"].items()}
    scale = ts.run_event_calibration(snap, events=be.EVENTS, since=2017, skip_unreconstructable=True,
                                     validated_selection_cache=cached_scores)
    (out/"tournament_scale_all.json").write_text(json.dumps(scale, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out/"tournament_scale_all.md").write_text(ts.markdown_report(scale), encoding="utf-8")
    report["scale_selection"] = {k: scale[k] for k in ("grid", "loeo_folds", "pooled", "final_fit", "decision")}
    (out/"tournament_events_all.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out/"tournament_events_all.md").write_text(be.markdown_report(report)+"\n"+ts.markdown_report(scale), encoding="utf-8")
    print("Expanded tournament and scale reports complete", flush=True)


if __name__ == "__main__":
    main()
