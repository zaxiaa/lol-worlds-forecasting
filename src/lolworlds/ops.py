"""Routine operations: the refresh pipeline and before/after metric comparison.

    lolworlds refresh                      # fetch -> backtest -> forecast -> draft-train -> ingame-train
    lolworlds refresh --no-fetch --with backtest-tournament
    lolworlds compare [--ref HEAD]         # key metrics now vs a git ref

Each step's wall time is recorded in data/refresh_timings.json and shown as
the estimate before the next run, so slow steps are visible before they start.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from .data import ROOT

# deploy steps keep the served (all-data, frozen-settings) models in step with the protocol ones
DEFAULT_STEPS = ["fetch", "backtest", "forecast", "draft-train", "draft-train --deploy",
                 "ingame-train", "ingame-train --deploy"]
OPTIONAL_STEPS = ["backtest-tournament", "pool-depth", "backtest-bt"]  # minutes to hours
TIMINGS = ROOT / "data" / "refresh_timings.json"

# (report, path inside the json, label, lower_is_better)
METRICS = [
    ("backtest_{snap}.json", "test_games_intl.region_elo_calibrated", "intl games log-loss", True),
    ("backtest_{snap}.json", "test_series_intl.with_extra_noise", "intl series log-loss", True),
    ("draft_models_{snap}.json", "pick.model_test.all.top5", "draft next-action top-5", False),
    ("draft_models_{snap}.json", "pick.model_test.all.logloss", "draft next-action log-loss", True),
    ("draft_models_{snap}.json", "value.draft+elo.logloss", "draft value log-loss", True),
    ("draft_models_{snap}.json", "value.elo_only.logloss", "ratings-only value log-loss", True),
    ("ingame_{snap}.json", "by_minute.(10, 15].logloss", "in-game @15 log-loss", True),
    ("tournament_backtest.json", "pooled.pre_swiss.region_elo.rps", "Worlds backtest RPS pre-Swiss", True),
    ("tournament_backtest.json", "pooled.pre_knockout.region_elo.rps", "Worlds backtest RPS pre-KO", True),
]


def _get(d, dotted):
    # keys may themselves contain dots/commas, e.g. "(10, 15]": match greedily
    parts = dotted.split(".")
    while parts:
        for n in range(len(parts), 0, -1):
            key = ".".join(parts[:n])
            if isinstance(d, dict) and key in d:
                d, parts = d[key], parts[n:]
                break
        else:
            return None
    return d


def _git_show(ref: str, rel: str):
    r = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8")
    return r.stdout if r.returncode == 0 else None


def _ref_report(ref: str, template: str, snap: str) -> str:
    """Same-named report at `ref`, else the one from the latest earlier snapshot."""
    rel = f"reports/{template.format(snap=snap)}"
    if "{snap}" not in template or _git_show(ref, rel) is not None:
        return rel
    r = subprocess.run(["git", "ls-tree", "--name-only", ref, "reports/"], cwd=ROOT,
                       capture_output=True, text=True)
    pre, post = template.split("{snap}")
    older = sorted(f for f in r.stdout.split()
                   if f.startswith("reports/" + pre) and f.endswith(post)
                   and f[len("reports/" + pre):-len(post) or None] < snap)
    return older[-1] if older else rel


def _snapshot() -> str:
    from .data import latest_snapshot
    return latest_snapshot().name


def compare(ref: str = "HEAD") -> list[tuple]:
    snap = _snapshot()
    rows = []
    for rep, path, label, lower in METRICS:
        rel = f"reports/{rep.format(snap=snap)}"
        now_f = ROOT / rel
        now = _get(json.loads(now_f.read_text(encoding="utf-8")), path) if now_f.exists() else None
        old_txt = _git_show(ref, _ref_report(ref, rep, snap))
        old = _get(json.loads(old_txt), path) if old_txt else None
        rows.append((label, old, now, lower))
    print(f"{'metric':34s} {ref:>10s} {'now':>10s}  change")
    for label, old, now, lower in rows:
        fmt = lambda v: f"{v:10.4f}" if isinstance(v, (int, float)) else f"{'-':>10s}"
        if isinstance(old, (int, float)) and isinstance(now, (int, float)) and old != now:
            better = (now < old) == lower
            tag = f"{now - old:+.4f} {'better' if better else 'WORSE'}"
        else:
            tag = ""
        print(f"{label:34s} {fmt(old)} {fmt(now)}  {tag}")
    _compare_forecast(ref, snap)
    return rows


def _compare_forecast(ref, snap):
    import io

    import pandas as pd
    rel = f"reports/worlds2026_forecast_{snap}.csv"
    old_txt, now_f = _git_show(ref, _ref_report(ref, "worlds2026_forecast_{snap}.csv", snap)), ROOT / rel
    if not old_txt or not now_f.exists():
        return
    old = pd.read_csv(io.StringIO(old_txt), index_col=0)
    now = pd.read_csv(now_f, index_col=0)
    d = pd.DataFrame({"champion_" + ref: old.champion, "champion_now": now.champion,
                      "knockouts_now": now.knockouts}).sort_values("champion_now", ascending=False)
    d = d[(d.champion_now > 0.005) | (d["champion_" + ref] > 0.005)]
    print("\nWorlds 2026 title odds")
    print((d * 100).round(1).to_string())


def refresh(steps: list[str], fetch: bool = True, force: bool = False) -> None:
    timings = json.loads(TIMINGS.read_text()) if TIMINGS.exists() else {}
    steps = [s for s in steps if fetch or s != "fetch"]
    est = sum(timings.get(s, 0) for s in steps)
    unknown = [s for s in steps if s not in timings]
    print(f"refresh: {' -> '.join(steps)}")
    print(f"  estimated {est / 60:.0f} min" + (f" + unknown for {', '.join(unknown)}" if unknown else ""))
    before = _snapshot() if (ROOT / "data" / "raw").exists() else None
    for s in steps:
        unchanged = (s != "fetch" and steps[0] == "fetch" and not force and _snapshot() == before
                     and (ROOT / "reports" / f"backtest_{before}.json").exists())
        if unchanged:
            print(f"\nno new data since snapshot {before}: skipping retraining (use --force to rerun)")
            return
        eta = f"~{timings[s] / 60:.1f} min" if s in timings else "first run"
        print(f"\n== {s} ({eta})", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "lolworlds.cli", *s.split()], cwd=ROOT)
        timings[s] = round(time.time() - t0, 1)
        TIMINGS.parent.mkdir(parents=True, exist_ok=True)
        TIMINGS.write_text(json.dumps(timings, indent=1))
        if r.returncode:
            sys.exit(f"step {s} failed (exit {r.returncode}); later steps skipped")
        print(f"   {s}: {timings[s] / 60:.1f} min")
    print()
    compare("HEAD")
