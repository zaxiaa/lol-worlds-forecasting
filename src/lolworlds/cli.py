"""lolworlds fetch | backtest | forecast"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data
from .ratings import Params, RegionElo, log_loss, tune
from .series import p_series
from .tournament import SeriesResult, Simulator, Team, validate_tournament_scale

ROOT = data.ROOT
LN10_400 = np.log(10) / 400


def _snap(args) -> Path:
    """--snapshot NAME if given, else the newest snapshot."""
    return data.RAW / args.snapshot if getattr(args, "snapshot", None) else data.latest_snapshot()


def cmd_fetch(args):
    snap = data.fetch(args.snapshot)
    print(f"snapshot: {snap}")


def _split(g):
    intl = g.cross_league.values
    yr = g.year.values
    return intl, np.isin(yr, [2022, 2023, 2024]), yr >= 2025


def _intl_series(g, p_raw, side):
    """International Bo3/Bo5 series with the pre-series neutral rating gap (in logit units)."""
    g = g.assign(p_raw=p_raw)
    s = data.series_from_games(g[g.cross_league])
    first = (g[g.cross_league].sort_values(["date", "game_number"] if "game_number" in g else ["date"],
                                           kind="mergesort")
             .assign(pair=lambda d: [frozenset(x) for x in zip(d.team_id_b, d.team_id_r)]))
    s["pair"] = [frozenset(x) for x in zip(s.team_a, s.team_b)]
    s = pd.merge_asof(s.sort_values("start"), first[["date", "pair", "p_raw", "team_id_b"]]
                      .rename(columns={"date": "start"}).sort_values("start"),
                      on="start", by="pair", direction="forward")
    z_blue = np.log(s.p_raw / (1 - s.p_raw)) - side * LN10_400
    s["d"] = np.where(s.team_id_b == s.team_a, z_blue, -z_blue)  # team_a minus team_b
    s["best_of"] = np.where(np.maximum(s.a_wins, s.b_wins) == 3, 5,
                            np.where(np.maximum(s.a_wins, s.b_wins) == 2, 3, 1))
    s["y"] = (s.a_wins > s.b_wins).astype(int)
    return s[s.best_of > 1]


def _series_prob(model: RegionElo, d, best_of, extra_sd, draws=4000, seed=0):
    """P(team_a wins series) integrating over extra Gaussian rating noise (rating points)."""
    a, b = model.calib
    k = model.params.side * LN10_400
    eps = np.random.default_rng(seed).normal(0, extra_sd * LN10_400, draws)
    z = np.asarray(d)[:, None] + eps[None, :]
    sig = lambda x: 1 / (1 + np.exp(-(a + b * x)))
    pg = 0.5 * (sig(z + k) + 1 - sig(-z + k))
    best_of = np.asarray(best_of)
    out = np.empty(len(best_of))
    for bo in np.unique(best_of):
        m = best_of == bo
        out[m] = p_series(pg[m], int(bo)).mean(axis=1)
    return out


def _reliability(p, y, bins=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [{"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int((idx == b).sum()),
             "pred": float(p[idx == b].mean()) if (idx == b).any() else None,
             "actual": float(y[idx == b].mean()) if (idx == b).any() else None} for b in range(bins)]


def fit_model(snap: Path, verbose=True, retune=True, *, params: Params | None = None,
              tuning_grid: dict | None = None):
    """Fit the default model, or explicitly opt into supplied Params/a tuning grid."""
    if params is not None and tuning_grid is not None:
        raise ValueError("supply params or tuning_grid, not both")
    cached = ROOT / "reports" / f"backtest_{snap.name}.json"
    grid = None
    if params is None and tuning_grid is None and not retune and cached.exists():
        params, grid = Params(**json.loads(cached.read_text())["params"]), None
    needs_lineups = bool(params and (params.player_share or params.roster_shrink))
    if tuning_grid:
        needs_lineups |= any(v > 0 for name in ("player_share", "roster_shrink")
                             for v in tuning_grid.get(name, []))
    g = data.games(snap, lineups=True) if needs_lineups else data.games(snap)
    intl, val, test = _split(g)
    if params is None:
        params, grid = tune(g, intl & val, grid=tuning_grid)
    model = RegionElo(params)
    p_raw = model.run(g)
    # calibrate on validation-era international games only
    model.fit_calibration(p_raw[intl & val], g.y.values[intl & val])
    a, b = model.calib
    p_cal = 1 / (1 + np.exp(-(a + b * np.log(p_raw / (1 - p_raw)))))
    plain_p = RegionElo(Params(**{**vars(params), "k_league": 0.0})).run(g)

    ser = _intl_series(g, p_raw, params.side)
    sv, st = ser[ser.start.dt.year.between(2022, 2024)], ser[ser.start.dt.year >= 2025]
    sds = [0, 50, 100, 150, 200, 250, 300]
    ll = {sd: log_loss(sv.y.values, _series_prob(model, sv.d.values, sv.best_of.values, sd)) for sd in sds}
    extra_sd = min(ll, key=ll.get)

    rep = {
        "params": vars(params), "calibration": {"a": a, "b": b}, "extra_sd": extra_sd,
        "snapshot": snap.name, "n_games": len(g),
        "test_games_intl": {
            "n": int((intl & test).sum()),
            "const_0.5": log_loss(g.y.values[intl & test], np.full((intl & test).sum(), .5)),
            "plain_elo": log_loss(g.y.values[intl & test], plain_p[intl & test]),
            "region_elo": log_loss(g.y.values[intl & test], p_raw[intl & test]),
            "region_elo_calibrated": log_loss(g.y.values[intl & test], p_cal[intl & test]),
            "accuracy_calibrated": float(((p_cal[intl & test] > .5) == g.y.values[intl & test]).mean()),
        },
        "test_games_all": {
            "n": int(test.sum()),
            "plain_elo": log_loss(g.y.values[test], plain_p[test]),
            "region_elo": log_loss(g.y.values[test], p_raw[test]),
        },
        "series_val_logloss_by_extra_sd": {str(k): v for k, v in ll.items()},
        "test_series_intl": {
            "n": len(st),
            "no_extra_noise": log_loss(st.y.values, _series_prob(model, st.d.values, st.best_of.values, 0)),
            "with_extra_noise": log_loss(st.y.values, _series_prob(model, st.d.values, st.best_of.values, extra_sd)),
        },
        "league_ratings": {k: round(v, 1) for k, v in sorted(model.league.items(), key=lambda kv: -kv[1])[:12]},
        # for reliability diagrams: predicted vs observed win rate in 10 equal-width bins
        "reliability": {
            "games_intl": _reliability(p_cal[intl & test], g.y.values[intl & test]),
            "series_intl": _reliability(_series_prob(model, st.d.values, st.best_of.values, extra_sd), st.y.values),
        },
    }
    if verbose:
        print(json.dumps(rep, indent=2, default=float))
    return model, g, rep, grid


def cmd_backtest(args):
    snap = _snap(args)
    model, g, rep, grid = fit_model(snap)
    out = ROOT / "reports" / f"backtest_{snap.name}.json"
    out.write_text(json.dumps(rep, indent=2, default=float))
    grid.head(15).to_csv(ROOT / "reports" / f"tuning_{snap.name}.csv", index=False)
    print(f"wrote {out.relative_to(ROOT)}")


def cmd_backtest_tournament(args):
    from .backtest_tournament import markdown_report, run_backtest
    snap = _snap(args)
    from .backtest_events import parse_events
    events = parse_events(getattr(args, "events", "worlds"))
    report = run_backtest(snap, n=args.n, seed=args.seed, events=events,
                          since=getattr(args, "since", None),
                          skip_unreconstructable=getattr(args, "skip_unreconstructable", False))
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    name = "tournament_backtest" if events == ("worlds",) else "tournament_events"
    if getattr(args, "since", None) is not None:
        name = "tournament_events_all"
    (out / f"{name}.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out / f"{name}.md").write_text(markdown_report(report), encoding="utf-8")
    print(f"wrote reports/{name}.json and reports/{name}.md")


def cmd_backtest_rolling(args):
    from .backtest_rolling import run_backtest, write_report
    report = run_backtest(_snap(args), years=range(args.since, args.until+1), draws=args.bootstrap)
    write_report(report, ROOT / "reports")
    print("wrote reports/rolling_eval.md and reports/rolling_eval.json")


def cmd_backtest_bt(args):
    from .backtest_bt import fit_bt_model, write_report
    snap = _snap(args)
    _, _, rep, grid = fit_bt_model(snap)
    out = ROOT / "reports" / f"backtest_bt_{snap.name}.json"
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    grid.to_csv(ROOT / "reports" / f"tuning_bt_{snap.name}.csv", index=False)
    write_report(rep, ROOT / "reports" / "ratings_bt.md")
    print(f"wrote {out.relative_to(ROOT)} and reports/ratings_bt.md")


def cmd_backtest_mov(args):
    from .backtest_mov import run_experiment, write_report

    snap = _snap(args)
    frozen_path = ROOT / args.frozen
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    report = run_experiment(snap, frozen_path=frozen_path, tune_only=args.tune_only,
                            draws=args.bootstrap)
    if args.tune_only:
        print(f"froze validation choices in {frozen_path}")
    else:
        write_report(report, ROOT / "reports")
        print("wrote reports/ratings_mov.json and reports/ratings_mov.md")


def cmd_forecast(args):
    from . import forecast
    state = forecast.prepare(_snap(args), args.config, use_feed=not getattr(args, "no_feed", False),
                             model=getattr(args, "model", "elo"),
                             tournament_scale=getattr(args, "tournament_scale", None))
    if state.feed_error:
        print(f"lolesports schedule unavailable ({state.feed_error}); using ChainCC results only")
    res = forecast.simulate(state, n=args.n, seed=args.seed)
    csv, md = forecast.write(state, res, args.n)
    pct = res.copy()
    for c in ("knockouts", "semis", "final", "champion", "swiss_3-0"):
        pct[c] = (pct[c] * 100).map(lambda v: f"{v:.1f}%")
    print(pct.to_string())
    print(f"\nwrote {csv.relative_to(ROOT)} and {md.relative_to(ROOT)}")


def cmd_pro_frames(args):
    from . import livestats
    if args.list_leagues:
        for l in sorted(livestats.leagues(), key=lambda l: (l.get("region", ""), l["slug"])):
            print(f'{l["slug"]:28s} {l.get("name", "")}  [{l.get("region", "")}]')
        return
    livestats.collect(args.leagues, args.since, args.workers)


def cmd_soloq_frames(args):
    from . import soloq
    soloq.collect(args.platform, args.players, args.per_player)


def cmd_draft_train(args):
    from .draft.train import train_all
    snap = _snap(args)
    kwargs = {"strategy_cache": True} if getattr(args, "strategy_cache", False) else {}
    report, out = train_all(snap, deploy=getattr(args, "deploy", False), **kwargs)
    print(json.dumps(report, indent=1, default=float)[:4000])
    print(f"wrote {out.relative_to(ROOT)} and data/models/")


def cmd_pool_depth(args):
    from .draft.pool_depth import run_analysis
    snap = _snap(args)
    run_analysis(snap, n_bootstrap=args.bootstrap, seed=args.seed)


def cmd_draft_early(args):
    from .draft.early import run_analysis
    snap = _snap(args)
    run_analysis(snap, n_bootstrap=args.bootstrap, seed=args.seed)


def cmd_region_styles(args):
    from .region_styles import run_analysis
    snap = _snap(args)
    run_analysis(snap, n_bootstrap=args.bootstrap, n_permutations=args.permutations, seed=args.seed)


def cmd_ingame_train(args):
    from . import ingame
    from .draft.value import elo_by_game
    snap = _snap(args)
    if not any((ingame.FRAMES / "pro").glob("*.parquet")):
        # fresh clones have no per-minute frames; the committed serving model keeps working
        print("No per-minute pro frames in data/frames/pro: skipping in-game retraining.\n"
              "The committed model (reports/models/ingame_wp.json) is still used by the apps.\n"
              "To retrain: uv run lolworlds pro-frames --since 2025-01-01   (unofficial lolesports feed, hours)")
        return
    elo, _ = elo_by_game(snap)
    res = ingame.train(snap, elo, variant=args.variant, deploy=getattr(args, "deploy", False))
    if getattr(args, "deploy", False):
        print(json.dumps(res, indent=1))
        return
    print(f"Default: {res['default_variant']}; validation winner: {res['validation_winner']}")
    for name, report in res["variants"].items():
        print(f"{name}: {json.dumps(report['by_minute'], indent=1)}")


def cmd_predict(args):
    """Series and game odds for any two teams from the current ratings (fuzzy team names)."""
    from .odds import same_team
    from .series import p_series_state
    model, g, rep, _ = fit_model(_snap(args), verbose=False, retune=False)
    names = data.team_names(g)
    recent = g.groupby("team_id_b").date.max().combine(g.groupby("team_id_r").date.max(), max, fill_value=pd.NaT)

    def find(query):
        exact = [t for t, n in names.items() if str(n).casefold() == query.casefold()]
        hits = exact or [t for t, n in names.items() if same_team(n, query)]
        if not hits:
            raise SystemExit(f"no team matches {query!r}")
        return max(hits, key=lambda t: recent.get(t, pd.Timestamp.min))  # most recently active

    a, b = find(args.team_a), find(args.team_b)
    wa, wb = (int(x) for x in args.score.split("-"))
    d = (model.strength(a) - model.strength(b)) * LN10_400
    calib_a, calib_b = model.calib
    k = model.params.side * LN10_400
    sig = lambda x: 1 / (1 + np.exp(-(calib_a + calib_b * x)))
    p_blue, p_red = float(sig(d + k)), float(1 - sig(-d + k))
    p_game = (p_blue + p_red) / 2
    p_ser = float(_series_prob(model, np.array([d]), np.array([args.bo]), rep["extra_sd"])[0]) if (wa, wb) == (0, 0)         else p_series_state(p_game, wa, wb, args.bo)
    na, nb = names[a], names[b]
    print(f"{na} vs {nb} (ratings {model.strength(a):.0f} vs {model.strength(b):.0f}, data {g.date.max():%Y-%m-%d})")
    print(f"  one game:  {na} {p_game:.1%}  (on blue {p_blue:.1%}, on red {p_red:.1%})")
    print(f"  Bo{args.bo} from {wa}-{wb}: {na} {p_ser:.1%}  |  {nb} {1 - p_ser:.1%}")
    if (wa, wb) == (0, 0) and args.bo > 1:
        print("  (series odds include the model's uncertainty about team strength, so they are less extreme"
              " than repeating the one-game odds)")


def cmd_bundle(args):
    from . import hosting
    print(f"wrote {hosting.bundle()}")


def cmd_app(args):
    import subprocess
    import sys
    app = Path(__file__).resolve().parent / "app.py"
    port = getattr(args, "port", 8501)
    options = [*getattr(args, "extra", [])]
    for flag in ("page", "league"):
        if getattr(args, flag, None):
            options += [f"--{flag}", getattr(args, flag)]
    # app options go after "--" so Streamlit does not parse them as its own flags
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true",
                    "--server.port", str(port), "--", *options])


def cmd_dashboard(args):
    import subprocess
    import sys
    app = Path(__file__).resolve().parent / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true", *args.extra])


def cmd_draft_app(args):
    import subprocess
    import sys
    app = Path(__file__).resolve().parent / "draft" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true", *args.extra])


def cmd_live(args):
    import subprocess
    import sys
    app = Path(__file__).resolve().parent / "live_app.py"
    options = ["--speed", str(args.speed), "--feed-delay", str(args.feed_delay)]
    if args.league:
        options += ["--league", args.league]
    if args.replay:
        options += ["--replay", args.replay]
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app), "--server.headless", "true",
                    "--server.port", str(args.port), "--", *options], check=True)


def cmd_refresh(args):
    from .ops import DEFAULT_STEPS, refresh
    refresh(args.only or DEFAULT_STEPS + args.extra, fetch=not args.no_fetch, force=args.force)


def cmd_compare(args):
    from .ops import compare
    compare(args.ref)


def cmd_odds_fetch(args):
    import datetime as dt
    from . import odds
    client = odds.OddsPapiClient(odds.load_key(), min_interval=args.min_interval, max_requests=args.max_requests)
    books = tuple(b.strip() for b in args.books.split(",") if b.strip()) if args.books else odds.DEFAULT_BOOKS
    tids = [t.strip() for t in args.tournament_ids.split(",") if t.strip()] if args.tournament_ids else None
    odds.fetch_odds(client, start=dt.date.fromisoformat(args.since),
                    end=dt.date.fromisoformat(args.until) if args.until else dt.date.today(),
                    books=books, tournament_ids=tids,
                    sport_id=args.sport_id if args.sport_id is not None else odds.LOL_SPORT_ID,
                    list_only=args.list_only, refetch_missing=args.refetch_missing)


def cmd_odds_bench(args):
    from . import odds
    odds.run_bench(_snap(args), book=args.book, bootstrap=args.bootstrap, seed=args.seed)


def cmd_prereg_log(args):
    from . import prereg
    prereg.log(_snap(args))


def cmd_prereg_score(args):
    from . import prereg
    prereg.score(_snap(args))


def cmd_market_fetch(args):
    from . import markets
    for src in (["polymarket", "kalshi"] if args.source == "all" else [args.source]):
        markets.fetch(src, since=args.since)


def cmd_market_bench(args):
    from . import markets
    for src in (["polymarket", "kalshi"] if args.source == "all" else [args.source]):
        markets.bench(src, _snap(args), bootstrap=args.bootstrap)


def main():
    ap = argparse.ArgumentParser(prog="lolworlds")
    sub = ap.add_subparsers(required=True)
    pl = sub.add_parser("prereg-log", help="log model vs live market odds for upcoming Worlds series")
    pl.add_argument("--snapshot"); pl.set_defaults(fn=cmd_prereg_log)
    ps = sub.add_parser("prereg-score", help="score pre-registered predictions against results")
    ps.add_argument("--snapshot"); ps.set_defaults(fn=cmd_prereg_score)
    mf = sub.add_parser("market-fetch", help="cache Polymarket/Kalshi LoL match prices (public APIs, no key)")
    mf.add_argument("--source", choices=["polymarket", "kalshi", "all"], default="all")
    mf.add_argument("--since", default="2025-01-01")
    mf.set_defaults(fn=cmd_market_fetch)
    mb = sub.add_parser("market-bench", help="model vs prediction-market pre-match prices on held-out tests")
    mb.add_argument("--source", choices=["polymarket", "kalshi", "all"], default="all")
    mb.add_argument("--snapshot"); mb.add_argument("--bootstrap", type=int, default=2000)
    mb.set_defaults(fn=cmd_market_bench)
    of = sub.add_parser("odds-fetch", help="cache OddsPapi historical odds under data/odds/ (needs ODDSPAPI_KEY)")
    of.add_argument("--since", default="2025-01-01", help="first fixture date (default: 2025-01-01)")
    of.add_argument("--until", help="last fixture date (default: today)")
    of.add_argument("--books", default=None,
                    help="comma-separated bookmaker slugs, at most 3, Pinnacle first (default: odds.DEFAULT_BOOKS)")
    of.add_argument("--tournament-ids", help="comma-separated OddsPapi tournament ids (skips discovery)")
    of.add_argument("--sport-id", type=int, default=None, help="override the LoL sport id")
    of.add_argument("--min-interval", type=float, default=1.5, help="seconds between requests (default: 1.5)")
    of.add_argument("--max-requests", type=int, default=None, help="stop after this many HTTP requests")
    of.add_argument("--list-only", action="store_true", help="list fixtures and write the index; no odds requests")
    of.add_argument("--refetch-missing", action="store_true", help="retry fixtures that returned 404 before")
    of.set_defaults(fn=cmd_odds_fetch)
    ob = sub.add_parser("odds-bench", help="model vs closing line on held-out 2025-26 international play (offline)")
    ob.add_argument("--snapshot")
    ob.add_argument("--book", default="pinnacle")
    ob.add_argument("--bootstrap", type=int, default=2000)
    ob.add_argument("--seed", type=int, default=20261030)
    ob.set_defaults(fn=cmd_odds_bench)
    rf = sub.add_parser("refresh", help="fetch + retrain + reforecast, with per-step timing")
    rf.add_argument("--no-fetch", action="store_true")
    rf.add_argument("--force", action="store_true", help="retrain even if fetch found no new data")
    rf.add_argument("--with", dest="extra", nargs="*", default=[], help="optional slow steps to add")
    rf.add_argument("--only", nargs="*", help="run exactly these steps")
    rf.set_defaults(fn=cmd_refresh)
    cp = sub.add_parser("compare", help="key metrics now vs a git ref")
    cp.add_argument("--ref", default="HEAD"); cp.set_defaults(fn=cmd_compare)
    dt_ = sub.add_parser("draft-train", help="train pick-prediction + draft-value models")
    dt_.add_argument("--snapshot"); dt_.set_defaults(fn=cmd_draft_train)
    dt_.add_argument("--deploy", action="store_true", help="recency check and all-data refit with saved settings; preserve protocol artifacts/reports")
    dt_.add_argument("--strategy-cache", action="store_true", help="reuse the matching single-replay strategic-feature cache")
    de = sub.add_parser("draft-early", help="held-out draft-to-gold and composition-scaling analysis")
    de.add_argument("--snapshot")
    de.add_argument("--bootstrap", type=int, default=2000)
    de.add_argument("--seed", type=int, default=20261030)
    de.set_defaults(fn=cmd_draft_early)
    pd_ = sub.add_parser("pool-depth", help="offline Fearless pool-depth analysis and series bootstrap")
    pd_.add_argument("--snapshot")
    pd_.add_argument("--bootstrap", type=int, default=2000)
    pd_.add_argument("--seed", type=int, default=20261029)
    pd_.set_defaults(fn=cmd_pool_depth)
    rs = sub.add_parser("region-styles", help="regional play-style analysis from 2026 per-minute pro frames")
    rs.add_argument("--snapshot")
    rs.add_argument("--bootstrap", type=int, default=2000)
    rs.add_argument("--permutations", type=int, default=10000)
    rs.add_argument("--seed", type=int, default=20261029)
    rs.set_defaults(fn=cmd_region_styles)
    ig = sub.add_parser("ingame-train", help="per-minute win probability: compare pro and pro + solo queue")
    ig.add_argument("--snapshot")
    ig.add_argument("--deploy", action="store_true", help="recency check and all-data refit with saved C/variant; preserve protocol artifacts/reports")
    ig.add_argument("--variant", choices=["pro", "both"], default=None,
                    help="serving variant (default: lowest pro validation log-loss; both are evaluated)")
    ig.set_defaults(fn=cmd_ingame_train)
    lr = sub.add_parser("live-record", help="run the live tracker headless and record the feed (data/feed_recordings/)")
    lr.add_argument("--league", default="worlds"); lr.add_argument("--hours", type=float, default=6.0)
    lr.set_defaults(fn=lambda a: __import__("lolworlds.live", fromlist=["record"]).record(a.league, a.hours))
    pr = sub.add_parser("predict", help='series odds for two teams, e.g. lolworlds predict "T1" "Gen.G" --bo 5')
    pr.add_argument("team_a"); pr.add_argument("team_b")
    pr.add_argument("--bo", type=int, choices=[1, 3, 5], default=5)
    pr.add_argument("--score", default="0-0", help="series score so far, team_a-team_b (e.g. 1-0)")
    pr.add_argument("--snapshot")
    pr.set_defaults(fn=cmd_predict)
    bu = sub.add_parser("bundle", help="package data/models into dist/ for a hosted copy (docs/hosting.md)")
    bu.set_defaults(fn=cmd_bundle)
    app_p = sub.add_parser("app", help="unified Streamlit app (forecast, models, draft, live, markets)")
    app_p.add_argument("--port", type=int, default=8501)
    app_p.add_argument("--page", help="open on a page, e.g. live-game or markets")
    app_p.add_argument("--league", help="league for the Live page, e.g. worlds")
    app_p.add_argument("extra", nargs="*")
    app_p.set_defaults(fn=cmd_app)
    db = sub.add_parser("dashboard", help="model report dashboard (Streamlit)")
    db.add_argument("extra", nargs="*"); db.set_defaults(fn=cmd_dashboard)
    da = sub.add_parser("draft-app", help="launch the live draft assistant (Streamlit)")
    da.add_argument("extra", nargs="*"); da.set_defaults(fn=cmd_draft_app)
    lv = sub.add_parser("live", help="live game win probability and series odds (Streamlit; offline --replay)")
    lv.add_argument("--league", help="lolesports league slug, name or id; otherwise choose in the UI")
    lv.add_argument("--replay", metavar="ESPORTS_GAME_ID", help="read data/frames/pro/<id>.parquet, offline")
    lv.add_argument("--speed", type=float, default=60., help="replay game-seconds per real second (default: 60)")
    lv.add_argument("--feed-delay", type=int, default=60, help="request windows this many seconds behind now")
    lv.add_argument("--port", type=int, default=8501)
    lv.set_defaults(fn=cmd_live)
    pf = sub.add_parser("pro-frames", help="per-minute pro frames (unofficial lolesports feed)")
    pf.add_argument("--leagues", nargs="+", default=["worlds", "msi", "lck", "lpl", "lec"])
    pf.add_argument("--since", default="2025-01-01")
    pf.add_argument("--workers", type=int, default=6)
    pf.add_argument("--list-leagues", action="store_true", help="print the feed's league slugs and exit")
    pf.set_defaults(fn=cmd_pro_frames)
    sq = sub.add_parser("soloq-frames", help="solo-queue timelines (official API, needs RIOT_API_KEY)")
    sq.add_argument("--platform", default="kr")
    sq.add_argument("--players", type=int, default=50)
    sq.add_argument("--per-player", type=int, default=20)
    sq.set_defaults(fn=cmd_soloq_frames)
    f = sub.add_parser("fetch"); f.add_argument("--snapshot"); f.set_defaults(fn=cmd_fetch)
    b = sub.add_parser("backtest"); b.add_argument("--snapshot"); b.set_defaults(fn=cmd_backtest)
    rolling = sub.add_parser("backtest-rolling", help="calendar-year walk-forward pre-game evaluation")
    rolling.add_argument("--snapshot")
    rolling.add_argument("--since", type=int, default=2020)
    rolling.add_argument("--until", type=int, default=2026)
    rolling.add_argument("--bootstrap", type=int, default=2000)
    rolling.set_defaults(fn=cmd_backtest_rolling)
    bt = sub.add_parser("backtest-tournament", help="cutoff-controlled Worlds 2023-2025 simulator backtest")
    bt.add_argument("--snapshot"); bt.add_argument("-n", type=int, default=20000)
    bt.add_argument("--seed", type=int, default=2026)
    bt.add_argument("--events", default="worlds", help="comma-separated worlds,msi,first_stand,ewc (default: worlds)")
    bt.add_argument("--since", type=int, default=None, help="expand historical events, e.g. 2017; default preserves original pool")
    bt.add_argument("--skip-unreconstructable", action="store_true",
                    help="explicitly exclude events that fail strict reconstruction; record each reason")
    bt.set_defaults(fn=cmd_backtest_tournament)
    bt = sub.add_parser("backtest-bt", help="tune and evaluate the Bayesian BT challenger")
    bt.add_argument("--snapshot"); bt.set_defaults(fn=cmd_backtest_bt)
    mv = sub.add_parser("backtest-mov", help="validation-frozen opt-in MOV and player experiments")
    mv.add_argument("--snapshot")
    mv.add_argument("--tune-only", action="store_true")
    mv.add_argument("--frozen", default="reports/ratings_mov_validation.json",
                    help="validation artifact; tune if absent, otherwise evaluate its frozen choices")
    mv.add_argument("--bootstrap", type=int, default=10000)
    mv.set_defaults(fn=cmd_backtest_mov)
    fc = sub.add_parser("forecast")
    fc.add_argument("--config", default="config/worlds2026.yaml")
    fc.add_argument("--snapshot"); fc.add_argument("-n", type=int, default=20000)
    fc.add_argument("--seed", type=int, default=2026)
    fc.add_argument("--no-feed", action="store_true",
                    help="ChainCC results only (no lolesports schedule results/pairings)")
    fc.add_argument("--model", choices=["elo", "bt"], default="elo")
    fc.add_argument("--tournament-scale", type=validate_tournament_scale, default=None,
                    help="RegionElo team/league noise multiplier >= 1 (default: config tournament_scale, or 1)")
    fc.set_defaults(fn=cmd_forecast)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
