"""Pre-registered Worlds 2026 predictions: model vs live prediction markets.

`log` records, for each upcoming Worlds series that has an open market, the
model's series probability next to the current Polymarket and Kalshi prices,
stamped with the time it was logged. Rows are only ever appended, and a row
counts only if it was logged before the series started, so the file in git is
a tamper-evident record made before results were known.

`upcoming` computes those rows without writing; `log` appends them, and the
apps' Markets page only ever calls `upcoming`.

`score` joins the latest pre-start row of each series with the result.
"""
from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import data, storage
from .markets import GAMMA, KALSHI, SIDE_MARKETS, _get
from .odds import same_team

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "predictions" / "worlds2026.csv"
COLUMNS = ["logged_at", "start", "team_a", "team_b", "best_of", "p_model", "p_polymarket",
           "p_kalshi", "polymarket_volume", "snapshot"]


def _mid(bid, ask, last=None, max_spread=0.10):
    try:
        bid, ask = float(bid), float(ask)
        if 0 < bid <= ask < 1 and ask - bid <= max_spread:
            return (bid + ask) / 2
    except (TypeError, ValueError):
        pass
    try:
        return float(last) if last is not None and 0 < float(last) < 1 else None
    except (TypeError, ValueError):
        return None


def current_markets(now: dt.datetime | None = None, horizon_hours: float = 192, retries: int = 4) -> pd.DataFrame:
    """Open LoL match markets starting within `horizon_hours` (8 days: knockout markets open early).

    Columns: source, team1, team2, start (naive UTC), best_of, p1 (team1's price), volume.
    `retries` is per request; the apps pass 1 so an offline machine fails fast.
    """
    now = now or dt.datetime.now(dt.timezone.utc)
    lo, hi = pd.Timestamp(now).tz_convert(None), pd.Timestamp(now).tz_convert(None) + pd.Timedelta(hours=horizon_hours)
    rows = []
    try:
        evs = _get(f"{GAMMA}/events?tag_slug=league-of-legends&closed=false"
                   f"&end_date_min={(lo - pd.Timedelta(days=1)).date()}&limit=100", retries=retries)
    except Exception:  # noqa: BLE001 - a market outage must not stop the model's own log
        evs = []
    for e in evs if isinstance(evs, list) else []:
        for m in e.get("markets") or []:
            try:
                outs = [o.strip() for o in json.loads(m.get("outcomes") or "[]")]
            except (TypeError, json.JSONDecodeError):
                continue
            q = m.get("question") or ""
            if (len(outs) != 2 or "vs" not in q.lower() or SIDE_MARKETS.search(q)
                    or {o.lower() for o in outs} & {"yes", "no"}):
                continue
            start = pd.to_datetime(m.get("gameStartTime"), utc=True, errors="coerce")
            if pd.isna(start):
                continue
            start = start.tz_convert(None) if start.tzinfo else start
            bo = next((int(c) for c in ("1", "3", "5") if f"(BO{c})" in (e.get("title") or "").upper()), None)
            rows.append({"source": "polymarket", "team1": outs[0], "team2": outs[1], "start": start, "best_of": bo,
                         "p1": _mid(m.get("bestBid"), m.get("bestAsk"), m.get("lastTradePrice")),
                         "volume": float(e.get("volume") or 0)})
            break
    try:
        ks = _get(f"{KALSHI}/markets?series_ticker=KXLOLGAME&status=open&limit=200", retries=retries).get("markets", [])
    except Exception:  # noqa: BLE001
        ks = []
    by_event: dict[str, list] = {}
    for k in ks:
        by_event.setdefault(k["event_ticker"], []).append(k)
    for ev, ms in by_event.items():
        if len(ms) != 2:
            continue
        a, b = sorted(ms, key=lambda m: m["ticker"])
        # the ticker's clock is US Eastern; occurrence_datetime is the scheduled end, so use the ticker
        from .markets import TICKER_TIME
        tt = TICKER_TIME.search(ev)
        if not tt:
            continue
        yy, mon, dd, hhmm = tt.groups()
        local = pd.to_datetime(f"20{yy}-{mon}-{dd} {hhmm[:2]}:{hhmm[2:]}", format="%Y-%b-%d %H:%M")
        start = local.tz_localize("America/New_York").tz_convert(None)
        rows.append({"source": "kalshi", "team1": a.get("yes_sub_title", ""), "team2": b.get("yes_sub_title", ""),
                     "start": start, "best_of": None,
                     "p1": _mid(a.get("yes_bid_dollars"), a.get("yes_ask_dollars"), a.get("last_price_dollars")),
                     "volume": float(a.get("volume_fp") or 0) + float(b.get("volume_fp") or 0)})
    out = pd.DataFrame(rows, columns=["source", "team1", "team2", "start", "best_of", "p1", "volume"])
    return out[(out.start >= lo - pd.Timedelta(hours=1)) & (out.start <= hi)].reset_index(drop=True)


def _price_for(mk: pd.DataFrame, source: str, a: str, b: str, start: pd.Timestamp):
    """Price that team `a` beats `b` from `source`, for a market within 8 h of `start`."""
    for r in mk[mk.source == source].itertuples():
        if abs((r.start - start).total_seconds()) > 8 * 3600 or r.p1 is None or pd.isna(r.p1):
            continue
        if same_team(r.team1, a) and same_team(r.team2, b):
            return float(r.p1), r
        if same_team(r.team1, b) and same_team(r.team2, a):
            return 1 - float(r.p1), r
    return None, None


def upcoming(snap: Path | None = None, config: str = "config/worlds2026.yaml", now=None, markets=None,
             fit=None) -> pd.DataFrame:
    """Rows `log` would append, computed without writing anything (pure apart from fitting).

    One row per upcoming (not yet started) Worlds series with an open market: COLUMNS plus
    `kalshi_volume`. `fit(snap) -> (model, games, report)` lets a UI pass a cached fit; by
    default the model is fit, and only when at least one Worlds series has a market.
    """
    from .cli import _series_prob, fit_model

    cfg = yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))
    snap = snap or data.latest_snapshot()
    now = now or dt.datetime.now(dt.timezone.utc)
    mk = current_markets(now) if markets is None else markets
    names = [t["name"] for t in cfg["teams"]]
    empty = pd.DataFrame(columns=[*COLUMNS, "gap_polymarket", "gap_kalshi", "kalshi_volume"])

    def worlds_name(n):
        hits = [t for t in names if same_team(n, t)]
        return hits[0] if len(hits) == 1 else None

    pairs = {}
    for r in mk.sort_values("start").itertuples():
        a, b = worlds_name(r.team1), worlds_name(r.team2)
        if a and b and a != b:
            # Sources disagree on start times by hours; the earliest is the conservative cutoff.
            pair = tuple(sorted((a, b)))
            # Use the same eight-hour tolerance as price lookup, including across UTC midnight.
            key = next((k for k, v in pairs.items()
                        if k[0] == pair and r.start - v[2] <= pd.Timedelta(hours=8)), (pair, r.start))
            old = pairs.get(key)
            bo = r.best_of if not pd.isna(r.best_of) else (old[3] if old else None)
            pairs[key] = (a, b, min(r.start, old[2]) if old else r.start, bo if bo is not None else (old[3] if old else None))
    if not pairs:
        return empty
    model, g, rep = (fit or (lambda s: fit_model(s, verbose=False, retune=False)[:3]))(snap)
    ids = {v: k for k, v in data.team_names(g).items()}
    ko = pd.Timestamp(cfg["knockout_start"])
    rows = []
    for (_, _), (a, b, start, bo) in sorted(pairs.items(), key=lambda kv: kv[1][2]):
        if pd.Timestamp(now).tz_convert(None) >= start:
            continue  # already started: logging now would not be a pre-registration
        bo = int(bo) if bo and not pd.isna(bo) else (5 if start >= ko else 3)
        d = model.strength(ids[a]) - model.strength(ids[b])
        p = float(_series_prob(model, np.array([d * np.log(10) / 400]), np.array([bo]), rep["extra_sd"])[0])
        pm, pmr = _price_for(mk, "polymarket", a, b, start)
        ks, ksr = _price_for(mk, "kalshi", a, b, start)
        gap_pm = None if pm is None else round(p - pm, 4)
        gap_ks = None if ks is None else round(p - ks, 4)
        rows.append({"logged_at": pd.Timestamp(now).tz_convert(None).floor("s"), "start": start, "team_a": a,
                     "team_b": b, "best_of": bo, "p_model": round(p, 4),
                     "p_polymarket": None if pm is None else round(pm, 4),
                     "p_kalshi": None if ks is None else round(ks, 4),
                     "gap_polymarket": gap_pm, "gap_kalshi": gap_ks,
                     "polymarket_volume": None if pmr is None else round(pmr.volume), "snapshot": snap.name,
                     "kalshi_volume": None if ksr is None else round(ksr.volume)})
    return pd.DataFrame(rows, columns=empty.columns) if rows else empty


def log(snap: Path | None = None, config: str = "config/worlds2026.yaml", now=None, markets=None,
        out: Path = LOG, echo=print) -> pd.DataFrame:
    """Append one row per upcoming Worlds series with an open market."""
    new = upcoming(snap, config, now, markets)[COLUMNS]
    if new.empty:
        echo("no upcoming Worlds series with an open market")
        return new
    storage.get_store().append_csv_rows(out, new.to_csv(index=False), COLUMNS,
                                        f"Pre-register {len(new)} predictions at {new.iloc[0].logged_at} UTC")
    for r in new.itertuples():
        echo(f"{r.start:%m-%d %H:%M} {r.team_a} vs {r.team_b} (Bo{r.best_of}): model {r.p_model:.1%} | "
             f"polymarket {'-' if r.p_polymarket is None else f'{r.p_polymarket:.1%}'} | "
             f"kalshi {'-' if r.p_kalshi is None else f'{r.p_kalshi:.1%}'}")
    return new


def _feed_matches(df: pd.DataFrame, done_keys: set, events=None):
    """(prediction row, feed series) pairs for logged series ChainCC hasn't scored yet."""
    from . import schedule
    try:
        cfg = yaml.safe_load((ROOT / "config/worlds2026.yaml").read_text(encoding="utf-8"))
        completed, _ = schedule.feed_series([t["name"] for t in cfg["teams"]], cfg["main_event_start"], events=events)
    except Exception:  # noqa: BLE001 - offline: ChainCC results only
        return []
    out = []
    for r in df.itertuples():
        if (frozenset((r.team_a, r.team_b)), pd.Timestamp(r.start).date()) in done_keys:
            continue
        for s in completed:
            if frozenset(s[1:3]) == frozenset((r.team_a, r.team_b)) and abs(s[0] - r.start) <= pd.Timedelta(hours=8):
                out.append((r, s))
                break
    return out


def score(snap: Path | None = None, out_dir: Path = ROOT / "reports", path: Path = LOG, echo=print) -> dict:
    """Log-loss of model vs markets on the latest pre-start row of each finished series."""
    store = storage.get_store()
    try:
        text = store.read_text(path)
    except FileNotFoundError:
        raise SystemExit(f"no prediction log at {path}")
    df = pd.read_csv(io.StringIO(text), parse_dates=["logged_at", "start"])
    df = df[df.logged_at < df.start].sort_values("logged_at", kind="stable")
    g = data.games(snap or data.latest_snapshot())
    names = data.team_names(g)
    ser = data.series_from_games(g[g.date >= df.start.min() - pd.Timedelta(days=1)])
    results = []
    for r in df.itertuples():
        hit = ser[(ser.start - r.start).abs() <= pd.Timedelta(hours=6)]
        for s in hit.itertuples():
            if r.logged_at >= s.start or max(s.a_wins, s.b_wins) < r.best_of // 2 + 1:
                continue  # also enforce the actual start and wait for a clinching result
            na, nb = names.get(s.team_a, ""), names.get(s.team_b, "")
            if same_team(na, r.team_a) and same_team(nb, r.team_b):
                y = int(s.a_wins > s.b_wins)
            elif same_team(na, r.team_b) and same_team(nb, r.team_a):
                y = int(s.b_wins > s.a_wins)
            else:
                continue
            results.append(r._asdict() | {"y": y, "series_id": s.Index})
            break
    # ChainCC publishes about a day late: score finished series from the lolesports schedule
    # meanwhile. Same rules: logged before the (scheduled) start, and a clinching result.
    done_keys = {(frozenset((x["team_a"], x["team_b"])), pd.Timestamp(x["start"]).date()) for x in results}
    for r, (start, a, b, wa, wb) in _feed_matches(df, done_keys):
        if r.logged_at >= start or max(wa, wb) < r.best_of // 2 + 1:
            continue
        y = int(wa > wb) if same_team(a, r.team_a) else int(wb > wa)
        results.append(r._asdict() | {"y": y, "series_id": f"feed|{'|'.join(sorted((a, b)))}|{start:%Y-%m-%d}",
                                      "source": "lolesports schedule"})
    res = pd.DataFrame(results)
    if not res.empty:
        # Market sources may reverse team order or revise their scheduled start.
        res = res.drop_duplicates("series_id", keep="last")
    rep = {"generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
           "series_scored": len(res), "forecasters": {}}
    for col in ("p_model", "p_polymarket", "p_kalshi"):
        if res.empty or col not in res:
            continue
        m = res[col].notna()
        if not m.any():
            continue
        p, y = res.loc[m, col].clip(1e-4, 1 - 1e-4), res.loc[m, "y"]
        both = m & res.p_model.notna()
        model_p = res.loc[both, "p_model"].clip(1e-4, 1 - 1e-4)
        rep["forecasters"][col] = {
            "n": int(m.sum()),
            "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
            "brier": float(((p - y) ** 2).mean()),
            "accuracy": float(((p > .5) == (y == 1)).mean()),
            "model_log_loss_same_items": float(-(res.loc[both, "y"] * np.log(model_p)
                                                 + (1 - res.loc[both, "y"]) * np.log(1 - model_p)).mean()),
        }
    lines = ["# Pre-registered Worlds 2026 predictions", "",
             f"Generated {rep['generated']}. Only predictions logged before each series started count "
             f"(the latest such row per series); the log is `predictions/worlds2026.csv`.", "",
             f"Series scored: {rep['series_scored']}. With this few series, differences are anecdotal, "
             "not significant.", "",
             "| forecaster | n | log-loss | model log-loss, same series | Brier | accuracy |", "|---|---|---|---|---|---|"]
    for k, v in rep["forecasters"].items():
        lines.append(f"| {k[2:]} | {v['n']} | {v['log_loss']:.4f} | {v['model_log_loss_same_items']:.4f} | "
                     f"{v['brier']:.4f} | {v['accuracy']:.1%} |")
    message = f"Score pre-registered predictions ({rep['generated']})"
    store.write_text(out_dir / "prereg_worlds2026.json", json.dumps(rep, indent=2), message)
    store.write_text(out_dir / "prereg_worlds2026.md", "\n".join(lines) + "\n", message)
    echo("\n".join(lines))
    return rep
