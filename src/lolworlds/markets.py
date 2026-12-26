"""Prediction-market prices (Polymarket, Kalshi) as an external benchmark.

Both expose public read-only APIs (no key). Raw responses are cached under
data/odds/<source>/ (gitignored, like all odds data); reports carry derived
statistics only.

Pre-match price = the last traded/quoted price strictly before the series'
first game starts. The start comes from our ChainCC game timestamps, not the
market metadata: both markets keep trading during the match, so using the
market close (or a mislabelled schedule time) would leak the result.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .odds import ODDS_DIR, match_fixtures, model_test_items, run_bench, series_table

UA = {"User-Agent": "lolworlds/0.1 (research)"}
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
SIDE_MARKETS = re.compile(r"\b(game|map) ?\d|kill|over|under|handicap|total|first blood|tower|dragon", re.I)
PRE_START = pd.Timedelta(minutes=5)  # quote must be at least this long before the first game


def _get(url: str, retries: int = 4):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422):
                raise
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed after {retries} tries: {url}")


def _dir(source: str, odds_dir: Path = ODDS_DIR) -> Path:
    d = Path(odds_dir) / source
    (d / "prices").mkdir(parents=True, exist_ok=True)
    return d


def _ts(x) -> pd.Timestamp | None:
    if x in (None, "") or (isinstance(x, float) and np.isnan(x)):
        return None
    t = pd.Timestamp(str(x).replace("+00", "+00:00") if str(x).endswith("+00") else str(x))
    return t.tz_convert(None) if t.tzinfo else t


# ---------------------------------------------------------------- Polymarket
def polymarket_events(since: str, until: str | None = None, odds_dir: Path = ODDS_DIR, log=print) -> list[dict]:
    """Closed League of Legends events, paged per month (the API caps offset depth)."""
    out, seen = [], set()
    start = pd.Timestamp(since).to_period("M")
    end = pd.Timestamp(until or dt.date.today()).to_period("M")
    for month in pd.period_range(start, end, freq="M"):
        lo, hi = month.start_time.date().isoformat(), (month.end_time + pd.Timedelta(days=1)).date().isoformat()
        off = 0
        while True:
            url = (f"{GAMMA}/events?tag_slug=league-of-legends&closed=true&limit=100&offset={off}"
                   f"&end_date_min={lo}&end_date_max={hi}")
            try:
                page = _get(url)
            except urllib.error.HTTPError:
                break
            page = page if isinstance(page, list) else page.get("data", [])
            for e in page:
                if e.get("id") not in seen:
                    seen.add(e.get("id"))
                    out.append(e)
            off += 100
            if len(page) < 100:
                break
            time.sleep(0.15)
        log(f"  polymarket {month}: {len(out)} events so far")
    (_dir("polymarket", odds_dir) / "events.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def polymarket_fixtures(events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        for m in e.get("markets") or []:
            try:
                outs = json.loads(m.get("outcomes") or "[]")
                toks = json.loads(m.get("clobTokenIds") or "[]")
            except (TypeError, json.JSONDecodeError):
                continue
            q = m.get("question") or ""
            if len(outs) != 2 or len(toks) != 2 or "vs" not in q.lower() or SIDE_MARKETS.search(q):
                continue
            if {o.strip().lower() for o in outs} & {"yes", "no"}:
                continue
            bo = re.search(r"\bBO(\d)\b", (e.get("title") or "") + " " + q, re.I)
            rows.append({"fixture_id": f"pm:{m.get('id')}", "token1": toks[0], "team1": outs[0].strip(),
                         "team2": outs[1].strip(), "start_time": _ts(m.get("gameStartTime") or e.get("startDate")),
                         "best_of": int(bo.group(1)) if bo else np.nan, "league": "",
                         "volume": float(m.get("volume") or e.get("volume") or 0)})
            break  # one match-winner market per event
    return pd.DataFrame(rows)


def polymarket_prices(fixtures: pd.DataFrame, odds_dir: Path = ODDS_DIR, log=print) -> None:
    pdir = _dir("polymarket", odds_dir) / "prices"
    todo = [r for r in fixtures.itertuples() if r.start_time is not None and pd.notna(r.start_time)
            and not (pdir / f"{r.token1}.json").exists()]
    for i, r in enumerate(todo):
        t0 = int(pd.Timestamp(r.start_time).tz_localize("UTC").timestamp())
        url = f"{CLOB}/prices-history?market={r.token1}&startTs={t0 - 48 * 3600}&endTs={t0 + 12 * 3600}&fidelity=5"
        try:
            h = _get(url)
        except urllib.error.HTTPError:
            h = {"history": []}
        (pdir / f"{r.token1}.json").write_text(json.dumps(h.get("history", [])), encoding="utf-8")
        if i % 200 == 0:
            log(f"  polymarket prices {i}/{len(todo)}")
        time.sleep(0.12)


def polymarket_quote(token: str, before: pd.Timestamp, odds_dir: Path = ODDS_DIR):
    f = _dir("polymarket", odds_dir) / "prices" / f"{token}.json"
    if not f.exists():
        return None
    cut = before.tz_localize("UTC").timestamp() if before.tzinfo is None else before.timestamp()
    pts = [p for p in json.loads(f.read_text(encoding="utf-8")) if p["t"] < cut]
    if not pts:
        return None
    last = max(pts, key=lambda p: p["t"])
    return float(last["p"]), pd.Timestamp(last["t"], unit="s")


# ---------------------------------------------------------------- Kalshi
TICKER_TIME = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})(\d{4})")


def kalshi_markets(odds_dir: Path = ODDS_DIR, log=print) -> list[dict]:
    out, cur = [], ""
    for _ in range(200):
        d = _get(f"{KALSHI}/markets?series_ticker=KXLOLGAME&status=settled&limit=1000"
                 + (f"&cursor={cur}" if cur else ""))
        out += d.get("markets", [])
        cur = d.get("cursor")
        if not cur:
            break
    (_dir("kalshi", odds_dir) / "markets.json").write_text(json.dumps(out), encoding="utf-8")
    log(f"  kalshi: {len(out)} settled match markets")
    return out


def kalshi_fixtures(markets: list[dict]) -> pd.DataFrame:
    by_event: dict[str, list[dict]] = {}
    for m in markets:
        by_event.setdefault(m["event_ticker"], []).append(m)
    rows = []
    for ev, ms in by_event.items():
        if len(ms) != 2:
            continue
        a, b = sorted(ms, key=lambda m: m["ticker"])
        tt = TICKER_TIME.search(ev)
        start = None
        if tt:  # schedule time embedded in the ticker; timezone unverified, so only used for matching (+-1 day)
            yy, mon, dd, hhmm = tt.groups()
            start = pd.to_datetime(f"20{yy}-{mon}-{dd} {hhmm[:2]}:{hhmm[2:]}", format="%Y-%b-%d %H:%M")
        rows.append({"fixture_id": f"ks:{ev}", "ticker1": a["ticker"], "team1": a.get("yes_sub_title", ""),
                     "team2": b.get("yes_sub_title", ""), "start_time": start, "best_of": np.nan, "league": "",
                     "open": a.get("open_time"), "close": a.get("close_time"),
                     "volume": float(a.get("volume_fp") or 0) + float(b.get("volume_fp") or 0)})
    return pd.DataFrame(rows)


def kalshi_prices(fixtures: pd.DataFrame, odds_dir: Path = ODDS_DIR, log=print) -> None:
    pdir = _dir("kalshi", odds_dir) / "prices"
    todo = [r for r in fixtures.itertuples() if not (pdir / f"{r.ticker1}.json").exists()]
    for i, r in enumerate(todo):
        lo = int(pd.Timestamp(r.open).timestamp())
        hi = int(pd.Timestamp(r.close).timestamp())
        url = f"{KALSHI}/series/KXLOLGAME/markets/{r.ticker1}/candlesticks?start_ts={lo}&end_ts={hi}&period_interval=60"
        try:
            c = _get(url).get("candlesticks", [])
        except urllib.error.HTTPError:
            c = []
        (pdir / f"{r.ticker1}.json").write_text(json.dumps(c), encoding="utf-8")
        if i % 100 == 0:
            log(f"  kalshi candles {i}/{len(todo)}")
        time.sleep(0.12)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def kalshi_quote(ticker: str, before: pd.Timestamp, odds_dir: Path = ODDS_DIR):
    """Mid of the closing yes bid/ask of the last hourly candle that ENDED before `before`."""
    f = _dir("kalshi", odds_dir) / "prices" / f"{ticker}.json"
    if not f.exists():
        return None
    cut = before.tz_localize("UTC").timestamp() if before.tzinfo is None else before.timestamp()
    cs = [c for c in json.loads(f.read_text(encoding="utf-8")) if c["end_period_ts"] <= cut]
    for c in sorted(cs, key=lambda c: c["end_period_ts"], reverse=True):
        bid = _num((c.get("yes_bid") or {}).get("close_dollars"))
        ask = _num((c.get("yes_ask") or {}).get("close_dollars"))
        if bid is not None and ask is not None and 0 < bid <= ask < 1:
            return (bid + ask) / 2, pd.Timestamp(c["end_period_ts"], unit="s")
        last = _num((c.get("price") or {}).get("close_dollars"))
        if last is not None and 0 < last < 1:
            return last, pd.Timestamp(c["end_period_ts"], unit="s")
    return None


# ---------------------------------------------------------------- benchmark
def load_fixtures(source: str, odds_dir: Path = ODDS_DIR) -> pd.DataFrame:
    d = _dir(source, odds_dir)
    if source == "polymarket":
        f = d / "events.json"
        return polymarket_fixtures(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else pd.DataFrame()
    f = d / "markets.json"
    return kalshi_fixtures(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else pd.DataFrame()


def closing_from_markets(source: str, fixtures: pd.DataFrame, series: pd.DataFrame,
                         odds_dir: Path = ODDS_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match markets to series, then quote each one just before the series' first game."""
    fx = fixtures.dropna(subset=["start_time"])
    matches = match_fixtures(fx, series)
    ok = matches[matches.status == "matched"].merge(fx, on="fixture_id")
    starts = series.set_index("sid")
    rows = []
    for r in ok.itertuples():
        st = starts.at[r.sid, "start"]
        quote = (polymarket_quote(r.token1, st - PRE_START, odds_dir) if source == "polymarket"
                 else kalshi_quote(r.ticker1, st - PRE_START, odds_dir))
        base = {"fixture_id": r.fixture_id, "start_time": st, "team1": r.team1, "team2": r.team2,
                "best_of": int(starts.at[r.sid, "best_of"]), "league": "", "has_raw": True, "has_book": True,
                "has_closing": quote is not None, "volume": r.volume}
        if quote is not None:
            p = float(np.clip(quote[0], 0.01, 0.99))
            base |= {"p1_prop": p, "p1_power": p, "overround": 0.0,
                     "stale_hours": (st - quote[1]).total_seconds() / 3600}
        rows.append(base)
    cols = ["fixture_id", "start_time", "team1", "team2", "best_of", "league", "has_raw", "has_book",
            "has_closing", "p1_prop", "p1_power", "overround", "stale_hours", "volume"]
    return pd.DataFrame(rows).reindex(columns=cols), matches


def fetch(source: str, since: str = "2025-01-01", odds_dir: Path = ODDS_DIR, log=print) -> pd.DataFrame:
    if source == "polymarket":
        fx = polymarket_fixtures(polymarket_events(since, odds_dir=odds_dir, log=log))
        polymarket_prices(fx, odds_dir, log)
    else:
        fx = kalshi_fixtures(kalshi_markets(odds_dir, log))
        kalshi_prices(fx, odds_dir, log)
    log(f"  {source}: {len(fx)} match markets cached")
    return fx


def bench(source: str, snap: Path | None = None, odds_dir: Path = ODDS_DIR, bootstrap: int = 2000, log=print) -> dict:
    items = model_test_items(snap)
    S, _ = series_table(items["games_all"])
    fx = load_fixtures(source, odds_dir)
    if fx.empty:
        raise SystemExit(f"no {source} data cached; run `lolworlds market-fetch --source {source}` first")
    ct, matches = closing_from_markets(source, fx, S, odds_dir)
    log(f"  {source}: {int((matches.status == 'matched').sum())}/{len(matches)} markets matched, "
        f"{int(ct.has_closing.sum()) if len(ct) else 0} with a pre-match quote")
    return run_bench(snap, odds_dir=odds_dir, items=items, closing=ct, source=source, book=source,
                     bootstrap=bootstrap, log=log)
