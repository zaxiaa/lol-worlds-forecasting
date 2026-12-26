"""Bookmaker closing-line benchmark: OddsPapi fetch, fixture matching, de-vigging.

`lolworlds odds-fetch` caches raw OddsPapi responses under data/odds/ (gitignored);
`lolworlds odds-bench` compares the model with the de-vigged closing line on the
same held-out 2025-26 international series and cross-league games as `fit_model`.

Redistribution rule: raw prices may only be written under data/odds/. Reports
carry derived statistics only (aggregate log-loss, Brier, calibration, coverage);
never prices, per-match probabilities, fixture ids or team names. All file writes
here go through `_odds_path` (odds dir only) or `write_report` (aggregates only).

Method choices (documented in the report too):
- closing line: per outcome, the last snapshot strictly before the scheduled start;
- margin removal: proportional normalisation p_i = (1/o_i) / sum_j (1/o_j) is the
  headline; the power method (p_i = (1/o_i)^k with k solving sum p_i = 1) is
  reported as a sensitivity check. For two-way markets with Pinnacle-sized
  margins the two differ by well under a percentage point;
- blend: linear pool 0.5 * model + 0.5 * market;
- games: a series price is converted to a per-game probability by inverting
  `p_series` under the same independence assumption the model uses.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from . import data
from .ingame import _norm, _same_name
from .series import p_series

ROOT = data.ROOT
ODDS_DIR = ROOT / "data" / "odds"
REPORTS = ROOT / "reports"
KEY_FILE = ROOT / ".odds_api_key"  # gitignored; one line, the key
KEY_ENV = "ODDSPAPI_KEY"

# --- Documented by OddsPapi -------------------------------------------------
API_BASE = "https://api.oddspapi.io/v4"
MARKET_MATCH_WINNER = "171"
OUTCOME_TEAM1, OUTCOME_TEAM2 = "171", "172"
PLAYER_KEY = "0"
MAX_BOOKS_PER_REQUEST = 3
PRIMARY_BOOK = "pinnacle"
# Slugs other than "pinnacle" are unverified; override with --books.
DEFAULT_BOOKS = ("pinnacle", "bet365", "1xbet")

# --- UNVERIFIED: fixtures/tournaments API surface ----------------------------
# Every guess about parameter or field names lives in this block and in
# `request_spec`. Fix them here once a real key shows the actual responses.
LOL_SPORT_ID = 18             # sport id for League of Legends (unverified)
FIXTURE_WINDOW_DAYS = 31      # fixture listings are requested in date windows of this size
PARAM_SPORT = "sportId"
PARAM_TOURNAMENT = "tournamentId"
PARAM_FROM, PARAM_TO = "from", "to"
DATE_FORMAT = "%Y-%m-%d"
# lists may come bare or wrapped in one of these keys
RECORD_KEYS = ("data", "fixtures", "tournaments", "results", "items")
TOURNAMENT_FIELDS = {
    "id": ("tournamentId", "id"),
    "name": ("tournamentName", "name"),
    "category": ("categoryName", "category", "leagueName"),
}
FIXTURE_FIELDS = {
    "id": ("fixtureId", "id"),
    "team1": ("participant1Name", "team1Name", "homeName", "home"),
    "team2": ("participant2Name", "team2Name", "awayName", "away"),
    "start": ("startTime", "trueStartTime", "scheduledTime", "startDate", "commenceTime"),
    "tournament_id": ("tournamentId",),
    "tournament": ("tournamentName",),
    "best_of": ("bestOf", "format", "numberOfGames"),
    "name": ("name", "fixtureName"),
}


def request_spec(kind: str, **kw) -> tuple[str, dict[str, Any]]:
    """(path, query params without the key) for each endpoint we call.

    Only `historical-odds` is documented; the others are best guesses.
    """
    if kind == "tournaments":
        return "/tournaments", {PARAM_SPORT: kw.get("sport_id", LOL_SPORT_ID)}
    if kind == "fixtures":
        return "/fixtures", {PARAM_SPORT: kw.get("sport_id", LOL_SPORT_ID),
                             PARAM_TOURNAMENT: kw["tournament_id"],
                             PARAM_FROM: kw["start"].strftime(DATE_FORMAT),
                             PARAM_TO: kw["end"].strftime(DATE_FORMAT)}
    if kind == "historical-odds":
        books = list(kw["books"])
        if not 1 <= len(books) <= MAX_BOOKS_PER_REQUEST:
            raise ValueError(f"historical-odds takes 1-{MAX_BOOKS_PER_REQUEST} bookmakers, got {len(books)}")
        return "/historical-odds", {"fixtureId": kw["fixture_id"], "bookmakers": ",".join(books)}
    if kind == "scores":
        return "/scores", {"fixtureId": kw["fixture_id"]}
    raise ValueError(f"unknown endpoint {kind!r}")


# Tournament discovery: name (+ category) text -> our league code.
TOURNAMENT_EXCLUDE = re.compile(
    r"challenger|academy|\bcl\b|\bldl\b|development|amateur|women|female|qualif|national|"
    r"\bnacl\b|vietnam|\bvcs\b|\bpcs\b|arabia|regional", re.I)
TOURNAMENT_PATTERNS = {
    "WLDs": r"\bworlds?\b(?! cup)|world championship",
    "MSI": r"\bmsi\b|mid[- ]season invitational",
    "FST": r"first stand",
    "EWC": r"esports world cup|\bewc\b",
    "LCK": r"\blck\b|champions korea",
    "LPL": r"\blpl\b|lol pro league|tencent",
    "LEC": r"\blec\b|emea championship",
    "LCS": r"\blcs\b|league championship series",
    "LCP": r"\blcp\b|championship pacific",
    "CBLOL": r"\bcblol\b|campeonato brasileiro",
    "LTA": r"\blta\b|league of the americas|lol championship of the americas",
}
# ChainCC leagues the odds are matched against (international + the main leagues).
RELEVANT_LEAGUES = (*sorted(data.INTERNATIONAL), "LCK", "LPL", "LEC", "LCS", "LCP", "CBLOL", "LTA")

INDEX_COLUMNS = ["fixture_id", "tournament_id", "tournament", "league", "start_time", "team1", "team2",
                 "best_of", "status", "books", "fetched_at"]


class OddsApiError(RuntimeError):
    pass


class BudgetExhausted(OddsApiError):
    pass


# ---------------------------------------------------------------- key + paths

def load_key(root: Path = ROOT) -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    f = root / ".odds_api_key"
    if not key and f.exists():
        key = f.read_text(encoding="utf-8").strip()
    if not key:
        raise SystemExit(f"No OddsPapi key: set {KEY_ENV} or put the key in .odds_api_key in the repo root "
                         "(free key: https://oddspapi.io)")
    return key


def _odds_path(odds_dir: Path, *parts: str) -> Path:
    """Path under the odds dir; refuses anything that would escape it."""
    base = Path(odds_dir).resolve()
    p = base.joinpath(*parts).resolve()
    if p != base and base not in p.parents:
        raise ValueError(f"refusing to write odds data outside {base}: {p}")
    return p


def _write_json(odds_dir: Path, rel: str, obj) -> Path:
    p = _odds_path(odds_dir, *Path(rel).parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(p)
    return p


def _safe_name(s) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s))


# ---------------------------------------------------------------- HTTP client

Transport = Callable[[str, float], tuple[int, bytes, dict]]


def urllib_transport(url: str, timeout: float = 30.0) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": "lolworlds/0.1", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), dict(r.headers.items())
    except urllib.error.HTTPError as e:
        body = e.read() if e.fp is not None else b""
        return e.code, body, dict(e.headers.items()) if e.headers else {}


def _retry_after(headers: dict) -> float | None:
    for k, v in (headers or {}).items():
        if k.lower() == "retry-after":
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
    return None


class OddsPapiClient:
    """Throttled GETs with exponential backoff. The key never appears in logs or errors."""

    def __init__(self, key: str, *, transport: Transport = urllib_transport, sleep=time.sleep,
                 clock=time.monotonic, min_interval: float = 1.5, max_retries: int = 5,
                 backoff: float = 2.0, max_backoff: float = 120.0, max_requests: int | None = None,
                 base: str = API_BASE, log=print):
        self.key, self.transport, self.sleep, self.clock = key, transport, sleep, clock
        self.min_interval, self.max_retries = min_interval, max_retries
        self.backoff, self.max_backoff, self.max_requests = backoff, max_backoff, max_requests
        self.base, self.log = base.rstrip("/"), log
        self.requests = 0
        self._last: float | None = None

    def url(self, kind: str, **kw) -> str:
        path, params = request_spec(kind, **kw)
        return f"{self.base}{path}?{urllib.parse.urlencode({**params, 'apiKey': self.key}, safe=',')}"

    def _redact(self, text: str) -> str:
        return text.replace(self.key, "***") if self.key else text

    def _throttle(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def get(self, kind: str, **kw):
        """Parsed JSON, or None for 404. Retries 429/5xx/network errors."""
        url = self.url(kind, **kw)
        for attempt in range(self.max_retries + 1):
            if self.max_requests is not None and self.requests >= self.max_requests:
                raise BudgetExhausted(f"request budget of {self.max_requests} reached")
            self._throttle()
            self.requests += 1
            try:
                status, body, headers = self.transport(url, 30.0)
                why = f"HTTP {status}"
            except OSError as e:  # URLError, timeouts, resets
                status, body, headers, why = None, b"", {}, f"network error ({type(e).__name__})"
            if status == 200:
                try:
                    return json.loads(body)
                except ValueError:
                    raise OddsApiError(f"{kind}: response is not JSON") from None
            if status == 404:
                return None
            snippet = self._redact(body[:300].decode("utf-8", "replace")) if body else ""
            if status in (401, 403):
                raise OddsApiError(f"{kind}: HTTP {status} (invalid key or endpoint not in plan) {snippet}")
            if status is not None and status != 429 and status < 500:
                raise OddsApiError(f"{kind}: HTTP {status} {snippet}")
            if attempt == self.max_retries:
                raise OddsApiError(f"{kind}: giving up after {attempt + 1} attempts ({why})")
            wait = min(self.max_backoff, self.backoff * 2 ** attempt)
            ra = _retry_after(headers)
            if ra is not None:
                wait = min(max(wait, ra), 900.0)
            self.log(f"  {kind}: {why}; retry {attempt + 1}/{self.max_retries} in {wait:.0f}s")
            self.sleep(wait)
        raise AssertionError("unreachable")


# ---------------------------------------------------------------- parsing

def _ts(v) -> pd.Timestamp | None:
    """ISO string or epoch (s or ms) -> naive UTC Timestamp (ChainCC dates are naive UTC)."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v == "":
        return None
    try:
        if isinstance(v, (int, float)) or (isinstance(v, str) and re.fullmatch(r"\d+(\.\d+)?", v)):
            x = float(v)
            t = pd.Timestamp(x, unit="ms" if x > 1e11 else "s", tz="UTC")
        else:
            t = pd.Timestamp(v)
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return None
    return None if pd.isna(t) else t.tz_localize(None)


def _price(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 1.0 else None


def _records(resp) -> list[dict]:
    if isinstance(resp, list):
        return [r for r in resp if isinstance(r, dict)]
    if isinstance(resp, dict):
        for k in RECORD_KEYS:
            v = resp.get(k)
            if isinstance(v, list):
                return [r for r in v if isinstance(r, dict)]
            if isinstance(v, dict):
                inner = _records(v)
                if inner:
                    return inner
    return []


def _field(rec: dict, fields: dict, name: str):
    for k in fields[name]:
        v = rec.get(k)
        if v not in (None, ""):
            return v
    return None


def _best_of(rec: dict, *texts) -> int | None:
    v = _field(rec, FIXTURE_FIELDS, "best_of")
    if v is not None:
        m = re.search(r"(\d+)", str(v))
        if m and int(m.group(1)) in (1, 3, 5, 7):
            return int(m.group(1))
    for t in texts:
        m = re.search(r"\bbo\s*([1357])\b", str(t or ""), re.I)
        if m:
            return int(m.group(1))
    return None


def league_of(text: str) -> str | None:
    text = str(text or "")
    if TOURNAMENT_EXCLUDE.search(text):
        return None
    for code, pat in TOURNAMENT_PATTERNS.items():
        if re.search(pat, text, re.I):
            return code
    return None


def parse_tournaments(resp) -> list[dict]:
    out = []
    for r in _records(resp):
        tid = _field(r, TOURNAMENT_FIELDS, "id")
        if tid is None:
            continue
        name = str(_field(r, TOURNAMENT_FIELDS, "name") or "")
        cat = str(_field(r, TOURNAMENT_FIELDS, "category") or "")
        out.append({"id": str(tid), "name": name, "league": league_of(f"{name} {cat}")})
    return out


def select_tournaments(tournaments: list[dict]) -> list[dict]:
    return [t for t in tournaments if t["league"]]


def parse_fixtures(resp, tournament: dict | None = None) -> list[dict]:
    tournament = tournament or {}
    out = []
    for r in _records(resp):
        fid = _field(r, FIXTURE_FIELDS, "id")
        if fid is None:
            continue
        tname = str(_field(r, FIXTURE_FIELDS, "tournament") or tournament.get("name") or "")
        out.append({
            "fixture_id": str(fid),
            "tournament_id": str(_field(r, FIXTURE_FIELDS, "tournament_id") or tournament.get("id") or ""),
            "tournament": tname,
            "league": tournament.get("league") or league_of(tname),
            "start_time": _ts(_field(r, FIXTURE_FIELDS, "start")),
            "team1": _field(r, FIXTURE_FIELDS, "team1"),
            "team2": _field(r, FIXTURE_FIELDS, "team2"),
            "best_of": _best_of(r, _field(r, FIXTURE_FIELDS, "name"), tname),
        })
    return out


def parse_historical(resp, books=None) -> dict[str, dict[str, list[tuple[pd.Timestamp, float]]]]:
    """{book: {"team1": [(createdAt, price)], "team2": [...]}} for the match-winner market.

    Books without valid snapshots for both outcomes are dropped.
    """
    bms = resp.get("bookmakers") if isinstance(resp, dict) else None
    if bms is None and isinstance(resp, dict) and isinstance(resp.get("data"), dict):
        bms = resp["data"].get("bookmakers")
    out = {}
    for slug, bm in (bms or {}).items() if isinstance(bms, dict) else ():
        if books and slug not in books:
            continue
        try:
            outcomes = bm["markets"][MARKET_MATCH_WINNER]["outcomes"]
        except (KeyError, TypeError):
            continue
        sides = {}
        for side, oid in (("team1", OUTCOME_TEAM1), ("team2", OUTCOME_TEAM2)):
            players = (outcomes.get(oid) or {}).get("players") or {}
            snaps = players.get(PLAYER_KEY)
            if snaps is None and players:
                snaps = next(iter(players.values()))
            if isinstance(snaps, dict):
                snaps = list(snaps.values())
            rows = []
            for s in snaps or []:
                if not isinstance(s, dict):
                    continue
                t, p = _ts(s.get("createdAt")), _price(s.get("price"))
                if t is not None and p is not None:
                    rows.append((t, p))
            sides[side] = rows
        if sides["team1"] and sides["team2"]:
            out[slug] = sides
    return out


def closing_price(snaps, start: pd.Timestamp) -> tuple[pd.Timestamp, float] | None:
    """Last snapshot strictly before the scheduled start (list order breaks timestamp ties)."""
    best = None
    for t, p in snaps:
        if t < start and (best is None or t >= best[0]):
            best = (t, p)
    return best


def closing_line(book_snaps: dict, start: pd.Timestamp) -> dict | None:
    c1, c2 = closing_price(book_snaps["team1"], start), closing_price(book_snaps["team2"], start)
    if c1 is None or c2 is None:
        return None
    return {"price1": c1[1], "price2": c2[1], "stale_hours": (start - min(c1[0], c2[0])).total_seconds() / 3600}


def devig(prices, method: str = "proportional") -> np.ndarray:
    """Margin-free probabilities from decimal odds."""
    q = 1 / np.asarray(prices, dtype=float)
    if method == "proportional":
        return q / q.sum()
    if method == "power":
        k = brentq(lambda k: (q ** k).sum() - 1, 1e-3, 1e3, xtol=1e-12)
        p = q ** k
        return p / p.sum()
    raise ValueError(f"unknown de-vig method {method!r}")


def game_prob_from_series(p_ser: float, best_of: int) -> float:
    """Per-game p whose iid best-of-N series probability is p_ser."""
    if best_of == 1:
        return float(p_ser)
    p_ser = float(np.clip(p_ser, 1e-9, 1 - 1e-9))
    return float(brentq(lambda p: p_series(p, int(best_of)) - p_ser, 1e-12, 1 - 1e-12, xtol=1e-14))


# ---------------------------------------------------------------- fetch

def _windows(start: dt.date, end: dt.date, days: int = FIXTURE_WINDOW_DAYS):
    d = start
    while d <= end:
        e = min(end, d + dt.timedelta(days=days - 1))
        yield d, e
        d = e + dt.timedelta(days=1)


def read_index(odds_dir: Path = ODDS_DIR) -> pd.DataFrame:
    p = Path(odds_dir) / "index.csv"
    if not p.exists():
        return pd.DataFrame(columns=INDEX_COLUMNS)
    idx = pd.read_csv(p, dtype={"fixture_id": str, "tournament_id": str, "books": str}, keep_default_na=False,
                      na_values={"best_of": [""], "start_time": [""]})
    idx["start_time"] = pd.to_datetime(idx["start_time"], errors="coerce")
    idx["best_of"] = pd.to_numeric(idx["best_of"], errors="coerce").astype("Int64")
    return idx


def _books_in(raw_path: Path, books) -> str:
    try:
        return ",".join(sorted(parse_historical(json.loads(raw_path.read_text(encoding="utf-8")), books)))
    except (OSError, ValueError):
        return ""


def fetch_odds(client: OddsPapiClient, *, start: dt.date, end: dt.date, books=DEFAULT_BOOKS,
               tournament_ids=None, sport_id=LOL_SPORT_ID, odds_dir: Path = ODDS_DIR,
               list_only: bool = False, refetch_missing: bool = False, now: pd.Timestamp | None = None,
               log=print) -> pd.DataFrame:
    """List fixtures, cache historical odds per fixture, write data/odds/index.csv."""
    books = tuple(books)
    request_spec("historical-odds", fixture_id="0", books=books)  # validates the book count
    now = now if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    odds_dir = Path(odds_dir)
    fixtures: dict[str, dict] = {}
    statuses: dict[str, str] = {}
    try:
        if tournament_ids:
            tours = [{"id": str(t), "name": "", "league": None} for t in tournament_ids]
        else:
            resp = client.get("tournaments", sport_id=sport_id)
            _write_json(odds_dir, "listings/tournaments.json", resp)
            tours = select_tournaments(parse_tournaments(resp))
            log(f"tournaments: {len(tours)} relevant ({', '.join(sorted({t['league'] for t in tours}))})")
        for t in tours:
            for d0, d1 in _windows(start, end):
                resp = client.get("fixtures", sport_id=sport_id, tournament_id=t["id"], start=d0, end=d1)
                if resp is None:
                    continue
                _write_json(odds_dir, f"listings/fixtures_{_safe_name(t['id'])}_{d0}_{d1}.json", resp)
                for f in parse_fixtures(resp, t):
                    fixtures[f["fixture_id"]] = f
        log(f"fixtures listed: {len(fixtures)}")
        raw_dir = _odds_path(odds_dir, "raw")
        todo = sorted(fixtures.values(), key=lambda f: (f["start_time"] is None, f["start_time"] or now))
        for f in todo:
            fid = f["fixture_id"]
            raw = raw_dir / f"{_safe_name(fid)}.json"
            missing = raw_dir / f"{_safe_name(fid)}.missing"
            if raw.exists():
                statuses[fid] = "cached"
            elif missing.exists() and not refetch_missing:
                statuses[fid] = "missing"
            elif f["start_time"] is None or f["start_time"] >= now:
                statuses[fid] = "future"
            elif list_only:
                statuses[fid] = "listed"
            else:
                statuses[fid] = "pending"
        pending = [f for f in todo if statuses[f["fixture_id"]] == "pending"]
        log(f"historical odds to fetch: {len(pending)} (cached: {sum(s == 'cached' for s in statuses.values())})")
        for i, f in enumerate(pending, 1):
            fid = f["fixture_id"]
            try:
                resp = client.get("historical-odds", fixture_id=fid, books=books)
            except BudgetExhausted:
                raise
            except OddsApiError as e:
                if "HTTP 401" in str(e) or "HTTP 403" in str(e):
                    raise
                log(f"  fixture {fid}: {e}")
                statuses[fid] = "error"
                continue
            if resp is None:
                _odds_path(odds_dir, "raw").mkdir(parents=True, exist_ok=True)
                _odds_path(odds_dir, "raw", f"{_safe_name(fid)}.missing").write_text("404\n", encoding="utf-8")
                statuses[fid] = "missing"
            else:
                _write_json(odds_dir, f"raw/{_safe_name(fid)}.json", resp)
                statuses[fid] = "fetched"
            if i % 25 == 0:
                log(f"  {i}/{len(pending)} fetched ({client.requests} requests so far)")
    except BudgetExhausted as e:
        log(f"stopping: {e}; rerun to continue (cached fixtures are skipped)")
    finally:
        idx = _write_index(odds_dir, fixtures, statuses, books, now)
    log(f"wrote {_odds_path(odds_dir, 'index.csv')} ({len(idx)} fixtures; {client.requests} requests this run)")
    return idx


def _write_index(odds_dir: Path, fixtures: dict, statuses: dict, books, now) -> pd.DataFrame:
    rows = []
    raw_dir = _odds_path(odds_dir, "raw")
    for fid, f in fixtures.items():
        st = statuses.get(fid, "pending")
        raw = raw_dir / f"{_safe_name(fid)}.json"
        rows.append({**f, "status": st, "books": _books_in(raw, books) if raw.exists() else "",
                     "fetched_at": now.isoformat() if st == "fetched" else ""})
    new = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    old = read_index(odds_dir)
    old = old[~old.fixture_id.isin(new.fixture_id)]
    parts = [d for d in (old, new) if not d.empty]
    idx = pd.concat(parts, ignore_index=True) if parts else new
    if len(idx):
        idx["start_time"] = pd.to_datetime(idx["start_time"], errors="coerce")
        idx = idx.sort_values(["start_time", "fixture_id"], na_position="last")
    p = _odds_path(odds_dir, "index.csv")
    p.parent.mkdir(parents=True, exist_ok=True)
    out = idx.copy()
    if len(out):
        out["start_time"] = out["start_time"].map(lambda t: t.isoformat() if pd.notna(t) else "")
    out.to_csv(p, index=False, columns=INDEX_COLUMNS)
    return idx.reset_index(drop=True)


# ---------------------------------------------------------------- matching

STRIP_TOKENS = {"esports", "esport", "gaming", "team", "club", "lol", "gg"}
# normalised abbreviation -> normalised ChainCC-style name
TEAM_ALIASES = {
    "blg": "bilibiligaming", "tes": "topesports", "jdg": "jdgaming", "edg": "edwardgaming",
    "ig": "invictusgaming", "wbg": "weibogaming", "al": "anyoneslegend", "nip": "ninjasinpyjamas",
    "omg": "ohmygod", "fpx": "funplusphoenix", "rng": "royalnevergiveup", "ra": "rareatom",
    "up": "ultraprime", "tt": "thundertalkgaming", "hle": "hanwhalifeesports", "hanwha": "hanwhalifeesports",
    "dk": "dpluskia", "dplus": "dpluskia", "gen": "geng", "kt": "ktrolster", "ns": "nongshimredforce",
    "bfx": "bnkfearx", "fearx": "bnkfearx", "fnc": "fnatic", "mkoi": "movistarkoi", "koi": "movistarkoi",
    "kc": "karminecorp", "th": "teamheretics", "gx": "giantx", "vit": "teamvitality", "vitality": "teamvitality",
    "sk": "skgaming", "navi": "natusvincere", "tl": "teamliquid", "c9": "cloud9", "fly": "flyquest",
    "100t": "100thieves", "sr": "shopifyrebellion", "dig": "dignitas", "psg": "psgtalon",
    "cfo": "ctbcflyingoyster", "gam": "gamesports", "tsw": "teamsecretwhales", "dcg": "deepcrossgaming",
    "mvk": "mvkesports", "vks": "vivokeydstars", "keyd": "vivokeydstars", "pain": "paingaming",
    "lev": "leviatan", "furia": "furia", "loud": "loud", "red": "redcanids", "fur": "furia",
}


def team_keys(name) -> set[str]:
    if name is None or (not isinstance(name, str) and pd.isna(name)):
        return set()
    toks = [_norm(t) for t in re.split(r"[\s\-_/|]+", str(name))]
    toks = [t for t in toks if t]
    keys = {"".join(toks), "".join(t for t in toks if t not in STRIP_TOKENS)}
    keys |= {TEAM_ALIASES[k] for k in list(keys) if k in TEAM_ALIASES}
    return {k for k in keys if k}


def same_team(a, b) -> bool:
    """Fuzzy team-name equality: `ingame._same_name` over normalised names, suffix-stripped names and aliases."""
    ka, kb = team_keys(a), team_keys(b)
    return any(_same_name(x, y) for x in ka for y in kb)


def _any_same(name, names) -> bool:
    return any(same_team(name, n) for n in names)


def series_table(g: pd.DataFrame, leagues=RELEVANT_LEAGUES) -> tuple[pd.DataFrame, pd.Series]:
    """ChainCC series in the relevant leagues, plus game_id -> series id.

    The returned table carries no outcome columns. best_of is the format,
    read from the longest win run (3 -> Bo5, 2 -> Bo3); it is symmetric in the
    two teams, so it can't reveal who won.
    """
    gr = g[g.league.isin(leagues)]
    s = data.series_from_games(gr)
    mx = np.maximum(s.a_wins, s.b_wins)
    s["best_of"] = np.select([mx >= 3, mx == 2], [5, 3], 1)
    s["sid"] = s.team_a.astype(str) + "|" + s.team_b.astype(str) + "|" + s.series_no.astype(str)
    gg = gr[["game_id", "date", "team_id_b", "team_id_r", "team_name_b", "team_name_r"]].copy()
    gg["team_a"] = np.where(gg.team_id_b < gg.team_id_r, gg.team_id_b, gg.team_id_r)
    gg["team_b"] = np.where(gg.team_id_b < gg.team_id_r, gg.team_id_r, gg.team_id_b)
    m = pd.merge_asof(gg.sort_values("date"), s[["team_a", "team_b", "start", "sid"]].sort_values("start"),
                      left_on="date", right_on="start", by=["team_a", "team_b"], direction="backward")
    long = pd.concat([m[["sid", "team_id_b", "team_name_b"]].set_axis(["sid", "tid", "name"], axis=1),
                      m[["sid", "team_id_r", "team_name_r"]].set_axis(["sid", "tid", "name"], axis=1)])
    names = long.dropna().groupby(["sid", "tid"]).name.agg(lambda x: tuple(sorted(set(map(str, x))))).to_dict()
    s["names_a"] = [names.get((sid, a), ()) for sid, a in zip(s.sid, s.team_a)]
    s["names_b"] = [names.get((sid, b), ()) for sid, b in zip(s.sid, s.team_b)]
    cols = ["sid", "team_a", "team_b", "start", "league", "best_of", "names_a", "names_b"]
    return s[cols].reset_index(drop=True), m.set_index("game_id").sid


def match_fixtures(fixtures: pd.DataFrame, series: pd.DataFrame, *, day_window: int = 1,
                   tie_hours: float = 3.0) -> pd.DataFrame:
    """Odds fixture -> ChainCC series by date (+-day_window days), team names and best-of.

    Only pre-match fields are read: never results. A fixture with several
    candidates takes the nearest start unless the runner-up is within
    `tie_hours` (ambiguous). Series claimed by two fixtures are dropped.
    `reversed` means fixture team1 is the series' team_b.
    """
    S = series[["sid", "start", "best_of", "names_a", "names_b"]]
    by_day: dict[pd.Timestamp, list] = {}
    for c in S.itertuples(index=False):
        by_day.setdefault(c.start.normalize(), []).append(c)
    rows = []
    for f in fixtures[["fixture_id", "start_time", "team1", "team2", "best_of"]].itertuples(index=False):
        row = {"fixture_id": f.fixture_id, "sid": None, "reversed": None, "day_offset": None,
               "hours_from_start": None, "status": "no_candidate"}
        if pd.isna(f.start_time):
            rows.append(row | {"status": "no_start_time"})
            continue
        day = f.start_time.normalize()
        hits = []
        for off in range(-day_window, day_window + 1):
            for c in by_day.get(day + pd.Timedelta(days=off), []):
                direct = _any_same(f.team1, c.names_a) and _any_same(f.team2, c.names_b)
                reverse = _any_same(f.team1, c.names_b) and _any_same(f.team2, c.names_a)
                if direct == reverse:
                    continue
                if pd.notna(f.best_of) and int(f.best_of) != int(c.best_of):
                    continue
                hits.append((abs((c.start - f.start_time).total_seconds()) / 3600, c.sid, reverse, off))
        hits.sort(key=lambda h: h[0])
        if hits and (len(hits) == 1 or hits[1][0] - hits[0][0] >= tie_hours):
            h = hits[0]
            row |= {"sid": h[1], "reversed": bool(h[2]), "day_offset": h[3], "hours_from_start": round(h[0], 2),
                    "status": "matched"}
        elif hits:
            row["status"] = "ambiguous"
        rows.append(row)
    out = pd.DataFrame(rows, columns=["fixture_id", "sid", "reversed", "day_offset", "hours_from_start", "status"])
    out["reversed"] = out["reversed"].astype(object)
    claimed = out.loc[out.status == "matched", "sid"].value_counts()
    dup = out.sid.isin(claimed[claimed > 1].index) & (out.status == "matched")
    out.loc[dup, ["sid", "reversed", "day_offset", "hours_from_start"]] = None
    out.loc[dup, "status"] = "duplicate"
    return out


# ---------------------------------------------------------------- closing table

def closing_table(index: pd.DataFrame, odds_dir: Path = ODDS_DIR, book: str = PRIMARY_BOOK) -> pd.DataFrame:
    """Per fixture: de-vigged closing probability for team1 (kept in memory, never written to reports)."""
    rows = []
    raw_dir = Path(odds_dir) / "raw"
    for r in index.itertuples(index=False):
        raw = raw_dir / f"{_safe_name(r.fixture_id)}.json"
        base = {"fixture_id": r.fixture_id, "start_time": r.start_time, "team1": r.team1, "team2": r.team2,
                "best_of": r.best_of, "league": r.league, "has_raw": raw.exists(), "has_book": False,
                "has_closing": False}
        if raw.exists() and pd.notna(r.start_time):
            try:
                parsed = parse_historical(json.loads(raw.read_text(encoding="utf-8")), [book])
            except ValueError:
                parsed = {}
            if book in parsed:
                base["has_book"] = True
                cl = closing_line(parsed[book], r.start_time)
                if cl is not None:
                    prices = [cl["price1"], cl["price2"]]
                    base |= {"has_closing": True, "p1_prop": devig(prices, "proportional")[0],
                             "p1_power": devig(prices, "power")[0],
                             "overround": float((1 / np.asarray(prices)).sum() - 1),
                             "stale_hours": cl["stale_hours"]}
        rows.append(base)
    cols = ["fixture_id", "start_time", "team1", "team2", "best_of", "league", "has_raw", "has_book",
            "has_closing", "p1_prop", "p1_power", "overround", "stale_hours"]
    return pd.DataFrame(rows).reindex(columns=cols)


# ---------------------------------------------------------------- metrics

def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _brier(y, p):
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def calibration_fit(p, y) -> dict | None:
    """Logistic recalibration y ~ a + b * logit(p): perfect calibration is a=0, b=1."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) < 10 or y.min() == y.max():
        return None
    X = np.column_stack([np.ones_like(p), logit(np.clip(p, 1e-6, 1 - 1e-6))])
    w = np.zeros(2)
    for _ in range(100):
        mu = expit(X @ w)
        H = X.T @ (X * (mu * (1 - mu))[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, X.T @ (y - mu))
        w += step
        if np.abs(step).max() < 1e-10:
            break
    if not np.isfinite(w).all() or np.abs(w).max() > 50:
        return None
    return {"intercept": float(w[0]), "slope": float(w[1])}


def reliability(p, y, bins: int = 5, min_n: int = 5) -> list[dict]:
    """Equal-width bins; means of bins with fewer than min_n items are suppressed
    (a one-item bin would expose a single match's market probability)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)[1:-1]
    idx = np.clip(np.digitize(p, edges, right=True), 0, bins - 1)
    out = []
    for b in range(bins):
        m = idx == b
        ok = m.sum() >= min_n
        out.append({"bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}", "n": int(m.sum()),
                    "pred": float(p[m].mean()) if ok else None, "actual": float(y[m].mean()) if ok else None})
    return out


def paired_bootstrap(loss_a, loss_b, clusters, draws: int, seed: int) -> dict:
    """Mean of loss_a - loss_b with a 95% percentile CI, resampling whole series."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    codes, _ = pd.factorize(pd.Series(clusters).astype(str))
    sums, cnt = np.bincount(codes, weights=d), np.bincount(codes)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (draws, len(sums)))
    stats = sums[idx].sum(1) / cnt[idx].sum(1)
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": float(d.mean()), "ci95": [float(lo), float(hi)], "share_below_0": float((stats < 0).mean())}


FORECASTERS = ("model", "market", "market_power", "blend")
COMPARISONS = (("model", "market"), ("blend", "market"), ("blend", "model"), ("market_power", "market"))


def evaluate(items: pd.DataFrame, *, bootstrap: int, seed: int, min_bin: int = 5) -> dict:
    """items: y, p_model, cluster, and p_market/p_market_power (NaN when uncovered)."""
    cov = items[items.p_market.notna()].copy()
    out = {"n_test": int(len(items)), "n_covered": int(len(cov)),
           "coverage": float(len(cov) / len(items)) if len(items) else None,
           "n_series_clusters": int(cov.cluster.nunique()),
           "model_log_loss_all_test": float(_ll(items.y, items.p_model).mean()) if len(items) else None,
           "model_log_loss_uncovered": (float(_ll(items.y[items.p_market.isna()],
                                                  items.p_model[items.p_market.isna()]).mean())
                                        if items.p_market.isna().any() else None)}
    if len(cov) == 0:
        return out | {"metrics": None, "paired": None, "reliability": None}
    cov["p_blend"] = 0.5 * cov.p_model + 0.5 * cov.p_market
    probs = {"model": cov.p_model, "market": cov.p_market, "market_power": cov.p_market_power,
             "blend": cov.p_blend}
    y = cov.y.to_numpy()
    out["metrics"] = {k: {"log_loss": float(_ll(y, p).mean()), "brier": float(_brier(y, p).mean()),
                          "accuracy": float(((p.to_numpy() > 0.5) == y).mean()),
                          "calibration": calibration_fit(p, y)} for k, p in probs.items()}
    out["paired"] = {f"{a}_minus_{b}": {
        "log_loss": paired_bootstrap(_ll(y, probs[a]), _ll(y, probs[b]), cov.cluster, bootstrap, seed),
        "brier": paired_bootstrap(_brier(y, probs[a]), _brier(y, probs[b]), cov.cluster, bootstrap, seed),
    } for a, b in COMPARISONS}
    out["reliability"] = {k: reliability(p, y, min_n=min_bin) for k, p in probs.items() if k != "market_power"}
    return out


# ---------------------------------------------------------------- bench

def model_test_items(snap: Path) -> dict:
    """The model's pre-game probabilities on fit_model's held-out sets.

    Series: 2025-26 international Bo3/Bo5 (`_intl_series`, `_series_prob` with
    the validation-chosen extra_sd). Games: 2025-26 cross-league games, calibrated.
    """
    from .cli import _intl_series, _series_prob, _split, fit_model
    from .ratings import RegionElo

    model, g, rep, _ = fit_model(snap, verbose=False, retune=False)
    p_raw = RegionElo(model.params).run(g)  # deterministic: identical to fit_model's walk-forward
    a, b = model.calib
    p_cal = expit(a + b * logit(p_raw))
    intl, _, test = _split(g)
    ser = _intl_series(g, p_raw, model.params.side)
    st = ser[ser.start.dt.year >= 2025].copy()
    st["p_model"] = _series_prob(model, st.d.values, st.best_of.values, rep["extra_sd"])
    ll_check = float(_ll(st.y, st.p_model).mean())
    expected = rep["test_series_intl"]["with_extra_noise"]
    if abs(ll_check - expected) > 1e-9:
        raise RuntimeError(f"series test set differs from fit_model ({ll_check} vs {expected})")
    m = intl & test
    games = g.loc[m, ["game_id", "date", "team_id_b", "team_id_r", "y"]].assign(p_model=p_cal[m])
    return {"games_all": g, "series": st[["team_a", "team_b", "start", "best_of", "y", "p_model"]],
            "games": games, "meta": {"snapshot": snap.name, "extra_sd": rep["extra_sd"],
                                     "fit_model_series_log_loss": expected,
                                     "fit_model_games_log_loss": rep["test_games_intl"]["region_elo_calibrated"]}}


def run_bench(snap: Path | None = None, *, odds_dir: Path = ODDS_DIR, out_dir: Path = REPORTS,
              book: str = PRIMARY_BOOK, bootstrap: int = 2000, seed: int = 20261030, items: dict | None = None,
              log=print, closing: pd.DataFrame | None = None, source: str | None = None) -> dict:
    """`closing`: a ready-made closing table (same columns as `closing_table`) from another
    source, e.g. prediction markets; `source` names the report (odds_benchmark_<source>)."""
    odds_dir = Path(odds_dir)
    if closing is None:
        idx = read_index(odds_dir)
        if idx.empty:
            raise SystemExit(f"no odds index at {odds_dir / 'index.csv'}; run `lolworlds odds-fetch` first")
    items = items if items is not None else model_test_items(snap)
    g = items["games_all"]
    S, game_sid = series_table(g)
    ct = closing if closing is not None else closing_table(idx, odds_dir, book)
    snap_end = g.date.max()
    usable = ct[ct.has_closing & (ct.start_time <= snap_end + pd.Timedelta(days=1))]
    matches = match_fixtures(usable, S)
    matches.merge(ct[["fixture_id", "start_time", "team1", "team2", "league"]], on="fixture_id") \
        .to_csv(_odds_path(odds_dir, "matches.csv"), index=False)
    log(f"match rate: {int((matches.status == 'matched').sum())}/{len(usable)} fixtures with a {book} closing line")

    mk = matches[matches.status == "matched"].merge(usable, on="fixture_id")
    mk = mk.merge(S[["sid", "best_of"]].rename(columns={"best_of": "series_bo"}), on="sid")
    flip = mk.reversed.astype(bool).to_numpy()
    mk["pa_prop"] = np.where(flip, 1 - mk.p1_prop, mk.p1_prop)
    mk["pa_power"] = np.where(flip, 1 - mk.p1_power, mk.p1_power)
    mk["bo"] = pd.to_numeric(mk.best_of, errors="coerce").fillna(mk.series_bo).astype(int)
    market = mk.set_index("sid")[["pa_prop", "pa_power", "bo"]]

    st = items["series"].merge(S[["sid", "team_a", "team_b", "start"]], on=["team_a", "team_b", "start"], how="left")
    st = st.join(market, on="sid")
    series_items = pd.DataFrame({"y": st.y.to_numpy(), "p_model": st.p_model.to_numpy(),
                                 "p_market": st.pa_prop.to_numpy(), "p_market_power": st.pa_power.to_numpy(),
                                 "cluster": st.sid.fillna("unmatched").to_numpy()})

    gm = items["games"].copy()
    gm["sid"] = gm.game_id.map(game_sid)
    gm = gm.join(market, on="sid")
    a_is_blue = (gm.sid.str.split("|").str[0] == gm.team_id_b.astype(str)).to_numpy()
    pg = {}
    for col in ("pa_prop", "pa_power"):
        game_a = np.array([game_prob_from_series(p, bo) if pd.notna(p) else np.nan
                           for p, bo in zip(gm[col], gm.bo.fillna(1))])
        pg[col] = np.where(a_is_blue, game_a, 1 - game_a)
    game_items = pd.DataFrame({"y": gm.y.to_numpy(), "p_model": gm.p_model.to_numpy(), "p_market": pg["pa_prop"],
                               "p_market_power": pg["pa_power"],
                               "cluster": gm.sid.fillna(gm.game_id.astype(str)).to_numpy()})

    status_counts = {k: int(v) for k, v in matches.status.value_counts().items()}
    by_league = (matches.merge(usable[["fixture_id", "league"]], on="fixture_id")
                 .assign(league=lambda d: d.league.replace("", "unknown").fillna("unknown"),
                         ok=lambda d: d.status == "matched")
                 .groupby("league").ok.agg(["size", "sum"]))
    report = {
        "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "snapshot": items["meta"].get("snapshot"), "book": book,
        "methods": {
            "closing_line": "per outcome, last snapshot strictly before the scheduled start",
            "devig": "proportional (headline); power as sensitivity (market_power)",
            "blend": "linear pool, 0.5 * model + 0.5 * proportional market",
            "games": "series closing probability inverted to a per-game probability via p_series (iid games)",
            "bootstrap": f"paired, resampling whole series, {bootstrap} draws, seed {seed}",
            "matching": "date +-1 day, fuzzy team names, best-of when the fixture states it; never results",
        },
        "model_reference": items["meta"],
        "fixtures": {
            "in_index": int(len(ct)), "with_raw_odds": int(ct.has_raw.sum()),
            "with_book": int(ct.has_book.sum()), "with_closing_line": int(ct.has_closing.sum()),
            "within_snapshot_range": int(len(usable)),
            "matched": status_counts.get("matched", 0),
            "match_rate": (status_counts.get("matched", 0) / len(usable)) if len(usable) else None,
            "status_counts": status_counts,
            "match_rate_by_league": {k: {"n": int(r["size"]), "matched": int(r["sum"])} for k, r in by_league.iterrows()},
            "overround_mean": float(usable.overround.mean()) if len(usable) else None,
            "overround_median": float(usable.overround.median()) if len(usable) else None,
            "closing_staleness_hours_median": float(usable.stale_hours.median()) if len(usable) else None,
        },
        "series_intl_test": evaluate(series_items, bootstrap=bootstrap, seed=seed),
        "games_intl_test": evaluate(game_items, bootstrap=bootstrap, seed=seed),
    }
    name = f"odds_benchmark_{source}" if source else "odds_benchmark"
    write_report(report, out_dir, name)
    log(f"wrote {Path(out_dir) / (name + '.md')} and .json")
    return report


# ---------------------------------------------------------------- report

def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def _f(x, nd=4):
    return "n/a" if x is None else f"{x:.{nd}f}"


def markdown_report(rep: dict) -> str:
    fx = rep["fixtures"]
    lines = [
        "# Bookmaker closing-line benchmark",
        "",
        f"Snapshot `{rep['snapshot']}`, book `{rep['book']}`, generated {rep['generated']}.",
        "",
        "> Derived statistics only. Raw prices are stored under `data/odds/` (gitignored) "
        "and must not be redistributed (OddsPapi terms).",
        "",
        "## Odds coverage and matching",
        "",
        f"- fixtures in index: {fx['in_index']}; with raw odds: {fx['with_raw_odds']}; "
        f"with `{rep['book']}`: {fx['with_book']}; with a closing line: {fx['with_closing_line']}",
        f"- matched to ChainCC series: {fx['matched']}/{fx['within_snapshot_range']} "
        f"(match rate {_f(fx['match_rate'], 3)}); outcomes: "
        + ", ".join(f"{k} {v}" for k, v in sorted(fx["status_counts"].items())),
        f"- mean overround {_f(fx['overround_mean'])}; median closing staleness "
        f"{_f(fx['closing_staleness_hours_median'], 2)} h",
        "",
        "| league | fixtures | matched |", "|---|---|---|",
        *[f"| {k} | {v['n']} | {v['matched']} |" for k, v in sorted(fx["match_rate_by_league"].items())],
        "",
    ]
    for key, title in (("series_intl_test", "Held-out 2025-26 international series"),
                       ("games_intl_test", "Held-out 2025-26 cross-league games")):
        s = rep[key]
        lines += [f"## {title}", "",
                  f"Coverage: {s['n_covered']}/{s['n_test']} test items have a closing line "
                  f"({_f(s['coverage'], 3)}), in {s['n_series_clusters']} series. "
                  f"Model log-loss on the full test set {_f(s['model_log_loss_all_test'])}, "
                  f"on uncovered items {_f(s['model_log_loss_uncovered'])}.", ""]
        if not s["metrics"]:
            lines += ["No covered items.", ""]
            continue
        lines += ["| forecaster | log-loss | Brier | accuracy | cal. intercept | cal. slope |",
                  "|---|---|---|---|---|---|"]
        for k, m in s["metrics"].items():
            c = m["calibration"] or {}
            lines.append(f"| {k} | {_f(m['log_loss'])} | {_f(m['brier'])} | {_f(m['accuracy'], 3)} | "
                         f"{_f(c.get('intercept'), 3)} | {_f(c.get('slope'), 3)} |")
        lines += ["", "Paired differences (negative = first forecaster better), 95% series-bootstrap CI:", "",
                  "| comparison | Δ log-loss | CI | Δ Brier | CI |", "|---|---|---|---|---|"]
        for k, d in s["paired"].items():
            ll, br = d["log_loss"], d["brier"]
            lines.append(f"| {k.replace('_minus_', ' − ')} | {ll['mean']:+.4f} | [{ll['ci95'][0]:+.4f}, "
                         f"{ll['ci95'][1]:+.4f}] | {br['mean']:+.4f} | [{br['ci95'][0]:+.4f}, {br['ci95'][1]:+.4f}] |")
        lines += ["", "Reliability (bins with < 5 items are suppressed):", "",
                  "| bin | " + " | ".join(f"{k} n / pred / actual" for k in s["reliability"]) + " |",
                  "|---|" + "---|" * len(s["reliability"])]
        for i, b in enumerate(next(iter(s["reliability"].values()))):
            cells = [f"{r[i]['n']} / {_f(r[i]['pred'], 3)} / {_f(r[i]['actual'], 3)}"
                     for r in s["reliability"].values()]
            lines.append(f"| {b['bin']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Method", ""] + [f"- **{k}**: {v}" for k, v in rep["methods"].items()] + [
        "- Proportional de-vigging is the headline because it is the standard, assumption-light choice; "
        "the power method shades longshots more (favourite-longshot bias) and is shown as `market_power`.",
        "- Game-level market probabilities are pre-series; the model's in-series games use ratings updated "
        "by earlier games of the series.", ""]
    return "\n".join(lines)


def write_report(rep: dict, out_dir: Path = REPORTS, name: str = "odds_benchmark") -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = _clean(rep)
    (out_dir / f"{name}.json").write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    (out_dir / f"{name}.md").write_text(markdown_report(rep), encoding="utf-8")
