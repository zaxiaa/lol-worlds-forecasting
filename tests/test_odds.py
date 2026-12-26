"""OddsPapi integration: everything runs against mocked HTTP, never the network."""
import datetime as dt
import json
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lolworlds import odds
from lolworlds.series import p_series

ROOT = Path(__file__).resolve().parents[1]
KEY = "SECRET-KEY-123"
# distinctive prices so leaks are easy to grep for
PRICES = {"fx-1001": (1.737, 2.161), "fx-1002": (2.389, 1.571), "fx-1003": (1.293, 3.617)}
LATE = (1.011, 9.777)  # after kickoff: must never be chosen as the closing price


# ---------------------------------------------------------------- mocked API

def _hist(p1, p2, start):
    t = pd.Timestamp(start)
    snaps = lambda first, close, late: [
        {"createdAt": (t - pd.Timedelta(hours=30)).isoformat() + "Z", "price": first},
        {"createdAt": int((t - pd.Timedelta(minutes=10)).timestamp() * 1000), "price": close},
        {"createdAt": (t + pd.Timedelta(minutes=20)).isoformat() + "Z", "price": late},
    ]
    market = {"outcomes": {"171": {"players": {"0": snaps(1.9, p1, LATE[0])}},
                           "172": {"players": {"0": snaps(1.9, p2, LATE[1])}}}}
    return {"fixtureId": "x", "bookmakers": {"pinnacle": {"markets": {"171": market}},
                                             "bet365": {"markets": {"999": {}}}}}


TOURNAMENTS = {"data": [
    {"tournamentId": 2450, "tournamentName": "World Championship", "categoryName": "League of Legends"},
    {"tournamentId": 77, "tournamentName": "LCK Challengers League", "categoryName": "League of Legends"},
    {"tournamentId": 2460, "tournamentName": "Some CS2 Cup", "categoryName": "Counter-Strike"},
]}
FIXTURES = [
    {"fixtureId": "fx-1001", "participant1Name": "T1", "participant2Name": "G2 Esports",
     "startTime": "2025-10-15T10:00:00Z", "tournamentId": 2450},
    {"fixtureId": "fx-1002", "participant1Name": "BLG", "participant2Name": "Gen.G Esports",
     "startTime": int(pd.Timestamp("2025-11-01T08:00:00Z").timestamp()), "tournamentId": 2450, "bestOf": "BO5"},
    {"fixtureId": "fx-1003", "participant1Name": "Team Liquid Honda", "participant2Name": "HLE",
     "startTime": "2025-10-16T06:00:00Z", "tournamentId": 2450},
    {"fixtureId": "fx-1004", "participant1Name": "Fnatic", "participant2Name": "Rogue",
     "startTime": "2025-10-17T06:00:00Z", "tournamentId": 2450},
    {"fixtureId": "fx-1005", "participant1Name": "T1", "participant2Name": "KT Rolster",
     "startTime": "2025-11-29T06:00:00Z", "tournamentId": 2450},  # after `now`: not fetched
]
STARTS = {f["fixtureId"]: odds._ts(f["startTime"]) for f in FIXTURES}


class FakeAPI:
    def __init__(self):
        self.calls = []

    def __call__(self, url, timeout):
        u = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        assert q.pop("apiKey") == KEY
        path = u.path.rsplit("/", 1)[-1]
        self.calls.append((path, q))
        if path == "tournaments":
            return 200, json.dumps(TOURNAMENTS).encode(), {}
        if path == "fixtures":
            assert q["tournamentId"] == "2450"
            lo, hi = pd.Timestamp(q["from"]), pd.Timestamp(q["to"]) + pd.Timedelta(days=1)
            rows = [f for f in FIXTURES if lo <= STARTS[f["fixtureId"]] < hi]
            return 200, json.dumps({"data": rows}).encode(), {}
        if path == "historical-odds":
            assert q["bookmakers"] == "pinnacle,bet365"
            fid = q["fixtureId"]
            if fid not in PRICES:
                return 404, b'{"error": "not found"}', {}
            return 200, json.dumps(_hist(*PRICES[fid], STARTS[fid])).encode(), {}
        raise AssertionError(url)

    def hist_ids(self):
        return [q["fixtureId"] for p, q in self.calls if p == "historical-odds"]


def _client(api, **kw):
    clock = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        clock[0] += s
    c = odds.OddsPapiClient(KEY, transport=api, sleep=sleep, clock=lambda: clock[0], log=lambda *_: None, **kw)
    c.sleeps = sleeps
    return c


def _fetch(api, odds_dir, **kw):
    return odds.fetch_odds(_client(api, min_interval=0), start=dt.date(2025, 10, 1), end=dt.date(2025, 11, 30),
                           books=("pinnacle", "bet365"), odds_dir=odds_dir,
                           now=pd.Timestamp("2025-11-20"), log=lambda *_: None, **kw)


# ---------------------------------------------------------------- synthetic ChainCC

def _games():
    rows = []

    def series(tb, nb, tr, nr, start, ys, league="WLDs", cross=True):
        for i, y in enumerate(ys):
            rows.append({"game_id": f"{tb}-{tr}-{start}-{i}", "date": pd.Timestamp(start) + pd.Timedelta(hours=i),
                         "league": league, "year": 2025, "game_number": i + 1, "team_id_b": tb, "team_name_b": nb,
                         "team_id_r": tr, "team_name_r": nr, "y": y, "cross_league": cross})
    series("t1", "T1", "g2", "G2 Esports", "2025-10-15 10:05", [1, 1])
    series("gen", "Gen.G", "blg", "Bilibili Gaming", "2025-11-01 08:10", [1, 0, 1, 1])
    series("tl", "Team Liquid", "hle", "Hanwha Life Esports", "2025-10-16 06:02", [0])
    series("t1", "T1", "kt", "KT Rolster", "2025-07-01 08:00", [1, 0, 1], league="LCK", cross=False)
    g = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    g["date"] = g["date"].astype("datetime64[us]")
    return g


def _items(g):
    st = pd.DataFrame({"team_a": ["g2", "blg"], "team_b": ["t1", "gen"],
                       "start": pd.to_datetime(["2025-10-15 10:05", "2025-11-01 08:10"]).astype("datetime64[us]"),
                       "best_of": [3, 5], "y": [0, 0], "p_model": [0.35, 0.45]})
    gm = g[g.cross_league][["game_id", "date", "team_id_b", "team_id_r", "y"]].copy()
    gm["p_model"] = np.linspace(0.3, 0.7, len(gm))
    return {"games_all": g, "series": st, "games": gm, "meta": {"snapshot": "synthetic"}}


# ---------------------------------------------------------------- parsing + maths

def test_request_spec_and_url():
    path, q = odds.request_spec("historical-odds", fixture_id="fx-1", books=["pinnacle", "bet365"])
    assert path == "/historical-odds" and q == {"fixtureId": "fx-1", "bookmakers": "pinnacle,bet365"}
    with pytest.raises(ValueError):
        odds.request_spec("historical-odds", fixture_id="1", books=["a", "b", "c", "d"])
    url = odds.OddsPapiClient(KEY).url("historical-odds", fixture_id="fx-1", books=["pinnacle", "bet365"])
    assert url.startswith("https://api.oddspapi.io/v4/historical-odds?") and "bookmakers=pinnacle,bet365" in url
    assert f"apiKey={KEY}" in url


def test_parse_historical_and_closing_line():
    start = pd.Timestamp("2025-10-15 10:00")
    parsed = odds.parse_historical(_hist(1.737, 2.161, start))
    assert set(parsed) == {"pinnacle"}  # bet365 has no match-winner market
    assert [p for _, p in parsed["pinnacle"]["team1"]] == [1.9, 1.737, LATE[0]]
    cl = odds.closing_line(parsed["pinnacle"], start)
    assert (cl["price1"], cl["price2"]) == (1.737, 2.161)
    assert cl["stale_hours"] == pytest.approx(10 / 60)
    # wrapped in "data", invalid prices / times dropped, books filter
    resp = {"data": {"bookmakers": {"pinnacle": {"markets": {"171": {"outcomes": {
        "171": {"players": {"0": [{"createdAt": "bad", "price": 1.5}, {"createdAt": 1760515200000, "price": 1.0},
                                  {"createdAt": 1760515200000, "price": "1.8"}]}},
        "172": {"players": {"0": [{"createdAt": "2025-10-15T08:00:00Z", "price": 2.0}]}}}}}}}}}
    p = odds.parse_historical(resp, ["pinnacle"])
    assert p["pinnacle"]["team1"] == [(pd.Timestamp("2025-10-15 08:00"), 1.8)]
    assert odds.parse_historical(resp, ["bet365"]) == {}


def test_closing_price_selection():
    t = pd.Timestamp("2025-10-15 10:00")
    h = pd.Timedelta(hours=1)
    snaps = [(t - 2 * h, 1.9), (t - h, 1.8), (t + h / 12, 1.1), (t - 3 * h, 2.0), (t, 1.5)]
    assert odds.closing_price(snaps, t) == (t - h, 1.8)  # unordered list; at/after kickoff excluded
    assert odds.closing_price([(t - h, 1.8), (t - h, 1.7)], t) == (t - h, 1.7)  # tie: later in list
    assert odds.closing_price([(t, 1.5), (t + h, 1.4)], t) is None
    assert odds.closing_line({"team1": [(t - h, 1.8)], "team2": [(t + h, 2.0)]}, t) is None


def test_devig_maths():
    p = odds.devig([1.8, 2.1])
    assert p.sum() == pytest.approx(1) and p[0] == pytest.approx(2.1 / 3.9)
    pw = odds.devig([1.8, 2.1], "power")
    assert pw.sum() == pytest.approx(1) and pw[0] > p[0]  # power shades the longshot more
    k1, k2 = np.log(pw[0]) / np.log(1 / 1.8), np.log(pw[1]) / np.log(1 / 2.1)
    assert k1 == pytest.approx(k2) and k1 > 1  # one common exponent
    for m in ("proportional", "power"):
        assert odds.devig([1.9, 1.9], m) == pytest.approx([0.5, 0.5])
        assert odds.devig([1.5, 3.0], m) == pytest.approx([2 / 3, 1 / 3])  # no margin: both identity
    with pytest.raises(ValueError):
        odds.devig([1.8, 2.1], "shin")


def test_series_to_game_inversion():
    assert odds.game_prob_from_series(0.62, 1) == 0.62
    for bo in (3, 5):
        assert odds.game_prob_from_series(0.5, bo) == pytest.approx(0.5)
        for ps in (0.1, 0.62, 0.93):
            pg = odds.game_prob_from_series(ps, bo)
            assert float(p_series(pg, bo)) == pytest.approx(ps, abs=1e-10)
            assert abs(pg - 0.5) < abs(ps - 0.5)


def test_parse_listings_and_tournament_selection():
    tours = odds.parse_tournaments(TOURNAMENTS)
    assert [t["league"] for t in odds.select_tournaments(tours)] == ["WLDs"]
    fx = odds.parse_fixtures({"data": FIXTURES}, {"id": "2450", "name": "World Championship", "league": "WLDs"})
    assert fx[1]["start_time"] == pd.Timestamp("2025-11-01 08:00") and fx[1]["best_of"] == 5
    assert fx[0]["best_of"] is None and fx[0]["team2"] == "G2 Esports"
    cases = {"World Championship 2025": "WLDs", "Esports World Cup 2025": "EWC", "MSI 2025": "MSI",
             "First Stand": "FST", "LCK Cup": "LCK", "LCK Challengers League": None, "LCK CL": None,
             "LPL Split 2": "LPL", "LoL EMEA Championship": "LEC", "LCS Spring": "LCS", "LCP 2026": "LCP",
             "CBLOL Cup": "CBLOL", "Vietnam Championship Series": None, "LTA North": "LTA",
             "Worlds Qualifier": None, "LDL": None}
    assert {k: odds.league_of(k) for k in cases} == cases


def test_name_matching():
    same = [("Gen.G Esports", "Gen.G"), ("BLG", "Bilibili Gaming"), ("Team Liquid Honda", "Team Liquid"),
            ("LØS", "LOS"), ("HLE", "Hanwha Life Esports"), ("Top Esports", "TOP ESPORTS"), ("T1", "t1"),
            ("Anyone's Legend", "Anyones Legend"), ("Dplus KIA", "Dplus Kia")]
    differ = [("T1", "T1 Academy"), ("G2 Esports", "Gen.G"), ("KT Rolster", "T1"), ("Fnatic", "FlyQuest"),
              ("", "T1"), (None, "T1")]
    assert all(odds.same_team(a, b) for a, b in same)
    assert not any(odds.same_team(a, b) for a, b in differ)


def _S(rows):
    return pd.DataFrame(rows, columns=["sid", "start", "best_of", "names_a", "names_b"])


def _F(rows):
    f = pd.DataFrame(rows, columns=["fixture_id", "start_time", "team1", "team2", "best_of"])
    f["best_of"] = f["best_of"].astype("Int64")
    return f


def test_match_fixtures_date_names_best_of():
    T = pd.Timestamp
    S = _S([["A", T("2025-10-15 10:05"), 3, ("G2 Esports",), ("T1",)],
            ["B", T("2025-11-01 08:10"), 5, ("Bilibili Gaming",), ("Gen.G",)],
            ["C1", T("2025-10-20 10:00"), 1, ("Fnatic",), ("Cloud9",)],
            ["C2", T("2025-10-20 12:00"), 1, ("Fnatic",), ("Cloud9",)]])
    F = _F([["f1", T("2025-10-15 10:00"), "T1", "G2", None],          # reversed
            ["f2", T("2025-10-31 23:30"), "BLG", "Gen.G", 5],          # previous day, direct
            ["f3", T("2025-10-13 10:00"), "T1", "G2", None],           # 2 days off
            ["f4", T("2025-11-01 08:00"), "Gen.G", "BLG", 3],          # best-of mismatch
            ["f5", T("2025-10-20 11:00"), "Fnatic", "Cloud9", None],   # two candidates, equally near
            ["f6", T("2025-10-15 10:30"), "G2 Esports", "T1", 3],      # same series as f1 -> duplicate
            ["f7", pd.NaT, "T1", "G2", None]])
    m = odds.match_fixtures(F, S).set_index("fixture_id")
    assert m.status.to_dict() == {"f1": "duplicate", "f2": "matched", "f3": "no_candidate", "f4": "no_candidate",
                                  "f5": "ambiguous", "f6": "duplicate", "f7": "no_start_time"}
    assert m.loc["f2", "sid"] == "B" and m.loc["f2", "reversed"] is False and m.loc["f2", "day_offset"] == 1
    m1 = odds.match_fixtures(F[F.fixture_id == "f1"], S).iloc[0]
    assert m1.status == "matched" and m1.sid == "A" and m1.reversed is True
    # a clear nearest candidate resolves two same-day series
    m5 = odds.match_fixtures(_F([["f", T("2025-10-20 09:50"), "Fnatic", "Cloud9", None]]), S, tie_hours=1.5)
    assert m5.iloc[0].sid == "C1"


def test_series_table_never_uses_results():
    g = _games()
    S, game_sid = odds.series_table(g)
    assert not {"a_wins", "b_wins", "y", "games"} & set(S.columns)
    assert S.set_index("names_a").best_of.to_dict()[("Bilibili Gaming",)] == 5
    assert game_sid.nunique() == 4 and len(game_sid) == len(g)
    flipped = g.assign(y=1 - g.y)
    S2, sid2 = odds.series_table(flipped)
    pd.testing.assert_frame_equal(S, S2)
    F = _F([[fid, STARTS[fid], f["participant1Name"], f["participant2Name"], None]
            for f in FIXTURES for fid in [f["fixtureId"]]])
    pd.testing.assert_frame_equal(odds.match_fixtures(F, S), odds.match_fixtures(F, S2))


# ---------------------------------------------------------------- HTTP client

def test_client_throttle_retry_and_backoff():
    seq = [(429, b"", {"Retry-After": "7"}), (503, b"", {}), OSError("reset"), (200, b'{"ok": 1}', {})]

    def transport(url, timeout):
        r = seq.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    c = _client(transport, min_interval=0, backoff=2)
    assert c.get("tournaments") == {"ok": 1}
    assert c.sleeps == [7, 4, 8] and c.requests == 4
    # polite spacing between consecutive requests
    c = _client(lambda u, t: (200, b"[]", {}), min_interval=1.5)
    c.get("tournaments"), c.get("tournaments")
    assert c.sleeps == [1.5]
    # 404 is "no data", not an error
    assert _client(lambda u, t: (404, b"", {}), min_interval=0).get("tournaments") is None


def test_client_auth_errors_redact_key_and_budget():
    c = _client(lambda u, t: (401, f"bad key {KEY}".encode(), {}), min_interval=0)
    with pytest.raises(odds.OddsApiError) as e:
        c.get("tournaments")
    assert KEY not in str(e.value) and "401" in str(e.value) and c.requests == 1
    c = _client(lambda u, t: (500, b"", {}), min_interval=0, max_retries=2)
    with pytest.raises(odds.OddsApiError, match="giving up after 3"):
        c.get("tournaments")
    c = _client(lambda u, t: (200, b"[]", {}), min_interval=0, max_requests=1)
    c.get("tournaments")
    with pytest.raises(odds.BudgetExhausted):
        c.get("tournaments")


def test_load_key(tmp_path, monkeypatch):
    monkeypatch.delenv(odds.KEY_ENV, raising=False)
    with pytest.raises(SystemExit):
        odds.load_key(tmp_path)
    (tmp_path / ".odds_api_key").write_text(" file-key \n")
    assert odds.load_key(tmp_path) == "file-key"
    monkeypatch.setenv(odds.KEY_ENV, "env-key")
    assert odds.load_key(tmp_path) == "env-key"


# ---------------------------------------------------------------- fetch + cache

def test_fetch_writes_index_and_skips_cache(tmp_path):
    odds_dir = tmp_path / "data" / "odds"
    (odds_dir / "raw").mkdir(parents=True)
    (odds_dir / "raw" / "fx-1003.json").write_text(json.dumps(_hist(*PRICES["fx-1003"], STARTS["fx-1003"])))
    api = FakeAPI()
    idx = _fetch(api, odds_dir)
    assert sorted(api.hist_ids()) == ["fx-1001", "fx-1002", "fx-1004"]  # cached and future skipped
    assert [p for p, _ in api.calls].count("fixtures") == 2  # two date windows
    st = idx.set_index("fixture_id").status.to_dict()
    assert st == {"fx-1001": "fetched", "fx-1002": "fetched", "fx-1003": "cached", "fx-1004": "missing",
                  "fx-1005": "future"}
    on_disk = odds.read_index(odds_dir).set_index("fixture_id")
    assert on_disk.loc["fx-1001", "books"] == "pinnacle" and on_disk.loc["fx-1002", "best_of"] == 5
    assert on_disk.loc["fx-1001", "league"] == "WLDs"
    assert (odds_dir / "raw" / "fx-1004.missing").exists()
    assert (odds_dir / "listings" / "tournaments.json").exists()
    # second run: nothing left to fetch
    api2 = FakeAPI()
    _fetch(api2, odds_dir)
    assert api2.hist_ids() == []
    # list-only never requests odds
    api3 = FakeAPI()
    _fetch(api3, tmp_path / "other" / "odds", list_only=True)
    assert api3.hist_ids() == []


def test_fetch_stops_cleanly_on_budget(tmp_path):
    odds_dir = tmp_path / "odds"
    api = FakeAPI()
    c = _client(api, min_interval=0, max_requests=4)  # tournaments + 2 fixture windows + 1 odds
    idx = odds.fetch_odds(c, start=dt.date(2025, 10, 1), end=dt.date(2025, 11, 30), books=("pinnacle", "bet365"),
                          odds_dir=odds_dir, now=pd.Timestamp("2025-11-20"), log=lambda *_: None)
    assert api.hist_ids() == ["fx-1001"]
    assert idx.set_index("fixture_id").status.value_counts().to_dict() == {"pending": 3, "fetched": 1, "future": 1}


def test_odds_path_refuses_escape(tmp_path):
    with pytest.raises(ValueError):
        odds._odds_path(tmp_path / "odds", "..", "reports", "x.json")
    with pytest.raises(ValueError):
        odds._write_json(tmp_path / "odds", "../leak.json", {"price": 1.5})
    assert not (tmp_path / "leak.json").exists()


# ---------------------------------------------------------------- bench

def test_evaluate_and_paired_bootstrap():
    rng = np.random.default_rng(0)
    n = 400
    p_true = rng.uniform(0.2, 0.8, n)
    y = (rng.uniform(size=n) < p_true).astype(int)
    items = pd.DataFrame({"y": y, "p_model": np.clip(p_true + rng.normal(0, 0.15, n), 0.02, 0.98),
                          "p_market": p_true, "p_market_power": p_true, "cluster": np.arange(n) // 3})
    items.loc[:49, ["p_market", "p_market_power"]] = np.nan
    r = odds.evaluate(items, bootstrap=500, seed=1)
    assert (r["n_test"], r["n_covered"]) == (400, 350) and r["coverage"] == pytest.approx(0.875)
    d = r["paired"]["model_minus_market"]["log_loss"]
    assert d["ci95"][0] <= d["mean"] <= d["ci95"][1] and d["mean"] > 0
    assert r["metrics"]["market"]["log_loss"] < r["metrics"]["model"]["log_loss"]
    assert r["metrics"]["blend"]["log_loss"] < r["metrics"]["model"]["log_loss"]
    cal = r["metrics"]["market"]["calibration"]
    assert abs(cal["slope"] - 1) < 0.5
    assert sum(b["n"] for b in r["reliability"]["market"]) == 350
    empty = odds.evaluate(items.assign(p_market=np.nan), bootstrap=10, seed=1)
    assert empty["n_covered"] == 0 and empty["metrics"] is None
    tiny = odds.reliability([0.05, 0.5, 0.52, 0.55, 0.58, 0.6], [0, 1, 0, 1, 1, 0], min_n=5)
    assert tiny[0]["n"] == 1 and tiny[0]["pred"] is None and tiny[2]["n"] == 5 and tiny[2]["pred"] is not None


def test_bench_end_to_end_and_no_raw_odds_outside_odds_dir(tmp_path, monkeypatch):
    odds_dir, out_dir = tmp_path / "data" / "odds", tmp_path / "reports"
    writes = []
    for cls, name in ((Path, "write_text"), (Path, "write_bytes"), (pd.DataFrame, "to_csv")):
        orig = getattr(cls, name)

        def spy(self, *a, _orig=orig, **k):
            target = self if isinstance(self, Path) else Path(a[0] if a else k["path_or_buf"])
            writes.append(Path(target).resolve())
            return _orig(self, *a, **k)
        monkeypatch.setattr(cls, name, spy)

    _fetch(FakeAPI(), odds_dir)
    rep = odds.run_bench(odds_dir=odds_dir, out_dir=out_dir, bootstrap=200, items=_items(_games()),
                         log=lambda *_: None)

    fx = rep["fixtures"]
    assert (fx["with_closing_line"], fx["within_snapshot_range"], fx["matched"]) == (3, 3, 3)
    s, g = rep["series_intl_test"], rep["games_intl_test"]
    assert (s["n_test"], s["n_covered"], s["n_series_clusters"]) == (2, 2, 2)
    assert (g["n_test"], g["n_covered"], g["n_series_clusters"]) == (7, 7, 3)
    # orientation: series 1 is g2 (team_a) vs T1, fixture lists T1 first at 1.737 / 2.161
    m = pd.read_csv(odds_dir / "matches.csv", dtype=str).set_index("fixture_id")
    assert m.loc["fx-1001", "reversed"] == "True" and m.loc["fx-1002", "reversed"] == "False"
    p_g2 = odds.devig(PRICES["fx-1001"][::-1])[0]
    p_blg = odds.devig(PRICES["fx-1002"])[0]
    expected = np.mean([-np.log(1 - p_g2), -np.log(1 - p_blg)])  # both team_a lost
    assert s["metrics"]["market"]["log_loss"] == pytest.approx(expected)

    report_files = [out_dir / "odds_benchmark.md", out_dir / "odds_benchmark.json"]
    assert all(p.exists() for p in report_files)
    json.loads(report_files[1].read_text(encoding="utf-8"))
    odds_root = odds_dir.resolve()
    assert writes and all(w == tmp_path.resolve() or tmp_path.resolve() in w.parents for w in writes)
    outside = [w for w in writes if odds_root not in w.parents]
    assert {w.name for w in outside} == {"odds_benchmark.md", "odds_benchmark.json"}
    leaks = [f"{x:.3f}" for pair in [*PRICES.values(), LATE] for x in pair] + list(PRICES) + [
        "T1", "G2", "BLG", "Gen.G", "Liquid", "HLE", "Hanwha"]
    for f in tmp_path.rglob("*"):
        if f.is_file() and odds_root not in f.resolve().parents:
            text = f.read_text(encoding="utf-8")
            assert not [x for x in leaks if x in text], f
    # the raw data did land under the odds dir
    assert "1.737" in (odds_dir / "raw" / "fx-1001.json").read_text()


def test_bench_requires_index(tmp_path):
    with pytest.raises(SystemExit, match="odds-fetch"):
        odds.run_bench(odds_dir=tmp_path / "odds", out_dir=tmp_path / "reports", items={})


def test_gitignore_covers_key_and_raw_odds():
    lines = {line.strip() for line in (ROOT / ".gitignore").read_text().splitlines()}
    assert {".odds_api_key", "data/odds/", "data/"} <= lines
