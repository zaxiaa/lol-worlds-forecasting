"""Pre-registration log: only pre-start rows, orientation, conservative start."""
import datetime as dt
import math
import json

import pandas as pd
import pytest

from lolworlds import prereg


@pytest.fixture
def fitted(monkeypatch):
    from lolworlds import cli, data

    class Model:
        params = type("P", (), {"side": 0})()
        calib = (0., 1.)

        def strength(self, tid):
            return 0.

    monkeypatch.setattr(data, "team_names", lambda g: {"1": "Gen.G", "2": "T1"})
    fit = lambda *a, **k: (Model(), None, {"extra_sd": 0.}, None)
    monkeypatch.setattr(cli, "fit_model", fit)
    return lambda snap: fit(snap)[:3]


def market(start="2026-11-03 12:00", source="polymarket", reverse=False):
    return {"source": source, "team1": "T1" if reverse else "Gen.G",
            "team2": "Gen.G" if reverse else "T1", "start": pd.Timestamp(start),
            "best_of": 5, "p1": .4 if reverse else .6, "volume": 10.}


def test_upcoming_is_read_only_and_log_appends_exact_schema(tmp_path, monkeypatch, fitted):
    monkeypatch.setattr(prereg, "LOG", tmp_path / "must-not-create.csv")
    markets = pd.DataFrame([market(), market(source="kalshi", reverse=True)])
    now = dt.datetime(2026, 11, 3, 10, tzinfo=dt.timezone.utc)
    upcoming = prereg.upcoming(snap=tmp_path, now=now, markets=markets, fit=fitted)
    assert not list(tmp_path.iterdir())
    assert upcoming.iloc[0].gap_polymarket == pytest.approx(upcoming.iloc[0].p_model - .4)
    out = tmp_path / "nested" / "log.csv"
    prereg.log(snap=tmp_path, now=now, markets=markets, out=out, echo=lambda *a: None)
    original = out.read_bytes()
    prereg.log(snap=tmp_path, now=now + dt.timedelta(minutes=1), markets=markets, out=out, echo=lambda *a: None)
    assert out.read_bytes().startswith(original)
    rows = pd.read_csv(out)
    assert list(rows.columns) == prereg.COLUMNS
    assert len(rows) == 2
    assert (pd.to_datetime(rows.logged_at) < pd.to_datetime(rows.start)).all()
    prereg.log(snap=tmp_path, now=now + dt.timedelta(hours=2), markets=markets, out=out, echo=lambda *a: None)
    assert len(pd.read_csv(out)) == 2


def test_upcoming_conservative_start_across_midnight(tmp_path, fitted):
    markets = pd.DataFrame([market("2026-11-03 23:00"),
                            market("2026-11-04 01:00", "kalshi", reverse=True)])
    before = prereg.upcoming(snap=tmp_path, markets=markets, fit=fitted,
                            now=dt.datetime(2026, 11, 3, 22, tzinfo=dt.timezone.utc))
    assert len(before) == 1
    assert before.iloc[0].start == pd.Timestamp("2026-11-03 23:00")
    after = prereg.upcoming(snap=tmp_path, markets=markets, fit=fitted,
                           now=dt.datetime(2026, 11, 4, 0, tzinfo=dt.timezone.utc))
    assert after.empty


@pytest.fixture
def scoring(monkeypatch, tmp_path):
    from lolworlds import data

    def run(rows, outcomes=(1, 0, 1, 1)):
        games = pd.DataFrame([
            {"date": pd.Timestamp("2026-11-03 12:00") + pd.Timedelta(minutes=45 * i),
             "team_id_b": "2", "team_name_b": "Gen.G", "team_id_r": "1", "team_name_r": "T1",
             "game_id": str(i), "game_number": i + 1, "league": "WLDs", "y": y}
            for i, y in enumerate(outcomes)
        ])
        monkeypatch.setattr(data, "games", lambda *a: games)
        path = tmp_path / "log.csv"
        pd.DataFrame(rows, columns=prereg.COLUMNS).to_csv(path, index=False)
        return prereg.score(snap=tmp_path, path=path, out_dir=tmp_path / "reports", echo=lambda *a: None)

    return run


def prediction(logged="2026-11-03 10:00", start="2026-11-03 12:00", reverse=False, p=.8):
    return {"logged_at": logged, "start": start, "team_a": "T1" if reverse else "Gen.G",
            "team_b": "Gen.G" if reverse else "T1", "best_of": 5, "p_model": p,
            "p_polymarket": None, "p_kalshi": .7, "polymarket_volume": 10., "snapshot": "test"}


def test_score_latest_prestart_row_and_reversed_result_orientation(scoring):
    rep = scoring([prediction(p=.6), prediction(logged="2026-11-03 11:00", p=.9),
                   prediction(logged="2026-11-03 12:00", p=.01)])
    assert rep["series_scored"] == 1
    assert rep["forecasters"]["p_model"]["log_loss"] == pytest.approx(-math.log(.9))
    assert "p_polymarket" not in rep["forecasters"]


@pytest.mark.parametrize("shifted_start", [False, True])
def test_score_latest_row_per_actual_series_despite_orientation_or_start_changes(scoring, shifted_start):
    rep = scoring([prediction(), prediction(logged="2026-11-03 11:00", reverse=not shifted_start,
                                           start="2026-11-03 12:30" if shifted_start else "2026-11-03 12:00",
                                           p=.3 if not shifted_start else .7)])
    assert rep["series_scored"] == 1
    assert rep["forecasters"]["p_model"]["log_loss"] == pytest.approx(-math.log(.7))


@pytest.mark.parametrize("outcomes", [(1,), (1, 0), (1, 0, 1)])
def test_score_does_not_treat_incomplete_series_as_finished(scoring, outcomes):
    rep = scoring([prediction()], outcomes=outcomes)
    assert rep["series_scored"] == 0


def test_score_excludes_rows_logged_after_actual_start(scoring):
    rep = scoring([prediction(logged="2026-11-03 12:05", start="2026-11-03 12:30")])
    assert rep["series_scored"] == 0


def test_score_retains_earlier_valid_row_if_latest_row_is_after_actual_start(scoring):
    rep = scoring([prediction(), prediction(logged="2026-11-03 12:05", start="2026-11-03 12:30", p=.01)])
    assert rep["series_scored"] == 1
    assert rep["forecasters"]["p_model"]["log_loss"] == pytest.approx(-math.log(.8))


def test_score_same_items_loss_is_finite_for_rounded_zero_or_one(scoring):
    rep = scoring([prediction(p=1.)])
    for metrics in rep["forecasters"].values():
        assert math.isfinite(metrics["model_log_loss_same_items"])


def test_score_generated_timestamp_has_timezone(scoring):
    assert scoring([prediction()])["generated"].endswith(" UTC")


@pytest.mark.parametrize("clock", ["2026-11-03 12:00:00+00", "2026-11-03T12:00:00+00:00", "2026-11-03T12:00:00Z"])
def test_current_markets_only_series_prices_and_standard_utc_times(monkeypatch, clock):
    def quote(question, price, start=clock):
        return {"question": question, "outcomes": json.dumps(["Gen.G", "T1"]),
                "gameStartTime": start, "lastTradePrice": str(price)}

    events = [{"title": "LoL: Gen.G vs T1 (BO5)", "markets": [
        quote("Game 1 winner: Gen.G vs T1", .8),
        quote("LoL: Gen.G vs T1 (BO5)", .6),
    ]}]
    monkeypatch.setattr(prereg, "_get", lambda url, **k: events if "gamma" in url else {"markets": []})
    result = prereg.current_markets(now=dt.datetime(2026, 11, 3, tzinfo=dt.timezone.utc))
    assert len(result) == 1
    assert result.iloc[0].p1 == .6
    assert result.iloc[0].start == pd.Timestamp("2026-11-03 12:00")


def test_current_markets_skips_bad_time_without_losing_other_series(monkeypatch):
    events = [{"title": "LoL: Gen.G vs T1 (BO5)", "markets": [
        {"question": "LoL: Gen.G vs T1", "outcomes": '["Gen.G", "T1"]',
         "gameStartTime": "bad", "lastTradePrice": ".9"},
        {"question": "LoL: Gen.G vs T1", "outcomes": '["Gen.G", "T1"]',
         "gameStartTime": "2026-11-03T12:00:00Z", "lastTradePrice": ".6"},
    ]}]
    monkeypatch.setattr(prereg, "_get", lambda url, **k: events if "gamma" in url else {"markets": []})
    result = prereg.current_markets(now=dt.datetime(2026, 11, 3, tzinfo=dt.timezone.utc))
    assert result.p1.tolist() == [.6]


def test_price_orientation_and_window():
    mk = pd.DataFrame([{"source": "polymarket", "team1": "Gen.G", "team2": "T1",
                        "start": pd.Timestamp("2026-11-03 08:00"), "best_of": 5, "p1": 0.6, "volume": 1.0}])
    p, _ = prereg._price_for(mk, "polymarket", "T1", "Gen.G", pd.Timestamp("2026-11-03 09:00"))
    assert abs(p - 0.4) < 1e-12
    assert prereg._price_for(mk, "polymarket", "T1", "Gen.G", pd.Timestamp("2026-11-04 09:00"))[0] is None


def test_mid_falls_back_to_last_trade_on_wide_spread():
    assert prereg._mid(0.55, 0.57) == 0.56
    assert prereg._mid(0.04, 0.96, 0.3) == 0.3
    assert prereg._mid(None, None, None) is None


def test_log_skips_started_series_and_uses_earliest_start(tmp_path, monkeypatch):
    class M:
        params = type("P", (), {"side": 0})()
        calib = (0.0, 1.0)
        def strength(self, tid): return 0.0
    from lolworlds import cli, data
    monkeypatch.setattr(cli, "fit_model", lambda *a, **k: (M(), "g", {"extra_sd": 0.0}, None))
    monkeypatch.setattr(data, "team_names", lambda g: {"1": "Gen.G", "2": "T1", "3": "Top Esports", "4": "G2 Esports"})
    mk = pd.DataFrame([
        {"source": "polymarket", "team1": "Gen.G", "team2": "T1", "start": pd.Timestamp("2026-11-03 09:00"), "best_of": 5, "p1": .6, "volume": 1.0},
        {"source": "kalshi", "team1": "T1", "team2": "Gen.G", "start": pd.Timestamp("2026-11-03 06:00"), "best_of": None, "p1": .45, "volume": 1.0},
        {"source": "polymarket", "team1": "Top Esports", "team2": "G2 Esports", "start": pd.Timestamp("2026-11-02 08:00"), "best_of": 5, "p1": .7, "volume": 1.0}])
    now = dt.datetime(2026, 11, 3, 0, 0, tzinfo=dt.timezone.utc)
    out = tmp_path / "log.csv"
    new = prereg.log(snap=tmp_path, now=now, markets=mk, out=out, echo=lambda *a: None)
    assert len(new) == 1  # Top Esports vs G2 already started
    r = new.iloc[0]
    assert r.start == pd.Timestamp("2026-11-03 06:00") and r.best_of == 5 and abs(r.p_model - 0.5) < 1e-9
    assert abs(r.p_kalshi - (0.45 if r.team_a == "T1" else 0.55)) < 1e-9


def test_feed_scoring_respects_start_and_clinch(monkeypatch):
    import pandas as pd
    from lolworlds import prereg, schedule
    df = pd.DataFrame([
        {"logged_at": pd.Timestamp("2026-10-31 10:00"), "start": pd.Timestamp("2026-10-31 23:00"),
         "team_a": "Bilibili Gaming", "team_b": "Hanwha Life Esports", "best_of": 3},
        {"logged_at": pd.Timestamp("2026-10-31 21:00"), "start": pd.Timestamp("2026-10-31 20:00"),  # logged late
         "team_a": "LYON", "team_b": "LØS", "best_of": 3}])
    done = [(pd.Timestamp("2026-10-31 23:00"), "Hanwha Life Esports", "Bilibili Gaming", 0, 2),
            (pd.Timestamp("2026-10-31 20:00"), "LYON", "LØS", 2, 1)]
    monkeypatch.setattr(schedule, "feed_series", lambda *a, **k: (done, []))
    pairs = prereg._feed_matches(df, set())
    assert len(pairs) == 2
    (r1, s1), (r2, s2) = pairs
    assert r1.logged_at < s1[0] and not (r2.logged_at < s2[0])  # score() drops the late row
