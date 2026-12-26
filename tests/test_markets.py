"""Offline tests for the prediction-market adapters (no network)."""
import json

import pandas as pd

from lolworlds import markets


def test_polymarket_fixture_parsing_skips_side_markets():
    ev = [{"title": "LoL: T1 vs Gen.G (BO5)", "startDate": "2026-11-08",
           "markets": [{"id": 1, "question": "Game 1 Winner: T1 vs Gen.G", "outcomes": '["T1","Gen.G"]',
                        "clobTokenIds": '["a","b"]'},
                       {"id": 2, "question": "LoL: T1 vs Gen.G (BO5)", "outcomes": '["T1","Gen.G"]',
                        "clobTokenIds": '["c","d"]', "gameStartTime": "2026-11-08 08:00:00+00"}]},
          {"title": "Will Faker retire?", "markets": [{"id": 3, "question": "Will Faker retire?",
                                                      "outcomes": '["Yes","No"]', "clobTokenIds": '["e","f"]'}]}]
    fx = markets.polymarket_fixtures(ev)
    assert len(fx) == 1 and fx.iloc[0].fixture_id == "pm:2" and fx.iloc[0].token1 == "c"
    assert fx.iloc[0].best_of == 5 and fx.iloc[0].start_time == pd.Timestamp("2026-11-08 08:00")


def test_quotes_never_use_prices_at_or_after_the_cutoff(tmp_path):
    d = markets._dir("polymarket", tmp_path) / "prices"
    t0 = pd.Timestamp("2026-10-29 20:00")
    s = int(t0.tz_localize("UTC").timestamp())
    (d / "tok.json").write_text(json.dumps([{"t": s - 600, "p": 0.6}, {"t": s, "p": 0.9}, {"t": s + 60, "p": 0.99}]))
    p, when = markets.polymarket_quote("tok", t0, tmp_path)
    assert p == 0.6 and when < t0
    k = markets._dir("kalshi", tmp_path) / "prices"
    k.joinpath("T.json").write_text(json.dumps([
        {"end_period_ts": s - 3600, "yes_bid": {"close_dollars": "0.40"}, "yes_ask": {"close_dollars": "0.44"}},
        {"end_period_ts": s + 3600, "yes_bid": {"close_dollars": "0.97"}, "yes_ask": {"close_dollars": "0.99"}}]))
    p2, _ = markets.kalshi_quote("T", t0, tmp_path)
    assert abs(p2 - 0.42) < 1e-12


def test_kalshi_fixture_pairs_two_team_markets():
    ms = [{"event_ticker": "KXLOLGAME-26OCT291900CFOKC", "ticker": "KXLOLGAME-26OCT291900CFOKC-KC",
           "yes_sub_title": "Karmine Corp", "open_time": "2026-10-27T00:25:00Z", "close_time": "2026-10-29T22:39:24Z"},
          {"event_ticker": "KXLOLGAME-26OCT291900CFOKC", "ticker": "KXLOLGAME-26OCT291900CFOKC-CFO",
           "yes_sub_title": "CTBC Flying Oyster", "open_time": "2026-10-27T00:25:00Z", "close_time": "2026-10-29T22:39:24Z"}]
    fx = markets.kalshi_fixtures(ms)
    assert len(fx) == 1 and fx.iloc[0].team1 == "CTBC Flying Oyster" and fx.iloc[0].team2 == "Karmine Corp"
    assert fx.iloc[0].start_time.date() == pd.Timestamp("2026-10-29").date()
