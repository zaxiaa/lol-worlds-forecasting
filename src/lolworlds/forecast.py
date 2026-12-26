"""Worlds forecast as a library: prepare the tournament state once, simulate on demand.

`prepare` fits the rating model and collects results (ChainCC plus newer series
scores from the lolesports schedule); `simulate` runs the Monte Carlo, optionally
with what-if winners forced for series not yet played. `lolworlds forecast`, the
app's Forecast page and a hosted copy all use these two functions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from . import data, storage
from .tournament import SeriesResult, Simulator, Team, swiss_records, validate_tournament_scale

ROOT = data.ROOT


@dataclass
class State:
    snap: Path
    model: object
    rep: dict
    teams: list
    ids: dict
    played: list
    ko_played: list
    pending: list
    ko_draw: list | None
    ko_start: pd.Timestamp
    tournament_scale: float
    use_bt: bool = False
    from_feed: list = field(default_factory=list)
    feed_error: str | None = None
    bracket_source: str | None = None  # "config", "lolesports schedule", or None (simulated draw)


def prepare(snap: Path | None = None, config: str = "config/worlds2026.yaml", use_feed: bool = True,
            model: str = "elo", tournament_scale: float | None = None, now=None,
            schedule_events: list[dict] | None = None) -> State:
    """Fit a snapshot, optionally using an already-fetched schedule (including an empty one).

    Supplying events lets callers cache the feed without changing result merging
    or simulation. With None, the library retains its usual on-demand feed fetch.
    """
    from .cli import fit_model

    cfg = yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))
    snap = snap or data.latest_snapshot()
    use_bt = model == "bt"
    if use_bt:
        from .backtest_bt import fit_bt_model
        fitted, g, rep, _ = fit_bt_model(snap, verbose=False, retune=False)
    else:
        fitted, g, rep, _ = fit_model(snap, verbose=False, retune=False)
    ids = {v: k for k, v in data.team_names(g).items()}
    teams = [Team(t["name"], ids[t["name"]], t["region"]) for t in cfg["teams"]]
    by_id = {t.team_id: t.name for t in teams}

    main = g[(g.league == cfg["league"]) & (g.date >= cfg["main_event_start"])
             & g.team_id_b.isin(by_id) & g.team_id_r.isin(by_id)]
    all_series = [(s.start, SeriesResult(by_id[s.team_a], by_id[s.team_b], int(s.a_wins), int(s.b_wins)))
                  for s in data.series_from_games(main).itertuples()]
    # knockout series must not count as Swiss wins
    ko_start = pd.Timestamp(cfg.get("knockout_start", "2100-01-01"))
    played = [r for t, r in all_series if t < ko_start]
    ko_played = [r for t, r in all_series if t >= ko_start]
    ko_draw = [tuple(p) for p in cfg["knockout_draw"]] if cfg.get("knockout_draw") else None
    pending = [tuple(p) for p in cfg.get("pending_pairings") or []]
    from_feed, feed_error, bracket_source = [], None, "config" if ko_draw else None
    if use_feed:
        # ChainCC lags about a day; take newer series scores and pairings from the lolesports schedule
        from . import schedule
        try:
            done, upcoming = schedule.feed_series([t.name for t in teams], cfg["main_event_start"],
                                                  events=schedule_events)
        except Exception as exc:  # noqa: BLE001 - offline: forecast from ChainCC alone
            feed_error, done, upcoming = str(exc), [], None
        from_feed = schedule.merge_results([(t, r.a, r.b) for t, r in all_series], done)
        for t, a_, b_, wa, wb in from_feed:
            (played if t < ko_start else ko_played).append(SeriesResult(a_, b_, wa, wb))
        if upcoming is not None and (now or pd.Timestamp.now()) < ko_start:
            pending = upcoming
        if ko_draw is None:
            try:
                bracket = schedule.feed_bracket([t.name for t in teams], cfg["main_event_start"],
                                                events=schedule_events)
            except Exception:  # noqa: BLE001
                bracket = None
            if bracket:
                rec, _ = swiss_records([t.name for t in teams], played)
                if schedule.check_bracket(bracket, [t for t, r in rec.items() if tuple(r) == (3, 0)]):
                    ko_draw, bracket_source = bracket, "lolesports schedule"
                else:
                    feed_error = "feed bracket fails the 3-0 halves check; bracket simulated instead"
    scale = validate_tournament_scale(cfg.get("tournament_scale", 1.0) if tournament_scale is None
                                      else tournament_scale)
    return State(snap, fitted, rep, teams, ids, played, ko_played, pending, ko_draw, ko_start, scale,
                 use_bt, from_feed, feed_error, bracket_source)


def open_series(state: State) -> list[tuple]:
    """Announced series without a result: (team_a, team_b, a_wins, b_wins, stage)."""
    out = [(p[0], p[1], *(p[2:4] if len(p) == 4 else (0, 0)), "Swiss") for p in state.pending]
    decided = {frozenset((r.a, r.b)) for r in state.ko_played}
    for a, b in state.ko_draw or []:
        if frozenset((a, b)) not in decided:
            out.append((a, b, 0, 0, "Quarterfinal"))
    return out


def simulate(state: State, n: int = 20000, seed: int = 2026, what_if: dict | None = None) -> pd.DataFrame:
    """Title/stage odds. `what_if` maps frozenset({a, b}) -> forced winner for open series."""
    played, pending = list(state.played), list(state.pending)
    ko_played = list(state.ko_played)
    for pair, winner in (what_if or {}).items():
        a, b = tuple(pair)
        loser = b if winner == a else a
        match = next((p for p in pending if frozenset(p[:2]) == pair), None)
        if match is not None:
            pending.remove(match)
            played.append(SeriesResult(winner, loser, 2, 0))
        else:  # a knockout pairing: fixed inside the bracket
            ko_played.append(SeriesResult(winner, loser, 3, 0))
    if state.use_bt:
        sim = Simulator(state.model, state.teams, seed=seed, posterior=True)
    else:
        # a cross-league gap gets 2 team + 2 league draws: halving each sd makes
        # its total variance extra_sd**2, the value fitted on series in fit_model
        sim = Simulator(state.model, state.teams, team_sd=state.rep["extra_sd"] / 2,
                        league_sd=state.rep["extra_sd"] / 2, seed=seed,
                        tournament_scale=state.tournament_scale)
    res = sim.run(played, n=n, knockout_draw=state.ko_draw, pending=pending, knockout_played=ko_played)
    res.insert(0, "rating", [round(state.model.strength(state.ids[t]), 1) for t in res.index])
    res.insert(1, "region", [sim.region[t] for t in res.index])
    rec, _ = swiss_records(sim.names, played)
    res.insert(2, "record", [f"{rec[t][0]}-{rec[t][1]}" for t in res.index])
    return res


def summary(state: State, n: int) -> str:
    feed_note = (f" ({len(state.from_feed)} from the lolesports schedule, not yet in ChainCC: "
                 + ", ".join(f"{a} {wa}-{wb} {b}" for _, a, b, wa, wb in state.from_feed) + ")") if state.from_feed else ""
    live_now = [p for p in state.pending if len(p) == 4 and p[2] + p[3] > 0]
    if live_now:
        feed_note += "; in progress: " + ", ".join(f"{p[0]} {p[2]}-{p[3]} {p[1]}" for p in live_now)
    if state.bracket_source:
        feed_note += f"; quarterfinal bracket from the {state.bracket_source}"
    return (f"{n:,} simulations, generated {pd.Timestamp.now():%Y-%m-%d %H:%M}. "
            f"Swiss series played so far: {len(state.played)}{feed_note}.")


def write(state: State, res: pd.DataFrame, n: int) -> tuple[Path, Path]:
    stamp = f"bt_{state.snap.name}" if state.use_bt else f"{state.snap.name}"
    csv = ROOT / "reports" / f"worlds2026_forecast_{stamp}.csv"
    store = storage.get_store()
    message = f"Forecast Worlds 2026 from snapshot {state.snap.name}"
    store.write_text(csv, res.to_csv(float_format="%.4f", lineterminator="\n"), message)
    md = ROOT / "reports" / f"worlds2026_forecast_{stamp}.md"
    pct = res.copy()
    for c in ("knockouts", "semis", "final", "champion", "swiss_3-0"):
        pct[c] = (pct[c] * 100).map(lambda v: f"{v:.1f}%")
    rep = state.rep
    description = (f"Model: dynamic Bayesian probit BT, params {rep['params']}, joint posterior strength draws. "
                   "Rating is the posterior mean in probit units.\n\n" if state.use_bt else
                   f"Model: region-aware Elo, params {rep['params']}, extra strength sd {rep['extra_sd']}, "
                   f"tournament_scale {state.tournament_scale:g} (team/league sd "
                   f"{rep['extra_sd'] / 2 * state.tournament_scale:g}).\n\n")
    store.write_text(md, f"# Worlds 2026 forecast (data snapshot {state.snap.name})\n\n{summary(state, n)}\n"
                     + description + pct.to_markdown() + "\n", message)
    return csv, md
