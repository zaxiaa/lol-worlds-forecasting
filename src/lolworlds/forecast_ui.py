"""Cached on-demand forecast and knockout UI. No model or simulator logic lives here."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from . import data, forecast, schedule
from .tournament import SeriesResult, swiss_records

N_SIMULATIONS = 20_000
SEED = 2026
PICK_PREFIX = "forecast_pick_"


@st.cache_data(ttl=600, show_spinner=False)
def schedule_results():
    """One feed read per ten minutes, also caching failures to avoid retry storms.

    Retain only fields used by prepare; feed metadata changes must not refit the
    model. Checked-at is deliberately excluded from the prepared-state key.
    """
    error = None
    try:
        events = schedule.worlds_events()
        events = [{"type": e.get("type", "match"), "startTime": e.get("startTime", ""),
                   "state": e.get("state"), "blockName": e.get("blockName", "Swiss"),
                   "match": {"teams": [{"name": t.get("name", ""), "result": t.get("result")}
                                       for t in (e.get("match") or {}).get("teams", [])]}}
                  for e in events if e.get("type", "match") == "match"]
        events.sort(key=lambda e: (e["startTime"], json.dumps(e, sort_keys=True)))
        if not events:
            error = "The schedule returned no events."
    except Exception as exc:  # offline feed must not break the page
        events, error = [], str(exc)
    return events, error, datetime.now(timezone.utc)


def state_version(snapshot: Path, events: list[dict], error: str | None) -> str:
    payload = json.dumps([str(snapshot), events, error], sort_keys=True)
    return sha256(payload.encode()).hexdigest()


@st.cache_resource(max_entries=4, show_spinner=False)
def prepared_state(snapshot: str, version: str, _events: list[dict], _feed_error: str | None):
    """The immutable snapshot + feed content version owns a prepared resource."""
    state = forecast.prepare(Path(snapshot), schedule_events=_events)
    if _feed_error:
        state = replace(state, feed_error=_feed_error)
    return state


@st.cache_data(max_entries=64, show_spinner=False)
def simulated(version: str, choices: tuple, _state: forecast.State):
    """Never hash the fitted model; version identifies it and choices are canonical."""
    what_if = {frozenset((a, b)): winner for a, b, winner in choices}
    result = forecast.simulate(_state, n=N_SIMULATIONS, seed=SEED, what_if=what_if or None)
    return result.rename_axis("team").reset_index(), datetime.now(timezone.utc)


@dataclass
class BracketSeries:
    label: str
    slots: tuple[list[str], list[str]]
    feeders: tuple[str, str] | None
    result: SeriesResult | None = None
    forced: str | None = None

    @property
    def entrants(self):
        return self.slots[0] + self.slots[1]

    @property
    def winner(self):
        if self.result is not None:
            r = self.result
            return r.a if r.a_wins > r.b_wins else r.b
        return self.forced


def bracket_rounds(state: forecast.State, what_if: dict) -> list[list[BracketSeries]]:
    """Propagate known or hypothetical winners, keeping uncertain slots explicit."""
    if not state.ko_draw or len(state.ko_draw) != 4:
        return []
    rounds = []
    slots = [([a], [b]) for a, b in state.ko_draw]
    previous = None
    for prefix in ("QF", "SF", "Final"):
        matches = []
        for i, pair in enumerate(slots):
            known = len(pair[0]) == len(pair[1]) == 1
            key = frozenset(pair[0] + pair[1]) if known else None
            result = next((r for r in state.ko_played if frozenset((r.a, r.b)) == key), None)
            feeders = (previous[2 * i].label, previous[2 * i + 1].label) if previous else None
            matches.append(BracketSeries(f"{prefix}{i + 1}" if prefix != "Final" else "Final",
                                         pair, feeders, result, what_if.get(key)))
        rounds.append(matches)
        winners = [[m.winner] if m.winner else m.entrants for m in matches]
        slots = list(zip(winners[::2], winners[1::2]))
        previous = matches
    return rounds


def reset_what_if():
    for key in list(st.session_state):
        if key.startswith(PICK_PREFIX):
            del st.session_state[key]


def what_if_controls(state: forecast.State, version: str) -> dict:
    st.subheader("What-if")
    st.caption("Hypothetical: force a series winner and simulate the remaining tournament. "
               "Model leaves the series unforced. Later-round controls appear once both entrants are known.")
    st.button("Reset what-if", on_click=reset_what_if)
    choices = {}
    controls = 0

    def pick(a, b, aw, bw, label):
        nonlocal controls
        controls += 1
        identity = sha256(json.dumps([label, sorted((a, b))]).encode()).hexdigest()[:16]
        key = f"{PICK_PREFIX}{version}_{identity}"
        score = f" ({aw}–{bw} in progress)" if aw + bw else ""
        value = st.radio(f"{label} · {a} vs {b}{score}",
                         ("Model", f"{a} wins", f"{b} wins"), key=key, horizontal=True)
        if value != "Model":
            choices[frozenset((a, b))] = a if value == f"{a} wins" else b

    # Drop obsolete configured Swiss pairings; prepare keeps config pairings even
    # after their results have arrived. They must never become hypothetical wins.
    records, met = swiss_records([t.name for t in state.teams], state.played)
    for a, b, aw, bw, stage in forecast.open_series(state):
        if stage == "Swiss" and frozenset((a, b)) not in met and all(max(records[t]) < 3 for t in (a, b)):
            pick(a, b, aw, bw, stage)
    # Rebuild between rounds so a forced QF can unlock a hypothetical SF.
    for i, stage in enumerate(("Quarterfinal", "Semifinal", "Final")):
        rounds = bracket_rounds(state, choices)
        for match in rounds[i] if rounds else []:
            if match.result is None and all(len(slot) == 1 for slot in match.slots):
                pick(*match.entrants, 0, 0, f"{stage} {match.label}" if stage != "Final" else stage)
    if not controls:
        st.caption("No announced open series to override.")
    return choices


def bracket_html(state: forecast.State, frame: pd.DataFrame, what_if: dict, tokens: dict) -> str:
    rounds = bracket_rounds(state, what_if)
    if not rounds:
        return ""
    probs = frame.set_index("team")
    columns = []
    for matches, title, stage, probability in zip(
            rounds, ("Quarterfinals →", "Semifinals →", "Final"), ("semis", "final", "champion"),
            ("P(reach semifinals)", "P(reach final)", "P(win title)")):
        cards = []
        for match in matches:
            rows = []
            for side, slot in enumerate(match.slots):
                cells = []
                for team in slot:
                    p = float(probs.at[team, stage]) if team in probs.index else 0.
                    score = ""
                    if match.result is not None:
                        r = match.result
                        score = f"<span class='fc-score'>{r.a_wins if r.a == team else r.b_wins}</span>"
                    winner = " · Winner" if match.result is not None and team == match.winner else ""
                    assumed = " · Hypothetical winner" if match.result is None and team == match.forced else ""
                    cells.append(f"<div class='fc-team'><span>{escape(team)}{winner}{assumed}</span>"
                                 f"{score}<strong>{p:.1%}</strong></div>")
                source = f"<div class='fc-source'>From {escape(match.feeders[side])}</div>" if match.feeders else ""
                rows.append(f"<div class='fc-slot'>{source}{''.join(cells)}</div>")
            status = "Completed" if match.result is not None else "Hypothetical" if match.forced else "Open"
            cards.append(f"<div class='fc-match'><div class='fc-label'>{escape(match.label)} · {status}</div>"
                         f"{''.join(rows)}</div>")
        columns.append(f"<section class='fc-round'><h4>{title}</h4><p>{probability}</p>"
                       f"<div class='fc-matches'>{''.join(cards)}</div></section>")
    return f"""<style>
    .fc-scroll {{overflow-x:auto; padding:16px; border-radius:8px; background:{tokens['surface']};}}
    .fc-bracket {{display:grid; grid-template-columns:repeat(3,minmax(260px,1fr)); gap:20px;
                  color:{tokens['ink']}; font:14px/1.5 sans-serif;}}
    .fc-bracket h4 {{color:{tokens['ink']}; margin:0; font-size:17px;}}
    .fc-round {{display:flex; flex-direction:column;}}
    .fc-round p {{color:{tokens['ink2']}; margin:4px 0 12px;}}
    .fc-matches {{display:flex; flex-direction:column; gap:14px; flex:1;}}
    .fc-match {{border:1px solid {tokens['axis']}; border-radius:8px; padding:10px;
                background:{tokens['surface']}; display:flex; flex-direction:column; justify-content:center; flex:1;}}
    .fc-label, .fc-source {{color:{tokens['ink2']}; font-size:12px;}}
    .fc-label {{font-weight:600; margin-bottom:4px;}}
    .fc-slot + .fc-slot {{border-top:1px dashed {tokens['axis']}; margin-top:6px; padding-top:6px;}}
    .fc-team {{display:flex; align-items:baseline; gap:8px; padding:4px 0;}}
    .fc-team > span:first-child {{flex:1; overflow-wrap:anywhere;}}
    .fc-team strong, .fc-score {{font-variant-numeric:tabular-nums; white-space:nowrap;}}
    .fc-score {{font-weight:700;}}
    </style><div class='fc-scroll'><div class='fc-bracket' aria-label='Knockout bracket'>
    {''.join(columns)}</div></div>"""


def saved_forecast(snapshot: Path | None, reason: Exception) -> pd.DataFrame | None:
    """CSV fallback also works without a local snapshot (unlike report_path)."""
    reports = data.ROOT / "reports"
    exact = reports / f"worlds2026_forecast_{snapshot.name}.csv" if snapshot else None
    candidates = sorted(reports.glob("worlds2026_forecast_20*.csv"))
    path = exact if exact is not None and exact.exists() else candidates[-1] if candidates else None
    if path is None:
        st.warning(f"Live forecast unavailable: {reason}")
        st.info("No committed forecast CSV is available. Fetch a data snapshot to compute a forecast.")
        return None
    try:
        frame = pd.read_csv(path, index_col=0).rename_axis("team").reset_index()
    except Exception as exc:
        st.warning(f"Live forecast unavailable: {reason}. The saved CSV could not be read: {exc}")
        return None
    st.warning(f"Live forecast unavailable: {reason}. Showing the committed CSV ({path.name}). "
               "These are saved probabilities, not a current computation.")
    st.caption("Knockout bracket and what-if controls require a prepared state and are unavailable in CSV fallback.")
    md = path.with_suffix(".md")
    if md.exists():
        summary = next((line for line in md.read_text(encoding="utf-8").splitlines() if "simulations" in line), "")
        if summary:
            st.caption(f"Saved report metadata: {summary}")
    return frame


def render_forecast(tokens: dict) -> pd.DataFrame | None:
    """Render provenance, controls and bracket; return odds for the existing charts."""
    st.caption("Forecast probabilities simulate future results using fitted team ratings and tournament uncertainty.")
    snapshot = None
    try:
        snapshot = data.latest_snapshot()
        events, error, checked = schedule_results()
        version = state_version(snapshot, events, error)
        with st.spinner("Preparing forecast from the snapshot and schedule…"):
            state = prepared_state(str(snapshot), version, events, error)
        with st.spinner("Simulating 20,000 tournaments…"):
            baseline, baseline_at = simulated(version, (), state)
    except Exception as exc:
        return saved_forecast(snapshot, exc)

    st.caption(f"Data snapshot {snapshot.name}. Schedule checked at {checked:%H:%M UTC}; "
               "rechecked on page interaction at most every 10 minutes.")
    if state.feed_error:
        st.warning(f"Schedule feed: {state.feed_error} Forecast uses the available completed results.")
    if state.from_feed:
        st.caption("Results added from the lolesports feed (not yet in the snapshot): " + "; ".join(
            f"{a} {aw}–{bw} {b} ({pd.Timestamp(start):%b %d})" for start, a, b, aw, bw in state.from_feed) + ".")
    else:
        st.caption("No additional completed results from the feed; completed results are from the snapshot.")
    if state.bracket_source:
        st.caption(f"Quarterfinal bracket: {state.bracket_source}. QF1/QF2 feed SF1; QF3/QF4 feed SF2.")
    in_progress = [e for e in events if e["state"] == "inProgress" and e["blockName"] != "Swiss"]
    if in_progress:
        st.caption("Knockout series in progress: " + "; ".join(
            " vs ".join(t["name"] for t in e["match"]["teams"]) for e in in_progress)
            + ". The forecast incorporates completed knockout series only; unfinished knockout scores are not model inputs.")

    what_if = what_if_controls(state, version)
    choices = tuple(sorted((*sorted(pair), winner) for pair, winner in what_if.items()))
    if choices:
        try:
            with st.spinner("Simulating this hypothetical (20,000 tournaments)…"):
                frame, computed_at = simulated(version, choices, state)
        except Exception as exc:
            st.error(f"Could not simulate this hypothetical: {exc}. Reset the what-if controls to return to the model.")
            return None
        st.info("Hypothetical forecast: " + "; ".join(f"{winner} beats {b if winner == a else a}" for a, b, winner in choices))
    else:
        frame, computed_at = baseline, baseline_at
        st.caption("Unconditional forecast: no hypothetical winners forced.")
    st.caption(f"{'Hypothetical forecast' if choices else 'Forecast'} computed at {computed_at:%H:%M UTC}. "
               f"{N_SIMULATIONS:,} simulations; Monte Carlo sampling error is at most about ±0.7 percentage points "
               "per probability (95%). Small changes may be sampling noise.")

    st.subheader("Knockout bracket")
    markup = bracket_html(state, frame, what_if, tokens)
    if markup:
        st.caption("Each percentage is the probability of reaching the next round from today, including earlier rounds. "
                   "Later-round slots list possible entrants until a winner is known. Scores are completed results; "
                   "hypothetical winners do not imply a score.")
        st.html(markup)
    else:
        st.info("The quarterfinal draw is not available. Odds include simulated knockout draws; "
                "a fixed bracket will appear once the draw is announced in the feed or configuration.")

    st.subheader("Title odds · change versus unconditional forecast" if choices else "Title odds · unconditional comparison")
    comparison = frame[["team", "champion"]].rename(columns={"champion": "Title odds (%)"})
    comparison["Unconditional (%)"] = comparison.team.map(baseline.set_index("team").champion)
    comparison["Change (pp)"] = 100 * (comparison["Title odds (%)"] - comparison["Unconditional (%)"])
    comparison[["Title odds (%)", "Unconditional (%)"]] *= 100
    # teams already eliminated in both forecasts add nothing but rows of zeros
    comparison = comparison[(comparison["Title odds (%)"] > 0) | (comparison["Unconditional (%)"] > 0)]
    st.dataframe(comparison.sort_values("Title odds (%)", ascending=False), hide_index=True, width="stretch",
                 column_config={"Title odds (%)": st.column_config.NumberColumn(format="%.1f"),
                                "Unconditional (%)": st.column_config.NumberColumn(format="%.1f"),
                                "Change (pp)": st.column_config.NumberColumn(format="%+.1f")})
    if choices:
        st.caption(f"Hypothetical minus the unconditional forecast (computed at {baseline_at:%H:%M UTC}); "
                   "pp = percentage points. The charts below also show this hypothetical.")
    return frame
