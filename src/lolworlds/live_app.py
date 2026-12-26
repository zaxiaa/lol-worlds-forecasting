"""Auto-refreshing broadcast tracker. Launch with `lolworlds live` or via `lolworlds app`."""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import time

import altair as alt
import pandas as pd
import streamlit as st

from lolworlds import ingame
from lolworlds.chart_theme import TOKENS, themed
from lolworlds.live import LiveTracker, Match, Replay, UTC, load_context, series_probability


def probability_chart(history, blue, tokens):
    points = history[["minute", "p_blue"]].copy()
    base = alt.Chart(points).encode(
        x=alt.X("minute:Q", title="Game minute (sample clock)"),
        y=alt.Y("p_blue:Q", title="Blue win probability", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("minute:Q", format=".1f"), alt.Tooltip("p_blue:Q", format=".1%")])
    line = base.mark_line(color=tokens["series"][0], strokeWidth=2, point=True)
    end = points.tail(1).assign(label=lambda d: [f"{blue} {p:.1%}" for p in d.p_blue])
    label = alt.Chart(end).mark_text(align="right", dy=-13, color=tokens["ink"], fontSize=12).encode(
        x="minute:Q", y="p_blue:Q", text="label:N")
    return themed((line + label).properties(height=340, title=f"{blue} · blue side"), tokens)


@st.cache_resource
def serving():
    model, metadata = ingame.load_model()
    return model, metadata, load_context()


@st.cache_data(ttl=60)
def cached_series_market(blue: str, red: str, start=None) -> dict[str, dict]:
    """Blue-oriented prices within eight hours of this series' scheduled start."""
    if start is None:
        return {}  # no dated series (including replay): never guess from team names alone
    try:
        from lolworlds import prereg
        start = pd.Timestamp(start)
        start = start.tz_convert(None) if start.tzinfo else start
        # current_markets includes one hour before `now`. Retain long-running Bo5s.
        mk = prereg.current_markets(now=(start - pd.Timedelta(hours=7)).tz_localize("UTC"),
                                    horizon_hours=15, retries=1)
        res = {}
        for source in ("polymarket", "kalshi"):
            price, row = prereg._price_for(mk, source, blue, red, start)
            if row is not None:
                res[source] = {"price": price, "volume": row.volume}
        return res
    except Exception:
        return {}


def series_header(match, blue, red) -> str:
    """'Game 3 of a Bo3 · LYON 1–1 LØS' (blue team first), from the official series score."""
    parts = [f"Game {match.number}" + (f" of a Bo{match.best_of}" if match.best_of else "")]
    if match.blue_wins is not None and match.red_wins is not None:
        parts.append(f"{blue} {match.blue_wins}–{match.red_wins} {red}")
    return " · ".join(parts)


def render(pipeline, blue, red, p_series, match, tokens):
    if match and match.match_id != "replay":
        st.markdown(f"### {series_header(match, blue, red)}")
    st.subheader(f"Blue: {blue}  ·  Red: {red}")
    if pipeline.history.empty:
        st.info("Waiting for the first in-game frame (champion select or loading).")
    else:
        last = pipeline.history.iloc[-1]
        c1, c2 = st.columns(2)
        c1.metric(f"{blue} · blue win probability", f"{pipeline.probability:.1%}",
                  f"{pipeline.delta * 100:+.2f} percentage points since last frame")
        c2.metric("Game minute", f"{last.minute:.1f}")
        table = pd.DataFrame([{"Side": side, "Team": name,
                               **{field.title(): int(last[f"{p}_{field}"])
                                  for field in ("gold", "kills", "towers", "dragons", "barons")}}
                              for side, name, p in (("Blue", blue, "b"), ("Red", red, "r"))])
        st.dataframe(table, hide_index=True, width="stretch")
        st.altair_chart(probability_chart(pipeline.history, blue, tokens), width="stretch", theme=None)
        with st.expander("Table view · win probability"):
            st.dataframe(pipeline.history[["ts", "minute", "p_blue"]], hide_index=True, width="stretch")
        st.caption(f"Last predicted frame: {last.ts}. Finished outcome frames are excluded from the model.")
    if match:
        score = f"{match.blue_wins}–{match.red_wins}" if match.blue_wins is not None and match.red_wins is not None else "unavailable"
        st.caption(f"Series score ({blue}–{red}): {score} · Best of {match.best_of or '?'} · Game {match.number}")
    market_start = match.start if match and match.match_id != "replay" else None
    markets = cached_series_market(blue, red, market_start)
    if p_series is None:
        st.info("Series odds unavailable while the current result, series score or format is pending.")
        if markets:
            st.markdown("##### Pre-match prediction markets")
            m_cols = st.columns(len(markets))
            for i, (src, m) in enumerate(markets.items()):
                m_cols[i].metric(f"{blue} ({src.capitalize()})", f"{m['price']:.1%}")
            st.caption("Market prices from open order books (informational only, not betting advice).")
    else:
        if markets:
            st.markdown("##### Series probability vs market")
            cols = st.columns(2)
            with cols[0]:
                st.caption(f"**{blue}** (blue)")
                b_cols = st.columns(1 + len(markets))
                b_cols[0].metric("Model", f"{p_series:.1%}")
                for i, (src, m) in enumerate(markets.items(), start=1):
                    p_m = m["price"]
                    gap = p_series - p_m
                    b_cols[i].metric(src.capitalize(), f"{p_m:.1%}", f"{gap:+.1%} gap")
            with cols[1]:
                st.caption(f"**{red}** (red)")
                r_cols = st.columns(1 + len(markets))
                r_cols[0].metric("Model", f"{1 - p_series:.1%}")
                for i, (src, m) in enumerate(markets.items(), start=1):
                    p_m_red = 1 - m["price"]
                    gap_red = (1 - p_series) - p_m_red
                    r_cols[i].metric(src.capitalize(), f"{p_m_red:.1%}", f"{gap_red:+.1%} gap")
            st.caption("Live prediction markets (Polymarket / Kalshi). Gap is model minus market for research and calibration tracking (informational only, not betting advice).")
        else:
            a, b = st.columns(2)
            a.metric(f"{blue} wins series", f"{p_series:.1%}")
            b.metric(f"{red} wins series", f"{1 - p_series:.1%}")
    st.caption("Later games use side-averaged pre-game ratings and are treated as independent.")


@st.cache_data(ttl=300, show_spinner=False)
def recent_replays(limit: int = 40) -> list[dict]:
    """Recent games with saved frames, newest first: {id, label}."""
    from lolworlds import data as _data
    root = _data.ROOT / "data/frames/pro"
    if not (root / "index.csv").exists():
        return []
    idx = pd.read_csv(root / "index.csv", dtype={"esports_game_id": str}).sort_values("start", ascending=False)
    out = []
    for r in idx.itertuples():
        if (root / f"{r.esports_game_id}.parquet").exists():
            when = pd.Timestamp(r.start).strftime("%b %d")
            out.append({"id": r.esports_game_id,
                        "label": f"{when} · {str(r.league).upper()} · {r.blue} vs {r.red} · game {r.number}"})
        if len(out) >= limit:
            break
    return out


@st.cache_data(ttl=300, show_spinner=False)
def next_worlds_match():
    """(label, start) of the next unstarted Worlds series with known teams, or None."""
    from lolworlds import schedule
    try:
        events = schedule.worlds_events()
    except Exception:  # noqa: BLE001
        return None
    now = dt.datetime.now(UTC).isoformat()
    for e in sorted(events, key=lambda e: e.get("startTime", "")):
        teams = [t.get("name") for t in (e.get("match") or {}).get("teams", [])]
        if e.get("state") == "unstarted" and e.get("startTime", "") >= now[:19] and len(teams) == 2                 and all(t and t != "TBD" for t in teams):
            return f"{teams[0]} vs {teams[1]} · {e.get('blockName', '')}", e["startTime"]
    return None


def next_match_note():
    nxt = next_worlds_match()
    if not nxt:
        return
    label, start = nxt
    t = dt.datetime.fromisoformat(start.replace("Z", "+00:00"))
    left = t - dt.datetime.now(UTC)
    hours = max(0, int(left.total_seconds() // 3600))
    when = f"in {hours // 24} d {hours % 24} h" if hours >= 24 else f"in {hours} h {int(left.total_seconds() // 60) % 60} min"
    st.markdown(f"**Next Worlds match:** {label} · {t:%a %b} {t.day}, {t:%H:%M} UTC ({when})")
    st.caption("This page follows it automatically when it goes live. Meanwhile, replay a recent game above.")


def live_page(replay=None, league=None, speed=None, feed_delay=None):
    st.title("Live game tracker")
    st.caption("Unofficial lolesports feed · estimates can lag the broadcast; feed delay and broadcast delay differ.")
    mode = os.environ.get("LOLWORLDS_THEME") or ("dark" if getattr(st.context.theme, "type", "light") == "dark" else "light")
    tokens = TOKENS[mode]
    try:
        model, metadata, context = serving()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Cannot load the serving model/ratings: {exc}. Run lolworlds ingame-train and draft-train first.")
        return

    # Fall back to session_state or query_params
    if replay is None:
        replay = st.session_state.get("live_replay", st.query_params.get("replay"))
    games = recent_replays()
    REPLAY = "Replay a recent game"
    # a newly opened ?replay= link (or --replay) selects replay mode; afterwards the switch decides
    qp = st.query_params.get("replay")
    if qp and qp != st.session_state.get("live_qp_seen"):
        st.session_state.live_qp_seen = qp
        st.session_state.live_mode_choice = REPLAY
        st.session_state.live_replay_pick = st.session_state.live_last_replay = str(qp)
    elif replay and "live_mode_choice" not in st.session_state:
        st.session_state.live_mode_choice = REPLAY
        st.session_state.live_last_replay = str(replay)
    m1, m2 = st.columns([2, 5])
    mode_choice = m1.radio("Mode", ["Live", REPLAY], horizontal=True, key="live_mode_choice",
                           label_visibility="collapsed")
    if mode_choice == "Live":
        st.session_state.pop("live_replay", None)
        replay = None
    else:
        last = st.session_state.get("live_last_replay")
        options = {g["id"]: g["label"] for g in games}
        if last and last not in options:
            options = {last: f"Game {last}", **options}
        if not options:
            m2.info("No saved games yet: run `lolworlds pro-frames` to collect some.")
            return
        if st.session_state.get("live_replay_pick") not in options:
            st.session_state.live_replay_pick = last if last in options else next(iter(options))
        picked = m2.selectbox("Game", list(options), format_func=options.get, key="live_replay_pick",
                              label_visibility="collapsed")
        st.session_state.live_replay = st.session_state.live_last_replay = replay = picked
    if league is None:
        league = st.session_state.get("live_league", st.query_params.get("league", ""))
    if speed is None:
        raw_speed = st.session_state.get("live_speed", st.query_params.get("speed", 60.0))
        speed = raw_speed
    if feed_delay is None:
        raw_delay = st.session_state.get("live_feed_delay", st.query_params.get("feed_delay", 60))
        feed_delay = raw_delay

    def numeric_option(value, convert, default, label):
        try:
            result = convert(value)
            if not math.isfinite(result):
                raise ValueError("non-finite number")
            return result
        except (TypeError, ValueError, OverflowError):
            st.warning(f"Invalid {label}; using {default}.")
            return default

    speed = numeric_option(speed, float, 60., "replay speed")
    feed_delay = numeric_option(feed_delay, int, 60, "feed delay")

    if replay:
        speed_val = st.sidebar.number_input("Replay speed (game seconds / second)", min_value=.1,
                                            max_value=3600., value=max(.1, min(3600., float(speed))),
                                            key="live_replay_speed_input", persist_state="session")
        best_of = st.sidebar.selectbox("Replay best of", [1, 3, 5], index=2,
                                       key=f"live_replay_best_of_{replay}", persist_state="session")
        wins_b = st.sidebar.number_input("Blue series wins before this game", 0, best_of // 2, 0,
                                         key=f"live_replay_blue_wins_{replay}", persist_state="session")
        wins_r = st.sidebar.number_input("Red series wins before this game", 0, best_of // 2, 0,
                                         key=f"live_replay_red_wins_{replay}", persist_state="session")
        playing = st.sidebar.toggle("Play replay", value=True, key="live_replay_playing", persist_state="session")
        restart = st.sidebar.button("Restart replay")
        key = replay
        if st.session_state.get("replay_key") != key or restart:
            try:
                st.session_state.replay = Replay(replay, model, metadata, context)
            except (OSError, ValueError, KeyError) as exc:
                st.error(f"Cannot open replay: {exc}")
                return
            st.session_state.replay_key = key
            st.session_state.replay_elapsed = 0.
            st.session_state.replay_tick = time.monotonic()
        elif st.session_state.get("live_mode") != "replay":
            st.session_state.replay_tick = time.monotonic()
        st.session_state.live_mode = "replay"
        st.caption("Replay uses today's ratings; sides are checked against ChainCC. Series scores are not stored "
                   "with the frames, so set the score before this game in the sidebar.")

        @st.fragment(run_every=1.)
        def replay_view():
            replay_inst = st.session_state.replay
            now = time.monotonic()
            if playing:
                st.session_state.replay_elapsed += (now - st.session_state.replay_tick) * speed_val / 60
            st.session_state.replay_tick = now
            try:
                replay_inst.advance(float(replay_inst.frames.minute.iloc[0]) + st.session_state.replay_elapsed)
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Invalid replay frame: {exc}")
                return
            if replay_inst.prior.warning:
                st.warning(replay_inst.prior.warning)
            if replay_inst.pipeline.state == "finished":
                st.success("Game over · finished frame received. Official result is not stored in the replay.")
            elif replay_inst.complete:
                st.success("Replay complete · end of saved frames. The collector omits the finished outcome frame.")
            elif replay_inst.pipeline.state == "paused":
                st.warning("Replay · game paused")
            else:
                st.info("Replay · playing" if playing else "Replay · playback paused")
            match = Match("replay", "Replay", replay_inst.blue, replay_inst.red, replay_inst.game_id,
                          replay_inst.number, best_of, wins_b, wins_r, "inProgress", None, True)
            render(replay_inst.pipeline, replay_inst.blue, replay_inst.red,
                   series_probability(match, replay_inst.prior, replay_inst.pipeline), match, tokens)

        replay_view()
    else:
        st.session_state.live_mode = "live"
        with st.sidebar.expander("Feed settings"):
            league_str = st.text_input("League (slug, name or id; empty = any)", value=league or "",
                                       key="live_league_input", persist_state="session")
            delay_num = st.number_input("Feed delay (seconds behind live)", 0, 600,
                                        max(0, min(600, int(feed_delay))), step=10,
                                        key="live_delay_input", persist_state="session")
        key = (league_str, delay_num)
        if st.session_state.get("live_key") != key:
            st.session_state.tracker = LiveTracker(model, metadata, context, league=league_str or None, delay=delay_num)
            st.session_state.live_key = key
            st.session_state.pop("selected_match", None)

        @st.fragment(run_every=10.)
        def live_view():
            tracker = st.session_state.tracker
            selected = st.session_state.get("selected_match")
            tracker.poll(match_id=selected)
            if len(tracker.matches) > 1:
                choices = {m.match_id: m.label for m in tracker.matches}
                chosen = st.selectbox("Match to follow", list(choices), format_func=choices.get,
                                      key="match_selector")
                if chosen != selected:
                    st.session_state.selected_match = chosen
                    tracker.next_poll = None
                    tracker.poll(match_id=chosen)
            status = {"in_game": "Live · game in progress", "paused": "Paused · last estimate retained",
                      "finished": "Game over · waiting for official result",
                      "between_games": "Between games · waiting for the next game",
                      "game_starting": "Champion select · the game starts soon",
                      "series_finished": "Series finished", "select_match": "Select a match above",
                      "waiting": "No live game found · checking again every 10 seconds"}.get(tracker.status, tracker.status)
            if tracker.match and tracker.match.active and not tracker.caught_up and tracker.status == "in_game":
                status = "Loading game history · catching up"
            if tracker.error and tracker.status == "in_game":
                status = "Connection interrupted · last received game state"
            st.info(status)
            if tracker.status in ("waiting", "series_finished") and not (tracker.match and tracker.match.active):
                next_match_note()
            for warning in tracker.warnings(dt.datetime.now(UTC)):
                st.warning(warning)
            if tracker.pipeline and tracker.match:
                render(tracker.pipeline, tracker.match.blue, tracker.match.red,
                       series_probability(tracker.match, tracker.prior, tracker.pipeline), tracker.match, tokens)

        live_view()


def main():
    try:
        st.set_page_config(page_title="Live LoL win probability", layout="wide")
    except Exception:
        pass
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--replay")
    parser.add_argument("--league")
    parser.add_argument("--speed", type=float, default=None)
    parser.add_argument("--feed-delay", type=int, default=None)
    args, _ = parser.parse_known_args()
    live_page(replay=args.replay, league=args.league, speed=args.speed, feed_delay=args.feed_delay)


if __name__ == "__main__":
    main()
