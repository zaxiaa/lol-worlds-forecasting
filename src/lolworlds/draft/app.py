"""Live Fearless draft assistant. Also supports the legacy ``lolworlds draft-app``."""
from __future__ import annotations

import time
import uuid

import altair as alt
import pandas as pd
import streamlit as st

from lolworlds import ingame
from lolworlds.chart_theme import TOKENS, current_mode, themed
from lolworlds.draft import ddragon, matches
from lolworlds.draft.board import board_html
from lolworlds.draft.engine import DraftEngine, LiveGame
from lolworlds.draft.estimates import EstimateJobs, game_key, rollout_count
from lolworlds.draft.sequence import ORDER, ROLES
from lolworlds.series import p_series_state


@st.cache_resource
def worlds_field(names: tuple) -> list[str]:
    """Configured Worlds field, matching the canonical model team ids."""
    import yaml
    from lolworlds import data
    from lolworlds.odds import same_team
    try:
        cfg = yaml.safe_load((data.ROOT / "config/worlds2026.yaml").read_text(encoding="utf-8"))
    except OSError:
        return []
    out = []
    for t in cfg.get("teams", []):
        hits = [tid for tid, n in names if n == t["name"]] or [tid for tid, n in names if same_team(n, t["name"])]
        if hits and hits[0] not in out:
            out.append(hits[0])
    return out


@st.cache_resource
def engine() -> DraftEngine:
    return DraftEngine()


@st.cache_resource
def catalog():
    return ddragon.load_catalog(refresh=True)


@st.cache_resource(on_release=lambda jobs: jobs.close())
def estimate_jobs(model_key):
    return EstimateJobs()


@st.cache_resource
def ingame_model():
    return ingame.load_model()


def lock_champion(champion, expected):
    """Callbacks run before the one normal rerun; reject events from an old board."""
    actions = st.session_state.actions
    if tuple(actions) != expected or len(actions) >= len(ORDER):
        return
    if champion is None and ORDER[len(actions)][1] != "ban":
        return
    if champion is not None and champion not in st.session_state.get("draft_legal", []):
        return
    st.session_state.actions = actions + [champion]
    st.session_state.draft_redo = []
    st.session_state.draft_search = None
    st.session_state.draft_click_started = time.perf_counter()


def search_selected(expected):
    choice = st.session_state.draft_search
    if choice:
        lock_champion(choice, expected)


def undo():
    if st.session_state.actions:
        st.session_state.draft_redo = st.session_state.get("draft_redo", []) + [st.session_state.actions[-1]]
        st.session_state.actions = st.session_state.actions[:-1]
        st.session_state.draft_search = None
        st.session_state.draft_click_started = time.perf_counter()


def redo():
    pending = st.session_state.get("draft_redo", [])
    if pending:
        st.session_state.actions = st.session_state.actions + [pending[-1]]
        st.session_state.draft_redo = pending[:-1]
        st.session_state.draft_search = None
        st.session_state.draft_click_started = time.perf_counter()


def reset():
    st.session_state.actions = []
    st.session_state.draft_redo = []
    st.session_state.draft_search = None


def _apply_match(choice, names):
    details = matches.event_details(choice["id"]) if choice["id"] != "hint" else {}
    number, blue, first, known = matches.feed_defaults(choice, names, details)
    st.session_state.update(draft_team1=choice["a"], draft_team2=choice["b"],
                            draft_blue=blue, draft_first=first, draft_game_no=number,
                            draft_best_of=choice["best_of"], draft_wins1=choice["wins"][0],
                            draft_wins2=choice["wins"][1], draft_sides_known=known,
                            draft_details=details)


def select_match(names):
    chosen = st.session_state.draft_match
    if chosen != "custom":
        choice = next(c for c in st.session_state.draft_matches if c["id"] == chosen)
        _apply_match(choice, names)


def refresh_matches(names):
    matches.match_choices.clear()
    matches.event_details.clear()
    matches.game_metadata.clear()
    st.session_state.draft_matches = matches.match_choices(names)
    choice = next((c for c in st.session_state.draft_matches if c["id"] == st.session_state.get("draft_match")), None)
    if choice:
        _apply_match(choice, names)
        st.session_state.pop("draft_lock_context", None)


def custom_teams():
    st.session_state.draft_match = "custom"


def setup(e):
    """Feed requests occur only on initial setup, explicit refresh, or game changes."""
    names = tuple(sorted(e.ctx["names"].items()))
    if "draft_matches" not in st.session_state:
        st.session_state.draft_matches = matches.match_choices(names)
        if st.session_state.draft_matches:
            choice = st.session_state.draft_matches[0]
            st.session_state.draft_match = choice["id"]
            _apply_match(choice, names)
    choices = st.session_state.draft_matches
    options = {c["id"]: c["label"] for c in choices}
    options["custom"] = "Custom"
    if st.session_state.get("draft_match", "custom") not in options:
        st.session_state.draft_match = "custom"
    c1, c2 = st.columns([6, 1])
    c1.selectbox("Match", list(options), format_func=options.get, key="draft_match",
                 on_change=select_match, args=(names,), persist_state="session")
    c2.button("Refresh matches", on_click=refresh_matches, args=(names,))
    choice = next((c for c in choices if c["id"] == st.session_state.draft_match), None)
    with st.expander("Match setup", expanded=choice is None):
        pool = worlds_field(names) or sorted(e.ctx["lineups"], key=e.team_name)
        all_teams = sorted(e.ctx["lineups"], key=e.team_name)
        if not st.checkbox("Worlds teams only", True, key="draft_worlds_only", persist_state="session"):
            pool = all_teams
        pool = list(dict.fromkeys(pool + [t for t in (st.session_state.get("draft_team1"),
                                                     st.session_state.get("draft_team2")) if t in all_teams]))
        t1, t2 = st.columns(2)
        a = t1.selectbox("Team 1", pool, format_func=e.team_name, key="draft_team1", on_change=custom_teams,
                         persist_state="session")
        rest = [t for t in pool if t != a]
        if st.session_state.get("draft_team2") == a:
            st.session_state.draft_team2 = rest[0]
        b = t2.selectbox("Team 2", rest, format_func=e.team_name, key="draft_team2", on_change=custom_teams,
                         persist_state="session")
        feed_matches_teams = choice is not None and (a, b) == (choice["a"], choice["b"])
        for key in ("draft_blue", "draft_first"):
            if st.session_state.get(key) not in (a, b):
                st.session_state[key] = a
        s1, s2, s3 = st.columns(3)
        blue = s1.radio("Blue side", [a, b], format_func=e.team_name, horizontal=True,
                        key="draft_blue", persist_state="session")
        first = s2.radio("First pick", [a, b], format_func=e.team_name, horizontal=True,
                         key="draft_first", persist_state="session")
        # defaults live in session state (match selection sets them), so widgets get no default args
        for key, value in (("draft_best_of", 5), ("draft_game_no", 1), ("draft_wins1", 0), ("draft_wins2", 0)):
            st.session_state.setdefault(key, value)
        best_of = s3.radio("Series", [1, 3, 5], format_func=lambda n: f"Bo{n}", horizontal=True,
                           key="draft_best_of", persist_state="session")
        s1, s2, s3 = st.columns(3)
        number = s1.number_input("Game in series", 1, 5, key="draft_game_no", persist_state="session")
        wa = s2.number_input(f"{e.team_name(a)} wins", 0, 3, key="draft_wins1", persist_state="session")
        wb = s3.number_input(f"{e.team_name(b)} wins", 0, 3, key="draft_wins2", persist_state="session")
        if feed_matches_teams and not st.session_state.get("draft_sides_known"):
            st.caption("Feed sides unpublished; blue defaults to team 1, with first pick. Both are editable.")
    lock_key = (a, b, number, choice["id"] if feed_matches_teams else None)
    if st.session_state.get("draft_lock_context") != lock_key:
        details = matches.event_details(choice["id"]) if feed_matches_teams and choice["id"] != "hint" else None
        auto, source = matches.fearless_locks(e.ctx["recent_worlds"], a, b, number, e.champions, catalog(),
                                            details=details,
                                            start=choice.get("start") if feed_matches_teams else None)
        st.session_state.draft_lock_context = lock_key
        st.session_state.draft_locked = auto
        st.session_state.draft_lock_source = source
    st.caption(st.session_state.draft_lock_source)
    with st.expander("Advanced"):
        fearless = st.toggle("Fearless rules", True, key="draft_fearless", persist_state="session")
        used = st.multiselect("Locked by Fearless (picked earlier in series)", e.champions,
                              key="draft_locked", persist_state="session")
        maximum = st.slider("Maximum rollouts per estimate", 16, 128, 48, step=16,
                            key="draft_rollouts", persist_state="session")
        st.caption("Early bans use a quarter of this budget; middle steps use half. ± is Monte Carlo error, not model uncertainty.")
        players = {}
        for team in (a, b):
            with st.expander(f"{e.team_name(team)} lineup"):
                lu = e.ctx["lineups"].get(team, {})
                players[team] = {r: st.text_input(r, lu.get(r, ""), key=f"draft_player_{team}_{r}",
                                                persist_state="session") for r in ROLES}
    g = LiveGame(first, b if first == a else a, blue, players, number, used, fearless)
    wins = (wa, wb) if first == a else (wb, wa)
    return g, maximum, best_of, wins


def history_chart(g):
    rows = []
    for actions, estimate in st.session_state.wp_hist.items():
        if tuple(g.actions[:len(actions)]) == actions and len(actions) <= len(g.actions):
            rows.extend([{"Step": len(actions), "Team": team, "Win probability": p}
                         for team, p in ((g.first, estimate["p_first"]), (g.second, 1 - estimate["p_first"]))])
    if not rows:
        return
    e = engine()
    frame = pd.DataFrame(rows).replace({"Team": {g.first: e.team_name(g.first), g.second: e.team_name(g.second)}})
    t = TOKENS[current_mode()]
    blue, red = e.team_name(g.blue), e.team_name(g.second if g.blue == g.first else g.first)
    chart = alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X("Step:Q", scale=alt.Scale(domain=[0, 20]), axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Win probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("Team:N", scale=alt.Scale(domain=[blue, red], range=t["series"][:2]), legend=alt.Legend(title=None)),
        tooltip=["Team", "Step", alt.Tooltip("Win probability:Q", format=".1%")]).properties(height=220)
    st.altair_chart(themed(chart, t), width="stretch", theme=None)
    st.caption("Completed estimates along this draft path. Gaps mean a step was passed before its estimate finished.")


@st.fragment(run_every=.5)
def forecasts(g, maximum, best_of, wins, model_key, owner):
    if st.session_state.get("setup") != game_key(g) or tuple(st.session_state.actions) != tuple(g.actions):
        return
    e = engine()
    n = rollout_count(len(g.actions), maximum)
    job = estimate_jobs(model_key).request(model_key, game_key(g), tuple(g.actions), n, e, owner)
    elo = e.elo_only(g)
    wp = None
    if job.wp.done():
        try:
            wp = job.wp.result()
            st.session_state.wp_hist[tuple(g.actions)] = wp
        except Exception as exc:
            st.warning(f"Draft estimate unavailable: {exc}")
    p = wp["p_first"] if wp else elo
    future = .5 * (e.elo_only(LiveGame(g.first, g.second, g.first, g.players)) +
                   e.elo_only(LiveGame(g.first, g.second, g.second, g.players)))
    series = p_series_state(future, *wins, best_of, p_current=p)
    c1, c2 = st.columns(2)
    for col, team, probability, sp in ((c1, g.blue, p if g.blue == g.first else 1-p, series if g.blue == g.first else 1-series),
                                      (c2, g.second if g.blue == g.first else g.first, 1-p if g.blue == g.first else p,
                                       1-series if g.blue == g.first else series)):
        col.metric(f"{e.team_name(team)} · game win probability", f"{probability:.1%}",
                   help="Averaged over simulated completions of this draft." if wp else
                   "Ratings baseline while the draft estimate computes.")
        col.caption(f"± {wp['se'] * 100:.1f} pp simulation error" if wp else "Draft estimate computing…")
        if best_of > 1:
            col.metric(f"{e.team_name(team)} · wins Bo{best_of}", f"{sp:.1%}")
    if best_of > 1:
        st.caption(f"Series score {e.team_name(g.first)} {wins[0]}–{wins[1]} {e.team_name(g.second)}. "
                   f"This game includes {e.team_name(g.blue)}'s blue-side edge; later games use the ratings "
                   "baseline averaged over both sides, so the series can be closer than this game.")
    simulation = f"{n} simulated completions" if g.next_turn() else "Completed draft · no simulated completions"
    st.caption(f"{simulation} · ratings-only {e.team_name(g.first)} {elo:.1%}. "
               "Drafts move win probability only a little. Held-out draft + ratings log-loss 0.6354 vs ratings-only 0.6372; "
               "the strategic extension did not improve it reliably. See reports/draft_strategy.md and reports/draft_early.md.")
    details = st.expander("Win probability through the draft · evidence")
    with details:
        history_chart(g)
    with details:
        from lolworlds.data import ROOT
        st.markdown("The small draft signal is predictive, not a causal estimate of changing a champion.")
        for filename in ("draft_strategy.md", "draft_early.md"):
            path = ROOT / "reports" / filename
            if path.exists():
                st.download_button(f"Read {filename}", path.read_text(encoding="utf-8"), file_name=filename,
                                   mime="text/markdown", key=f"draft_report_{filename}")
    if g.next_turn() is not None:
        st.markdown(f"**Recommendations for {e.team_name(g.next_turn()[0])}**")
        if wp is not None and job.rec is not None and job.rec.done() and not job.rec.cancelled():
            try:
                rec = job.rec.result().copy()
                acting = p if g.next_turn()[0] == g.first else 1-p
                rec["Change (pp)"] = (rec.win_prob - acting) * 100
                rec["± SE bound (pp)"] = (rec.get("se", 0.) + wp["se"]) * 100
                st.dataframe(rec[["champion", "Change (pp)", "± SE bound (pp)", "win_prob"]], hide_index=True,
                             column_config={"Change (pp)": st.column_config.NumberColumn(format="%+.2f"),
                                            "± SE bound (pp)": st.column_config.NumberColumn(format="%.2f"),
                                            "win_prob": st.column_config.NumberColumn("Expected win probability", format="percent")},
                             width="stretch")
                st.caption("Change from the current estimate, in percentage points. ± uses candidate SE + current SE "
                           "as a conservative simulation-error bound; it excludes model uncertainty.")
            except Exception as exc:
                st.warning(f"Recommendations unavailable: {exc}")
        else:
            st.caption("Computing recommendations in the background. Champion input stays available.")


def manual_checkin(g):
    with st.expander("In-game check-in"):
        st.markdown("[Open the Live page for automatic game updates](./?page=live-game).")
        with st.expander("Manual inputs"):
            st.caption("Blue minus red; levels and inhibitors are team totals.")
            cols = st.columns(3)
            fields = [("minute", "Minute", 0., 90., 15.), ("gold_diff", "Blue gold lead", -15000, 15000, 0),
                      ("kill_diff", "Blue kill lead", -20, 20, 0), ("cs_diff", "Blue CS lead", -150, 150, 0),
                      ("tower_diff", "Blue tower lead", -11, 11, 0), ("dragon_diff", "Blue dragon lead", -10, 10, 0),
                      ("baron_diff", "Blue baron lead", -10, 10, 0), ("level_diff", "Blue summed team level lead", -85, 85, 0),
                      ("inhib_diff", "Blue inhibitor lead", -20, 20, 0)]
            row = {key: cols[i % 3].number_input(label, lo, hi, value, key=f"draft_manual_{key}")
                   for i, (key, label, lo, hi, value) in enumerate(fields)}
            if st.button("Calculate manual check-in"):
                e = engine()
                model, calibration = ingame_model()
                row.update(prior_logit=e.elo_logit_first(g) * (1 if g.blue == g.first else -1), domain_pro=1)
                p = ingame.predict(model, pd.DataFrame([row]), calibration)[0]
                st.metric(f"{e.team_name(g.blue)} (blue) win probability", f"{p:.1%}")


def draft_page():
    st.title("Fearless draft assistant")
    e = engine()
    g, maximum, best_of, wins = setup(e)
    key = game_key(g)
    if st.session_state.get("setup") != key:
        st.session_state.update(setup=key, actions=[], wp_hist={}, draft_redo=[], draft_search=None)
    g.actions = list(st.session_state.actions)
    st.session_state.setdefault("draft_owner", uuid.uuid4().hex)
    st.html(board_html(g, e.team_name, catalog()))
    turn = g.next_turn()
    expected = tuple(g.actions)
    if turn:
        st.subheader(f"Step {len(g.actions)+1}/20 · {e.team_name(turn[0])} to {turn[1]}")
        pred = e.next_action(g, top=len(e.champions))
        unavailable = set(g.actions) | (set(g.series_used) if g.fearless else set())
        legal = [c for c in pred.loc[pred.p > 0, "champion"] if c not in unavailable]
        st.session_state.draft_legal = legal
        likely = pred[pred.champion.isin(legal)].head(10)
        for start in (0, 5):
            for col, row in zip(st.columns(5), likely.iloc[start:start+5].itertuples()):
                col.button(f"{row.champion} · {row.p:.1%}", key=f"draft_chip_{row.champion}", width="stretch",
                           on_click=lock_champion, args=(row.champion, expected))
        st.selectbox("Search all legal champions — select to lock", sorted(legal), index=None,
                     placeholder="Type a champion, then Enter", key="draft_search",
                     on_change=search_selected, args=(expected,))
    else:
        st.success("Draft complete · all 20 steps locked.")
    controls = st.columns(4)
    controls[0].button("Undo", disabled=not g.actions, on_click=undo, width="stretch")
    controls[1].button("Redo", disabled=not st.session_state.draft_redo, on_click=redo, width="stretch")
    if turn and turn[1] == "ban":
        controls[2].button("Skip ban", on_click=lock_champion, args=(None, expected), width="stretch")
    controls[3].button("Reset draft", on_click=reset, width="stretch")
    if "draft_click_started" in st.session_state:
        st.session_state.draft_board_ms = (time.perf_counter() - st.session_state.pop("draft_click_started")) * 1000
    model_key = f"{e.ctx['snapshot']}:{id(e)}"
    st.divider()
    forecasts(g, maximum, best_of, wins, model_key, st.session_state.draft_owner)
    manual_checkin(g)
    st.caption(f"Models trained on data snapshot {e.ctx['snapshot']}. Fearless-locked champions: {len(g.series_used)}.")


def main():
    try:
        st.set_page_config(page_title="Fearless draft assistant", layout="wide")
    except Exception:
        pass
    if st.query_params.get("page") == "live-game":
        from lolworlds.live_app import live_page
        live_page()
    else:
        draft_page()


if __name__ == "__main__":
    main()
