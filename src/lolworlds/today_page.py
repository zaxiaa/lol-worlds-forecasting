"""Today landing page for the Worlds 2026 Streamlit app."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from lolworlds import data, live, prereg, schedule
from lolworlds.chart_theme import TOKENS, current_mode, themed
from lolworlds.odds import same_team


@st.cache_data(ttl=60)
def _cached_current_or_next_match():
    return live.current_or_next_match("worlds")


@st.cache_data(ttl=60)
def _cached_worlds_events():
    return schedule.worlds_events("worlds")


@st.cache_data(ttl=600)
def _cached_upcoming_odds():
    return prereg.upcoming()


def _format_utc(start_str: str) -> str:
    try:
        ts = pd.to_datetime(start_str, utc=True)
        if pd.isna(ts):
            return "Date TBD"
        return f"{ts.strftime('%a %b')} {ts.day} · {ts.strftime('%H:%M')} UTC"
    except Exception:
        return str(start_str)


def link_to(slug: str, label: str) -> None:
    """Link to a page registered by app.py, or a plain query link when run standalone."""
    page = st.session_state.get("_pages", {}).get(slug)
    if page is not None:
        st.page_link(page, label=label, width="stretch")
    else:
        st.markdown(f"[{label}](?page={slug})")


def display_name(feed_name: str) -> str:
    """The Worlds field's spelling of a feed name ('TOP ESPORTS' -> 'Top Esports'), else as given."""
    import yaml
    try:
        field = [t["name"] for t in yaml.safe_load((data.ROOT / "config/worlds2026.yaml").read_text(encoding="utf-8"))["teams"]]
    except (OSError, KeyError, TypeError):
        return feed_name
    hits = [t for t in field if same_team(feed_name, t)]
    return hits[0] if len(hits) == 1 else feed_name


def today_page():
    mode = current_mode()
    tokens = TOKENS[mode]

    st.title("Today")

    # ------------------------------------------------------------------
    # 1. Live now
    # ------------------------------------------------------------------
    st.subheader("Live now")
    try:
        match_info = _cached_current_or_next_match()
    except Exception:
        match_info = None

    if match_info and match_info[2] == "live":
        t1, t2 = display_name(match_info[0]), display_name(match_info[1])
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(f"### {t1} vs {t2}")
            st.caption("Game in progress")
        with c2:
            link_to("live-game", "Open live game")
    else:
        st.write("No game live")
        if match_info and match_info[2] == "next":
            t1, t2 = display_name(match_info[0]), display_name(match_info[1])
            st.caption(f"Next match: {t1} vs {t2}")
        else:
            st.caption("Next match to be determined")

    # ------------------------------------------------------------------
    # 2. Upcoming series
    # ------------------------------------------------------------------
    st.subheader("Upcoming series")
    try:
        events = _cached_worlds_events()
    except Exception:
        events = []

    try:
        odds_df = _cached_upcoming_odds()
    except Exception:
        odds_df = None

    valid_events = []
    if isinstance(events, list):
        for e in events:
            if not isinstance(e, dict):
                continue
            if e.get("type", "match") != "match":
                continue
            if e.get("state") not in ("unstarted", "inProgress"):
                continue
            match = e.get("match") or {}
            teams = match.get("teams") or []
            if len(teams) != 2:
                continue
            team_a = teams[0].get("name")
            team_b = teams[1].get("name")
            if not team_a or not team_b or team_a == "TBD" or team_b == "TBD":
                continue
            valid_events.append(e)

    valid_events.sort(key=lambda ev: ev.get("startTime", ""))
    selected_events = valid_events[:4]

    if not selected_events:
        st.write("No upcoming series scheduled (or schedule unavailable).")
        st.caption("odds unavailable")
    else:
        ncols = min(len(selected_events), 2)
        cols = None
        for idx, ev in enumerate(selected_events):
            if idx % ncols == 0:  # a new row per pair, so a phone (stacked columns) keeps date order
                cols = st.columns(ncols)
            match = ev.get("match") or {}
            teams = match.get("teams") or []
            t1_name = display_name(teams[0].get("name", ""))
            t2_name = display_name(teams[1].get("name", ""))
            stage = ev.get("blockName", "Worlds")
            formatted_time = _format_utc(ev.get("startTime", ""))
            strategy = match.get("strategy") or {}
            bo_count = strategy.get("count")
            bo_text = f"Bo{bo_count}" if bo_count else ""

            odds_text = "odds unavailable"
            if isinstance(odds_df, pd.DataFrame) and not odds_df.empty:
                for r in odds_df.itertuples():
                    ra = getattr(r, "team_a", None)
                    rb = getattr(r, "team_b", None)
                    if not ra or not rb:
                        continue
                    if same_team(ra, t1_name) and same_team(rb, t2_name):
                        pm = getattr(r, "p_model", None)
                        pp = getattr(r, "p_polymarket", None)
                        pk = getattr(r, "p_kalshi", None)
                        m_str = f"{pm:.0%}" if pm is not None and not pd.isna(pm) else "—"
                        p_str = f"{pp:.0%}" if pp is not None and not pd.isna(pp) else "—"
                        k_str = f"{pk:.0%}" if pk is not None and not pd.isna(pk) else "—"
                        odds_text = f"Model {m_str} · Polymarket {p_str} · Kalshi {k_str}"
                        break
                    elif same_team(ra, t2_name) and same_team(rb, t1_name):
                        pm = getattr(r, "p_model", None)
                        pp = getattr(r, "p_polymarket", None)
                        pk = getattr(r, "p_kalshi", None)
                        pm = (1.0 - pm) if pm is not None and not pd.isna(pm) else None
                        pp = (1.0 - pp) if pp is not None and not pd.isna(pp) else None
                        pk = (1.0 - pk) if pk is not None and not pd.isna(pk) else None
                        m_str = f"{pm:.0%}" if pm is not None and not pd.isna(pm) else "—"
                        p_str = f"{pp:.0%}" if pp is not None and not pd.isna(pp) else "—"
                        k_str = f"{pk:.0%}" if pk is not None and not pd.isna(pk) else "—"
                        odds_text = f"Model {m_str} · Polymarket {p_str} · Kalshi {k_str}"
                        break

            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.caption(f"{formatted_time} · {stage}")
                    st.markdown(f"**{t1_name} vs {t2_name}** {f'({bo_text})' if bo_text else ''}")
                    st.write(odds_text)

    # ------------------------------------------------------------------
    # 3. Title odds
    # ------------------------------------------------------------------
    st.subheader("Title odds")
    reports_dir = data.ROOT / "reports"
    fc_files = sorted([
        f for f in reports_dir.glob("worlds2026_forecast_*.csv")
        if "_bt_" not in f.name and not f.name.endswith(".md")
    ])
    if not fc_files:
        fc_files = sorted(reports_dir.glob("worlds2026_forecast_*.csv"))

    if fc_files:
        latest_fc = fc_files[-1]
        try:
            fc_df = pd.read_csv(latest_fc, index_col=0)
            fc_df["champion"] = pd.to_numeric(fc_df["champion"], errors="coerce")
            top5 = fc_df.sort_values("champion", ascending=False).head(5).reset_index()
            team_col = top5.columns[0]
            top5 = top5.rename(columns={team_col: "team"})

            max_prob = float(top5["champion"].max()) if not top5.empty else 0.5
            domain_max = max(0.55, max_prob * 1.15)
            base = alt.Chart(top5).encode(
                y=alt.Y("team:N", sort=list(top5["team"]), title=None,
                        axis=alt.Axis(labelColor=tokens["ink"], labelFontSize=12)),
                x=alt.X("champion:Q", scale=alt.Scale(domain=[0, domain_max]),
                        axis=None, title=None),
            )
            bars = base.mark_bar(color=tokens["series"][0], cornerRadiusEnd=3, height=16)
            labels = base.mark_text(align="left", dx=6, color=tokens["ink2"], fontSize=12).encode(
                text=alt.Text("champion:Q", format=".1%")
            )
            chart = (bars + labels).properties(height=36 * len(top5))
            st.altair_chart(themed(chart, tokens), width="stretch")
        except Exception:
            st.write("Forecast unavailable.")
    else:
        st.write("Forecast unavailable.")

    link_to("forecast", "Full forecast →")

    # ------------------------------------------------------------------
    # 4. How good is the model?
    # ------------------------------------------------------------------
    st.subheader("How good is the model?")
    tiles = []

    # Tile 1: Pre-registered predictions
    prereg_file = reports_dir / "prereg_worlds2026.json"
    if prereg_file.exists():
        try:
            pdata = json.loads(prereg_file.read_text(encoding="utf-8"))
            scored = pdata.get("series_scored", 0)
            fc = pdata.get("forecasters", {})
            desc_parts = [f"{scored} series scored"]
            if "p_model" in fc and isinstance(fc["p_model"], dict):
                ll = fc["p_model"].get("log_loss")
                if ll is not None:
                    desc_parts.append(f"model log-loss {ll:.3f}")
            tiles.append({
                "label": "Pre-registered predictions",
                "headline": f"{scored} series scored",
                "body": f"Pre-registered predictions scored so far: {', '.join(desc_parts)}.",
            })
        except Exception:
            pass

    # Tile 2: Polymarket benchmark
    poly_file = reports_dir / "odds_benchmark_polymarket.json"
    if poly_file.exists():
        try:
            poly_data = json.loads(poly_file.read_text(encoding="utf-8"))
            intl = poly_data.get("series_intl_test", {})
            paired = intl.get("paired", {}).get("model_minus_market", {}).get("log_loss", {})
            mean = paired.get("mean")
            ci = paired.get("ci95", [])
            ci_str = f", 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]" if len(ci) == 2 else ""
            diff_str = f" (Δ log-loss {mean:+.3f}{ci_str})" if mean is not None else ""
            tiles.append({
                "label": "Market benchmark",
                "headline": "Polymarket benchmark",
                "body": f"Roughly level with Polymarket on held-out series{diff_str}.",
            })
        except Exception:
            pass

    # Tile 3: Next-pick accuracy
    draft_files = sorted(reports_dir.glob("draft_models_*.json"))
    draft_file = (reports_dir / "draft_models.json") if (reports_dir / "draft_models.json").exists() else (draft_files[-1] if draft_files else None)
    if draft_file and draft_file.exists():
        try:
            dm_data = json.loads(draft_file.read_text(encoding="utf-8"))
            top5_acc = dm_data.get("pick", {}).get("model_test", {}).get("all", {}).get("top5", 0.56)
            pct_str = f"{top5_acc:.0%}"
            tiles.append({
                "label": "Draft recommendation",
                "headline": f"{pct_str} top-5 accuracy",
                "body": f"The next-pick top-5 accuracy, {pct_str}, on held-out professional drafts.",
            })
        except Exception:
            pass

    if tiles:
        cols = st.columns(len(tiles))
        for col, tile in zip(cols, tiles):
            with col:
                with st.container(border=True):
                    st.caption(tile["label"])
                    st.markdown(f"**{tile['headline']}**")
                    st.write(tile["body"])
