"""Markets report page: upcoming series odds vs prediction markets and pre-registered log."""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from lolworlds import data, prereg
from lolworlds.chart_theme import TOKENS, current_mode, themed


@st.cache_resource
def cached_fit(snapshot: Path):
    """Read-only fitted ratings shared across price refreshes for this snapshot."""
    from lolworlds.cli import fit_model
    return fit_model(snapshot, verbose=False, retune=False)[:3]


@st.cache_data(ttl=60)
def cached_upcoming_markets(snapshot: Path):
    try:
        return prereg.upcoming(snap=snapshot, markets=prereg.current_markets(retries=1), fit=cached_fit)
    except Exception:
        return pd.DataFrame(columns=[*prereg.COLUMNS, "gap_polymarket", "gap_kalshi", "kalshi_volume"])


def log_history(df_log: pd.DataFrame) -> pd.DataFrame:
    """Long table of every logged probability, oriented to one team per series.

    Columns: series, team, start, logged_at, forecaster, probability. A series is a
    team pair with starts within 8 h; rows logged with the teams reversed are flipped.
    """
    if df_log.empty:
        return pd.DataFrame(columns=["series", "team", "start", "logged_at", "forecaster", "probability"])
    df = df_log.assign(logged_at=pd.to_datetime(df_log.logged_at), start=pd.to_datetime(df_log.start))
    rows, keys = [], []
    for r in df.sort_values("start").itertuples():
        pair = tuple(sorted((r.team_a, r.team_b)))
        key = next((k for k in keys if k[0] == pair and abs(r.start - k[1]) <= pd.Timedelta(hours=8)), None)
        if key is None:
            key = (pair, r.start)
            keys.append(key)
        flip = r.team_a != pair[0]
        label = f"{pair[0]} vs {pair[1]} · {key[1]:%b %d}"
        for name, col in (("Model", "p_model"), ("Polymarket", "p_polymarket"), ("Kalshi", "p_kalshi")):
            v = getattr(r, col)
            if v is not None and not pd.isna(v):
                rows.append({"series": label, "team": pair[0], "start": key[1], "logged_at": r.logged_at,
                             "forecaster": name, "probability": 1 - float(v) if flip else float(v)})
    return pd.DataFrame(rows)


def history_chart(h: pd.DataFrame, tokens):
    names = ["Model", "Polymarket", "Kalshi"]
    team = h.team.iloc[0]
    # naive UTC timestamps: send them tagged "Z" so the renderer does not read them as local time
    h = h.assign(logged_at=pd.to_datetime(h.logged_at).dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    base = alt.Chart(h).encode(
        x=alt.X("utcyearmonthdatehoursminutes(logged_at):T", title="Logged at (UTC)",
                axis=alt.Axis(format="%b %d %H:%M", labelAngle=0, tickCount=6)),
        y=alt.Y("probability:Q", axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domain=[0, 1]),
                title=f"P({team} wins series)"),
        color=alt.Color("forecaster:N", scale=alt.Scale(domain=names, range=tokens["series"][:3]),
                        legend=alt.Legend(title="Forecaster", orient="top")),
        tooltip=["forecaster", alt.Tooltip("utcyearmonthdatehoursminutes(logged_at):T", title="logged (UTC)",
                                           format="%b %d %H:%M"),
                 alt.Tooltip("probability:Q", format=".1%")])
    lines = base.mark_line(strokeWidth=2)
    points = base.mark_point(filled=True, size=64, stroke=tokens["surface"], strokeWidth=2)
    last = h.sort_values("logged_at").groupby("forecaster").tail(1).sort_values("probability").copy()
    # nudge end labels apart (at least 4 points of probability) so close lines stay readable
    ys, prev = [], -1.0
    for v in last.probability:
        prev = max(v, prev + 0.08)
        ys.append(prev)
    last["label_y"] = ys
    last["label"] = [f"{f} {v:.1%}" for f, v in zip(last.forecaster, last.probability)]
    labels = alt.Chart(last).mark_text(align="left", dx=8, fontSize=12, color=tokens["ink2"]).encode(
        x="utcyearmonthdatehoursminutes(logged_at):T", y="label_y:Q", text="label:N")
    return (lines + points + labels).properties(
        height=320, title="How the prediction moved before the series", padding={"right": 120})


def markets_page():
    st.title("Model vs prediction markets")
    st.caption("Pre-match series probabilities compared to open Polymarket and Kalshi order books. "
               "Gap is model series probability minus market price. Shown as calibration and research "
               "information only, not as betting advice.")

    mode = current_mode()
    tokens = TOKENS[mode]

    st.subheader("Upcoming Worlds series")
    try:
        up = cached_upcoming_markets(data.latest_snapshot())
    except FileNotFoundError:
        up = None

    if up is not None and not up.empty:
        # Chart
        chart_rows = []
        for r in up.itertuples():
            label = f"{r.team_a} vs {r.team_b} (Bo{r.best_of})"
            chart_rows.append({"series": label, "forecaster": "Model", "probability": float(r.p_model), "team": r.team_a})
            if r.p_polymarket is not None and not pd.isna(r.p_polymarket):
                chart_rows.append({"series": label, "forecaster": "Polymarket", "probability": float(r.p_polymarket), "team": r.team_a})
            if r.p_kalshi is not None and not pd.isna(r.p_kalshi):
                chart_rows.append({"series": label, "forecaster": "Kalshi", "probability": float(r.p_kalshi), "team": r.team_a})

        if chart_rows:
            cdf = pd.DataFrame(chart_rows)
            names = ["Model", "Polymarket", "Kalshi"]
            base = alt.Chart(cdf).encode(
                y=alt.Y("series:N", title=None),
                x=alt.X("probability:Q", axis=alt.Axis(format="%", tickCount=5), scale=alt.Scale(domain=[0, 1]),
                        title="Series win probability (Team A)"),
                yOffset=alt.YOffset("forecaster:N", sort=names),
                tooltip=["series", "team", "forecaster", alt.Tooltip("probability:Q", format=".1%")]
            )
            bars = base.mark_bar(cornerRadiusEnd=4, height=12).encode(
                color=alt.Color("forecaster:N", scale=alt.Scale(domain=names, range=tokens["series"][:3]),
                                legend=alt.Legend(title="Forecaster", orient="top"))
            )
            labels = base.mark_text(align="left", dx=4, fontSize=11, color=tokens["ink2"]).encode(
                text=alt.Text("probability:Q", format=".1%")
            )
            chart = (bars + labels).properties(title="Upcoming Worlds series: model vs prediction markets",
                                               height=max(160, 36 * len(up) * 3))
            st.altair_chart(themed(chart, tokens), width="stretch", theme=None)

        # Table
        table_rows = []
        for r in up.itertuples():
            gap_pm = r.gap_polymarket if hasattr(r, "gap_polymarket") and r.gap_polymarket is not None and not pd.isna(r.gap_polymarket) else (
                (r.p_model - r.p_polymarket) if r.p_polymarket is not None and not pd.isna(r.p_polymarket) else None
            )
            gap_ks = r.gap_kalshi if hasattr(r, "gap_kalshi") and r.gap_kalshi is not None and not pd.isna(r.gap_kalshi) else (
                (r.p_model - r.p_kalshi) if r.p_kalshi is not None and not pd.isna(r.p_kalshi) else None
            )
            table_rows.append({
                "Start (UTC)": pd.Timestamp(r.start).strftime("%Y-%m-%d %H:%M"),
                "Series": f"{r.team_a} vs {r.team_b} (Bo{r.best_of})",
                "Team A": r.team_a,
                "Model": f"{r.p_model:.1%}",
                "Polymarket": f"{r.p_polymarket:.1%}" if r.p_polymarket is not None and not pd.isna(r.p_polymarket) else "—",
                "Poly Gap": f"{gap_pm:+.1%}" if gap_pm is not None else "—",
                "Poly Vol": f"${r.polymarket_volume:,.0f}" if r.polymarket_volume is not None and not pd.isna(r.polymarket_volume) else "—",
                "Kalshi": f"{r.p_kalshi:.1%}" if r.p_kalshi is not None and not pd.isna(r.p_kalshi) else "—",
                "Kalshi Gap": f"{gap_ks:+.1%}" if gap_ks is not None else "—",
                "Kalshi Vol": f"${r.kalshi_volume:,.0f}" if r.kalshi_volume is not None and not pd.isna(r.kalshi_volume) else "—",
            })
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")
        st.caption("Gap is model probability minus market price for Team A. Informational only, not betting advice.")
    else:
        st.info("No open prediction markets found for upcoming Worlds series within the next 8 days (or network offline).")

    st.divider()

    st.subheader("Pre-registered prediction log")
    st.caption("Append-only log of predictions recorded before series start (`predictions/worlds2026.csv`). "
               "The logged_at and start timestamps are UTC.")
    log_file = prereg.LOG
    if log_file.exists():
        try:
            df_log = pd.read_csv(log_file)
            if not df_log.empty:
                try:
                    hist = log_history(df_log)
                except (ValueError, TypeError) as exc:  # a malformed row must not hide the log table
                    hist = pd.DataFrame()
                    st.caption(f"History chart unavailable: {exc}")
                if not hist.empty:
                    options = list(dict.fromkeys(hist.sort_values("start", ascending=False).series))
                    pick = st.selectbox("Series", options, key="markets_history_series")
                    h = hist[hist.series == pick]
                    st.altair_chart(themed(history_chart(h, tokens), tokens), width="stretch", theme=None)
                    if h.logged_at.nunique() == 1:
                        st.caption("Logged once so far; the scheduled job adds a row every 2 hours until the start.")
                with st.expander("Table view · full prediction log"):
                    st.dataframe(df_log, hide_index=True, width="stretch")
            else:
                st.info("Prediction log exists but contains no rows yet.")
        except Exception as exc:
            st.warning(f"Could not load prediction log: {exc}")
    else:
        st.info("No prediction log found at `predictions/worlds2026.csv`. Run `lolworlds prereg-log` to log upcoming matches.")

    rep_md_file = prereg.ROOT / "reports" / "prereg_worlds2026.md"
    if rep_md_file.exists():
        st.divider()
        st.subheader("Pre-registered predictions scoring")
        try:
            content = rep_md_file.read_text(encoding="utf-8")
            st.markdown(content)
        except Exception as exc:
            st.warning(f"Could not load scoring report: {exc}")


def main():
    try:
        st.set_page_config(page_title="Markets: Model vs Prediction Markets", layout="wide")
    except Exception:
        pass
    markets_page()


if __name__ == "__main__":
    main()
