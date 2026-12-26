"""Model report pages: Forecast, Model quality, Backtests, Regions.

Run them in the unified app (`uv run lolworlds app`) or on their own as one tabbed
report (`uv run lolworlds dashboard`, which runs this file).

Forecast fits and simulates on demand with cached state; the other pages read
the latest reports/ JSON/CSV.
Colors follow the dataviz reference palette; light and dark steps are selected
separately, and the 3 categorical slots used were validated all-pairs in both modes
(aqua is < 3:1 on the light surface, so every chart has direct labels and a table).
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from lolworlds import data
from lolworlds.chart_theme import TOKENS, current_mode, themed as _themed


def theme() -> tuple[dict, str]:
    """(tokens, mode) for this run; LOLWORLDS_THEME forces a mode (render checks without a browser)."""
    mode = current_mode()
    return TOKENS[mode], mode


def themed(chart: alt.Chart, tokens: dict | None = None) -> alt.Chart:
    return _themed(chart, tokens or theme()[0])


def show(chart, frame: pd.DataFrame, caption: str | None = None):
    st.altair_chart(themed(chart), width="stretch", theme=None)
    if caption:
        st.caption(caption)
    with st.expander("Table view"):
        st.dataframe(frame, hide_index=True, width="stretch")


def reports_dir():
    return data.ROOT / "reports"


def snapshot_name() -> str:
    return data.latest_snapshot().name


def report_path(prefix: str, ext: str = "json"):
    """This snapshot's report, else the newest one with the same prefix (e.g. the
    in-game report when the latest fetch didn't retrain it)."""
    reports = reports_dir()
    exact = reports / f"{prefix}_{snapshot_name()}.{ext}"
    if exact.exists():
        return exact
    older = sorted(reports.glob(f"{prefix}_20*.{ext}"))
    return older[-1] if older else exact


def load_json(name):
    f = reports_dir() / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def load_report(prefix: str):
    f = report_path(prefix)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def provenance():
    st.caption(f"Data snapshot {snapshot_name()}. Every number on this page comes from held-out (future) data, "
               "never from games the models were fit on.")


# ------------------------------------------------------------------ forecast
def forecast_section():
    from lolworlds.forecast_ui import render_forecast

    T, mode = theme()
    fc = render_forecast(T)
    if fc is None:
        return
    stages = ["knockouts", "semis", "final", "champion"]
    # once the Swiss is over, eliminated teams are rows of zeros: show the teams still alive
    if (fc.knockouts == 1).sum() >= 8:
        fc = fc[fc.knockouts > 0]
    top = fc.sort_values("champion", ascending=False)
    top_n = top[top.champion >= 0.001]
    c1, c2 = st.columns([3, 2])
    with c1:
        base = alt.Chart(top_n).encode(
            y=alt.Y("team:N", sort=list(top_n.team), title=None),
            x=alt.X("champion:Q", axis=alt.Axis(format="%", tickCount=5), title="P(win Worlds)"),
            tooltip=["team", "record", "region",
                     *[alt.Tooltip(f"{s}:Q", format=".1%", title=f"P({s})") for s in stages]])
        bars = base.mark_bar(color=T["series"][0], cornerRadiusEnd=4, height=14)
        labels = base.transform_filter("datum.champion >= 0.01").mark_text(
            align="left", dx=4, color=T["ink2"], fontSize=12).encode(text=alt.Text("champion:Q", format=".1%"))
        show((bars + labels).properties(title="Title odds", height=26 * len(top_n)),
             top_n[["team", "region", "record", "champion"]])
    with c2:
        nice = {"knockouts": "Knockouts", "semis": "Semis", "final": "Final", "champion": "Title"}
        long = fc.melt(id_vars=["team", "record"], value_vars=stages, var_name="stage", value_name="p")
        long["stage"] = long.stage.map(nice)
        order = list(fc.sort_values(["champion", "knockouts"], ascending=False).team)
        heat = alt.Chart(long).encode(
            x=alt.X("stage:N", sort=list(nice.values()), title=None,
                    axis=alt.Axis(orient="top", labelAngle=0, domain=False, ticks=False)),
            y=alt.Y("team:N", sort=order, title=None),
            tooltip=["team", "record", "stage", alt.Tooltip("p:Q", format=".1%")])
        cells = heat.mark_rect(stroke=T["surface"], strokeWidth=2, cornerRadius=2).encode(
            color=alt.Color("p:Q", scale=alt.Scale(domain=[0, 1], range=T["seq"]),
                            legend=alt.Legend(title="probability", format="%", orient="bottom")))
        txt = heat.mark_text(fontSize=11).encode(
            text=alt.Text("p:Q", format=".0%"),
            # high p is the dark end of the ramp in light mode but the light end in dark mode
            color=alt.condition(f"datum.p > {0.55 if mode == 'light' else 0.75}",
                                alt.value("#ffffff" if mode == "light" else "#0b0b0b"),
                                alt.value(T["ink"])))
        show((cells + txt).properties(title="Probability of reaching each stage", height=26 * len(order), width=320),
             fc[["team", "record", *stages]])


# ------------------------------------------------------------------ model quality
def quality_section():
    T, mode = theme()
    bt = load_report("backtest")
    if bt and "reliability" in bt:
        rows = []
        for key, label in (("games_intl", "International games"), ("series_intl", "International series")):
            for r in bt["reliability"][key]:
                if r["n"]:
                    rows.append({"set": label, "predicted": r["pred"], "observed": r["actual"], "n": r["n"], "bin": r["bin"]})
        rel = pd.DataFrame(rows)
        names = ["International games", "International series"]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color=T["muted"], strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
        enc = dict(x=alt.X("predicted:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="predicted win probability"),
                   y=alt.Y("observed:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="observed win rate"),
                   color=alt.Color("set:N", scale=alt.Scale(domain=names, range=T["series"][:2]), title=None))
        tip = ["set", "bin", "n", alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("observed:Q", format=".1%")]
        lines = alt.Chart(rel).mark_line(strokeWidth=2).encode(**enc)
        pts = alt.Chart(rel).mark_circle(size=64, opacity=1, stroke=T["surface"], strokeWidth=2).encode(**enc, tooltip=tip)
        end = rel.sort_values("predicted").groupby("set").tail(1)
        lab = alt.Chart(end).mark_text(align="left", dx=8, fontSize=12, color=T["ink2"]).encode(
            x="predicted:Q", y="observed:Q", text="set:N")
        g = bt["test_games_intl"]
        show((diag + lines + pts + lab).properties(title="Reliability of pre-game win probabilities (2025-26, held out)", height=380),
             rel, f"On the dashed line, predictions match reality. Games: n={g['n']}, log-loss "
                  f"{g['region_elo_calibrated']:.3f} (coin flip 0.693). Series: n={bt['test_series_intl']['n']}, "
                  f"log-loss {bt['test_series_intl']['with_extra_noise']:.3f}. Sparse bins are noisy: hover for n.")

    c1, c2 = st.columns(2)
    dm = load_report("draft_models")
    if dm:
        rows = []
        for split, label in (("test", "All majors, Aug-Oct 2026"), ("worlds2026", "Worlds 2026")):
            for who, name in (("model", "Draft model"), ("popularity", "Popularity baseline")):
                d = dm["pick"].get(f"{who}_{split}")
                if d:
                    for k in ("top1", "top5", "top10"):
                        rows.append({"games": label, "model": name, "k": k.replace("top", "top "), "accuracy": d["all"][k]})
        acc = pd.DataFrame(rows)
        names = ["Draft model", "Popularity baseline"]
        base = alt.Chart(acc).encode(
            x=alt.X("k:N", sort=["top 1", "top 5", "top 10"], title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=names),
            y=alt.Y("accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="actual next pick/ban in top k"),
            tooltip=["games", "model", "k", alt.Tooltip("accuracy:Q", format=".1%")])
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke=T["surface"], strokeWidth=2).encode(
            color=alt.Color("model:N", scale=alt.Scale(domain=names, range=T["series"][:2]), title=None))
        txt = base.transform_filter("datum.model == 'Draft model'").mark_text(dy=-6, fontSize=11, color=T["ink2"]).encode(
            text=alt.Text("accuracy:Q", format=".0%"))
        with c1:
            show((bars + txt).properties(height=260, width=170).facet(
                column=alt.Column("games:N", title=None, header=alt.Header(labelColor=T["ink2"], labelFontSize=12)))
                .properties(title="Next pick/ban prediction"), acc,
                "Fearless-locked champions are excluded for both. Win-probability gain from the draft over ratings: "
                f"{dm['value']['elo_only']['logloss'] - dm['value']['draft+elo']['logloss']:+.4f} log-loss (not significant).")
    ig = load_report("ingame")
    if ig:
        cal = pd.DataFrame(ig["calibration"]).dropna(subset=["pred", "actual"])
        diag2 = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            color=T["muted"], strokeDash=[4, 4], strokeWidth=1).encode(x="x:Q", y="y:Q")
        enc = dict(x=alt.X("pred:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="predicted"),
                   y=alt.Y("actual:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="observed"))
        tip = ["n", alt.Tooltip("pred:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%")]
        line = alt.Chart(cal).mark_line(strokeWidth=2, color=T["series"][0]).encode(**enc)
        pts = alt.Chart(cal).mark_circle(size=64, opacity=1, color=T["series"][0], stroke=T["surface"], strokeWidth=2).encode(**enc, tooltip=tip)
        with c2:
            end = cal.tail(1)
            label = alt.Chart(end).mark_text(align="right", dx=-8, dy=12, color=T["ink2"]).encode(
                x="pred:Q", y="actual:Q", text=alt.value("In-game model"))
            show((diag2 + line + pts + label).properties(title="In-game win probability: held-out pro reliability", height=300),
                 cal, f"Serving {ig.get('default_model', 'tv-logit')} variant: {ig.get('default_variant', 'snapshot v0')}. "
                 "Frame-weighted reliability; frames within each game are correlated.")

        curves = load_report("ingame_curves")
        if curves and curves.get("games"):
            games = {g["game_id"]: g for g in curves["games"]}
            selected = st.selectbox("Held-out pro game", list(games),
                                    format_func=lambda k: f"{games[k]['date'][:10]}: {games[k]['blue']} vs "
                                    f"{games[k]['red']} ({games[k]['league']}, {games[k]['esports_game_id']})")
            game = games[selected]
            frames = pd.DataFrame(game["frames"])
            frames["blue"], frames["red"], frames["winner"] = game["blue"], game["red"], game["winner"]
            enc = dict(x=alt.X("minute:Q", title="in-game minute"),
                       y=alt.Y("p_blue:Q", title=f"P({game['blue']} wins)",
                               scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")))
            line = alt.Chart(frames).mark_line(strokeWidth=2, color=T["series"][0]).encode(
                **enc, tooltip=["minute", "blue", "red", "winner", alt.Tooltip("p_blue:Q", format=".1%")])
            ends = frames.tail(1).assign(label=lambda d: d.blue + " " + d.p_blue.map(lambda p: f"{p:.0%}"))
            labels = alt.Chart(ends).mark_text(align="right", dx=-6, dy=-12, fontSize=12, color=T["ink2"]).encode(
                **enc, text="label:N")
            half = alt.Chart(pd.DataFrame({"p_blue": [.5]})).mark_rule(
                color=T["muted"], strokeDash=[4, 4], strokeWidth=1).encode(y="p_blue:Q")
            show((half + line + labels).properties(title="Held-out win-probability trajectory", height=300),
                 frames, f"Blue: {game['blue']}. Red: {game['red']}. Actual winner: {game['winner']}. "
                 f"Variant {curves['variant']}; every point comes from the pro test split.")

        if ig.get("importance_by_minute"):
            nice = {"gold_diff": "Gold", "kill_diff": "Kills", "cs_diff": "CS", "level_diff": "Levels",
                    "tower_diff": "Towers", "dragon_diff": "Dragons", "baron_diff": "Barons",
                    "inhib_diff": "Inhibitors", "soul_point_diff": "Soul point", "soul_diff": "Dragon soul",
                    "elder_diff": "Elder buff", "baron_buff_diff": "Baron buff", "inhib_down_diff": "Inhibs down",
                    "prior_logit": "Pre-game strength", "minute": "Minute", "domain_pro": "Pro domain"}
            rows = [{"bucket": bucket, "feature": nice.get(f, f), "mean_abs_contribution": value, "n": d["n"]}
                    for bucket, d in ig["importance_by_minute"].items() for f, value in d["mean_abs_contribution"].items()]
            importance = pd.DataFrame(rows)
            # "(0, 5]" -> "0-5": short axis labels that fit under a 48 px column
            short = lambda b: "–".join(x.strip(" ([]") for x in b.split(","))
            importance["minutes"] = importance.bucket.map(short)
            order = [short(b) for b in ig["importance_by_minute"]]
            feature_order = importance.groupby("feature").mean_abs_contribution.mean().sort_values(ascending=False).index.tolist()
            heat = alt.Chart(importance).encode(
                x=alt.X("minutes:N", sort=order, title="in-game minute", axis=alt.Axis(labelAngle=0, labelFontSize=11)),
                y=alt.Y("feature:N", sort=feature_order, title=None),
                tooltip=["bucket", "feature", "n", alt.Tooltip("mean_abs_contribution:Q", format=".3f")])
            cells = heat.mark_rect(stroke=T["surface"], strokeWidth=2, cornerRadius=2).encode(
                color=alt.Color("mean_abs_contribution:Q", scale=alt.Scale(range=T["seq"]),
                                legend=alt.Legend(title="mean |coefficient x value| (logits)", orient="bottom")))
            maximum = importance.mean_abs_contribution.max()
            labels = heat.mark_text(fontSize=11).encode(
                text=alt.Text("mean_abs_contribution:Q", format=".1f"),
                color=alt.condition(f"datum.mean_abs_contribution > {maximum * (0.55 if mode == 'light' else 0.75)}",
                                    alt.value("#ffffff" if mode == "light" else "#0b0b0b"), alt.value(T["ink"])))
            show((cells + labels).properties(title="What matters by minute: held-out pro frame attributions",
                                            height=330, width=alt.Step(48)),
                 importance, "Pre-game strength matters most in the first 10 minutes; from then on gold leads, "
                 "peaking around minutes 25–30, with dragons and levels next. These are model attributions among "
                 "correlated features, not causal effects.")
            with st.expander("Details by minute bucket"):
                st.caption(ig["importance_interpretation"] + " " + ig.get("solo_queue_caveat", ""))


# ------------------------------------------------------------------ backtests
def backtests_section():
    T, _ = theme()
    bt = load_report("backtest")
    tb = load_json("tournament_backtest.json")
    te = load_json("tournament_events.json")
    if te:
        names = {"region_elo": "Region Elo", "plain_elo": "Plain Elo", "uniform": "Uniform (every team equal)"}
        cps = {"pre_event": "Before event", "pre_knockout": "Before knockouts"}
        pools = {"worlds": "Worlds (3)", "non_worlds": "MSI, First Stand, EWC (6)", "all": "All 9 events"}
        rows = [{"events": pools[pl], "checkpoint": cps[c], "model": names[m], "RPS": te["pooled"][pl][c][m]["rps"]}
                for pl in pools for c in cps for m in names if m in te["pooled"][pl][c]]
        rps = pd.DataFrame(rows)
        order = list(names.values())
        base = alt.Chart(rps).encode(
            x=alt.X("checkpoint:N", sort=list(cps.values()), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=order),
            y=alt.Y("RPS:Q", title="ranked probability score (lower is better)"),
            tooltip=["events", "checkpoint", "model", alt.Tooltip("RPS:Q", format=".4f")])
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke=T["surface"], strokeWidth=2).encode(
            color=alt.Color("model:N", scale=alt.Scale(domain=order, range=T["series"]), title=None))
        txt = base.mark_text(dy=-6, fontSize=10, color=T["ink2"]).encode(text=alt.Text("RPS:Q", format=".3f"))
        show((bars + txt).properties(height=300, width=alt.Step(40)).facet(
                 column=alt.Column("events:N", sort=list(pools.values()), title=None,
                                   header=alt.Header(labelColor=T["ink2"], labelFontSize=12)))
             .properties(title="International tournament forecasts, re-fit before each event (2023-2026)"),
             rps, "Worlds alone (3 events) made Region Elo look overconfident before the knockouts; across all 9 "
                  "events it beats both baselines at both checkpoints. Skipped events: "
                  + (", ".join(x["event"].replace("_", " ") for x in te.get("skipped") or []) or "none") + ".")
    c2 = None
    if tb and not te:
        names = {"region_elo": "Region Elo", "plain_elo": "Plain Elo", "uniform": "Uniform (every team equal)"}
        cps = {"pre_swiss": "Before Swiss", "pre_knockout": "Before knockouts"}
        rows = [{"checkpoint": cps[c], "model": names[m], "RPS": tb["pooled"][c][m]["rps"],
                 "champion log-loss": tb["pooled"][c][m]["stages"]["champion"]["log_loss"]}
                for c in cps for m in names if m in tb["pooled"][c]]
        rps = pd.DataFrame(rows)
        order = list(names.values())
        base = alt.Chart(rps).encode(
            x=alt.X("checkpoint:N", sort=list(cps.values()), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("model:N", sort=order),
            y=alt.Y("RPS:Q", title="ranked probability score (lower is better)"),
            tooltip=["checkpoint", "model", alt.Tooltip("RPS:Q", format=".4f"),
                     alt.Tooltip("champion log-loss:Q", format=".3f")])
        bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke=T["surface"], strokeWidth=2).encode(
            color=alt.Color("model:N", scale=alt.Scale(domain=order, range=T["series"]), title=None))
        txt = base.mark_text(dy=-6, fontSize=11, color=T["ink2"]).encode(text=alt.Text("RPS:Q", format=".3f"))
        # 64 px per bar keeps the three value labels from colliding
        c1, c2 = st.columns([3, 2])
        with c1:
            show((bars + txt).properties(title="Worlds 2023-2025 placement forecasts, re-fit before each event",
                                         height=320, width=alt.Step(64)),
                 rps, "Three tournaments only, so differences are noisy. Region Elo beats both baselines before the "
                      "Swiss; before the knockouts it is overconfident, which a tournament-level uncertainty "
                      "calibration is being fit to fix.")
    if bt:
        lg = pd.DataFrame([{"league": k, "rating": v} for k, v in bt["league_ratings"].items()][:10])
        lg = lg.sort_values("rating", ascending=False)
        lo, hi = min(lg.rating.min(), 0), max(lg.rating.max(), 0)
        # explicit order: layered filtered marks break sort="-x"; padding leaves room for end labels
        b = alt.Chart(lg).encode(y=alt.Y("league:N", sort=list(lg.league), title=None),
                                 x=alt.X("rating:Q", title="league strength (rating points)",
                                         scale=alt.Scale(domain=[lo - 60 if lo < 0 else 0, hi + 50])),
                                 tooltip=["league", alt.Tooltip("rating:Q", format=".0f")])
        with c2 if c2 is not None else st.container():
            pos = b.transform_filter("datum.rating >= 0").mark_text(align="left", dx=4, fontSize=11, color=T["ink2"])
            neg = b.transform_filter("datum.rating < 0").mark_text(align="right", dx=-4, fontSize=11, color=T["ink2"])
            show((b.mark_bar(color=T["series"][0], cornerRadiusEnd=4, height=14)
                  + pos.encode(text=alt.Text("rating:Q", format=".0f"))
                  + neg.encode(text=alt.Text("rating:Q", format=".0f")))
                 .properties(title="League strength, learned from international games", height=280),
                 lg, "Relative scale (leagues start at 0). Only Worlds, MSI, First Stand and EWC games move "
                     "these; tier-2 cups don't. Legacy league names can linger in the top 10.")


# ------------------------------------------------------------------ regions
def regions_section():
    T, _ = theme()
    rs = load_json("region_styles.json")
    if not rs:
        st.info("Run `uv run lolworlds region-styles` to generate the regional analysis.")
        return
    metrics = rs["primary"]["metrics"]
    leagues = {"lck": "LCK", "lpl": "LPL", "lec": "LEC", "msi": "MSI", "worlds": "Worlds"}
    picks = [("kills_per_minute", "Kills per minute", ".2f"), ("first_tower_min", "First tower (min)", ".1f"),
             ("first_dragon_min", "First dragon (min)", ".1f"), ("gold_diff_volatility", "Gold swing (gold/min)", ".0f"),
             ("comeback_15m_2k", "Comeback when 2k+ behind at 15 min (%)", ".0f"), ("game_length", "Game length (min)", ".1f")]
    st.caption("Per-league estimates with 95% bootstrap intervals (1,426 games with per-minute data, 2026). "
               "Differences that survive a false-discovery-rate correction across all 596 tests: LEC leads are "
               "least safe; LCK takes first dragon later than LEC; LCK and LPL fight more than LEC; MSI was the "
               "bloodiest, fastest event; LCK gold swings are largest.")
    cols = st.columns(3)
    for i, (key, title, fmt) in enumerate(picks):
        m = metrics[key]
        sc = m.get("scale", 1.0)
        d = pd.DataFrame([{"league": leagues[lg], "estimate": v["estimate"] * sc, "low": v["ci_low"] * sc,
                           "high": v["ci_high"] * sc, "games": v["n"]}
                          for lg, v in m["per_league"].items() if lg in leagues])
        enc = dict(y=alt.Y("league:N", sort=list(leagues.values()), title=None))
        tip = ["league", "games", alt.Tooltip("estimate:Q", format=fmt), alt.Tooltip("low:Q", format=fmt),
               alt.Tooltip("high:Q", format=fmt)]
        ci = alt.Chart(d).mark_rule(color=T["series"][0], strokeWidth=2).encode(
            x=alt.X("low:Q", title=None, scale=alt.Scale(zero=False)), x2="high:Q", tooltip=tip, **enc)
        pt = alt.Chart(d).mark_circle(size=80, color=T["series"][0], opacity=1, stroke=T["surface"],
                                      strokeWidth=2).encode(x="estimate:Q", tooltip=tip, **enc)
        lab = alt.Chart(d).mark_text(dy=-11, fontSize=11, color=T["ink2"]).encode(
            x="estimate:Q", text=alt.Text("estimate:Q", format=fmt), **enc)
        with cols[i % 3]:
            show((ci + pt + lab).properties(title=title, height=200), d)


# ------------------------------------------------------------------ pages (unified app)
def forecast_page():
    st.title("Worlds 2026 forecast")
    forecast_section()


def quality_page():
    st.title("Model quality")
    provenance()
    quality_section()


def backtests_page():
    st.title("Backtests")
    provenance()
    backtests_section()


def regions_page():
    st.title("Regional play styles")
    regions_section()


def main():
    """Standalone tabbed report (`lolworlds dashboard`)."""
    st.set_page_config(page_title="Worlds 2026 model report", layout="wide")
    st.title("Worlds 2026: model report")
    st.caption("Forecasts simulate future results; model-quality and backtest metrics use held-out data.")
    tab_fc, tab_q, tab_bt, tab_rg = st.tabs(["Forecast", "Model quality", "Backtests", "Regions"])
    with tab_fc:
        forecast_section()
    with tab_q:
        quality_section()
    with tab_bt:
        backtests_section()
    with tab_rg:
        regions_section()


if __name__ == "__main__":
    main()
