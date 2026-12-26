"""Shared dashboard/live chart colours and styling (safe to import without an app)."""
import os

import altair as alt

TOKENS = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
              "grid": "#e1e0d9", "axis": "#c3c2b7", "series": ["#2a78d6", "#eb6834", "#1baf7a"],
              "seq": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]},
    "dark": {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
             "grid": "#2c2c2a", "axis": "#383835", "series": ["#3987e5", "#d95926", "#199e70"],
             "seq": ["#0d366b", "#104281", "#184f95", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef"]},
}


def current_mode() -> str:
    """"light" or "dark": LOLWORLDS_THEME forces a mode (render checks without a browser),
    otherwise the running Streamlit app's theme."""
    import streamlit as st  # only needed inside an app
    return os.environ.get("LOLWORLDS_THEME") or ("dark" if getattr(st.context.theme, "type", "light") == "dark" else "light")


def themed(chart: alt.Chart, tokens: dict) -> alt.Chart:
    return (chart.configure(background=tokens["surface"], font="sans-serif")
            .configure_view(stroke=None)
            .configure_axis(gridColor=tokens["grid"], gridWidth=1, domainColor=tokens["axis"],
                            tickColor=tokens["axis"], labelColor=tokens["ink2"], titleColor=tokens["ink2"],
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=tokens["ink2"], titleColor=tokens["ink2"], orient="top", symbolType="circle")
            .configure_title(color=tokens["ink"], anchor="start", fontSize=14, fontWeight="normal"))
