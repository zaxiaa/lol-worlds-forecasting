"""Unified Streamlit multipage application.

Pages:
- Today
- Forecast
- Model quality
- Backtests
- Regions
- Draft assistant
- Live game
- Markets

Launch with:
    uv run lolworlds app
Or open a specific page directly:
    uv run lolworlds dashboard
    uv run lolworlds draft-app
    uv run lolworlds live
"""
from __future__ import annotations

import argparse
import streamlit as st

from lolworlds.dashboard import backtests_page, forecast_page, quality_page, regions_page
from lolworlds.draft.app import draft_page
from lolworlds.live_app import live_page
from lolworlds.markets_page import markets_page
from lolworlds.today_page import today_page

try:
    st.set_page_config(page_title="Worlds 2026 Unified App", layout="wide")
except Exception:
    pass

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--page", default=None)
parser.add_argument("--league", default=None)
parser.add_argument("--replay", default=None)
parser.add_argument("--speed", type=float, default=None)
parser.add_argument("--feed-delay", type=int, default=None)
args, _ = parser.parse_known_args()

def render_live_page():
    # Keep explicit CLI arguments distinct from session defaults, as in the standalone app.
    live_page(replay=args.replay, league=args.league, speed=args.speed, feed_delay=args.feed_delay)

# Determine initial page to activate
qp_page = st.query_params.get("page")
requested_slug = (qp_page or args.page or "today").lower().replace("_", "-")

page_slug_map = {
    "today": "today",
    "forecast": "forecast",
    "model-quality": "model-quality",
    "quality": "model-quality",
    "backtests": "backtests",
    "backtest": "backtests",
    "regions": "regions",
    "region": "regions",
    "draft-assistant": "draft-assistant",
    "draft-app": "draft-assistant",
    "draft": "draft-assistant",
    "live-game": "live-game",
    "live": "live-game",
    "markets": "markets",
    "market": "markets",
}
active_page = page_slug_map.get(requested_slug, "forecast")

pages = [
    st.Page(today_page, title="Today", url_path="today", default=(active_page == "today")),
    st.Page(forecast_page, title="Forecast", url_path="forecast", default=(active_page == "forecast")),
    st.Page(quality_page, title="Model quality", url_path="model-quality", default=(active_page == "model-quality")),
    st.Page(backtests_page, title="Backtests", url_path="backtests", default=(active_page == "backtests")),
    st.Page(regions_page, title="Regions", url_path="regions", default=(active_page == "regions")),
    st.Page(draft_page, title="Draft assistant", url_path="draft-assistant", default=(active_page == "draft-assistant")),
    st.Page(render_live_page, title="Live game", url_path="live-game", default=(active_page == "live-game")),
    st.Page(markets_page, title="Markets", url_path="markets", default=(active_page == "markets")),
]

# pages registered by url path, so other pages can link to them (st.page_link needs the registered page)
pages_by_slug = {p.url_path: p for p in pages}
st.session_state["_pages"] = pages_by_slug
nav = st.navigation(pages)
if nav.title != "Live game":
    st.session_state.pop("live_mode", None)
st.sidebar.caption(
    "Data: [ChainCC open data](https://chaincc.lol) (CC BY 4.0), "
    "[GPTilt](https://huggingface.co/datasets/gptilt/lol-esports-matches) / Leaguepedia (CC BY-SA 3.0), and the unofficial lolesports feed. "
    "Market prices: Polymarket and Kalshi public APIs. Not affiliated with Riot Games. Not betting advice."
)
nav.run()
