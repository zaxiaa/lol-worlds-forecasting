"""Entry point for the private Hugging Face Space.

Locally, use `uv run lolworlds app` instead. See docs/hosting.md.
"""
import os
import runpy
import sys
from pathlib import Path

import streamlit as st

# A non-editable `pip install .` also installs a wheel. Prefer this checkout so
# repo-relative config/data paths still point at the Space workspace.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lolworlds import hosting, scheduler, storage


@st.cache_resource(show_spinner="Preparing data and models (first start only)...")
def _ready():
    url = os.environ.get("LOLWORLDS_MODELS_URL")
    if url is None:
        try:
            url = st.secrets.get("LOLWORLDS_MODELS_URL")
        except FileNotFoundError:  # no secrets file locally
            url = None
    hosting.ensure_ready(url)
    store = storage.get_store()
    if isinstance(store, storage.HFStore):
        for prefix in ("reports", "predictions"):
            store.download_dir(prefix, Path(__file__).parent / prefix)
    return True


_ready()
scheduler.start()
runpy.run_path(str(Path(__file__).parent / "src" / "lolworlds" / "app.py"), run_name="__main__")
