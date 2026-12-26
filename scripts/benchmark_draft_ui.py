"""Offline real-engine click-to-board benchmark. Run with .venv/Scripts/python.

Measures server emission through AppTest, not browser paint or network transport.
The 20-step flow alternates predicted chips and type-to-select search. Rollouts
run normally in the background; only feed and Data Dragon I/O are replaced.
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]


def workspace_temp(*args, **kwargs):
    path = ROOT / ".tmp-cache" / f"draft-benchmark-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return str(path)


def main():
    with patch("tempfile.mkdtemp", workspace_temp):
        from streamlit.testing.v1 import AppTest
    from lolworlds.draft import app, ddragon, matches

    catalog = json.loads((ROOT / "tests/fixtures/ddragon.json").read_text(encoding="utf-8"))
    started, marks = [0.], []
    original = app.board_html

    def board(*args, **kwargs):
        html = original(*args, **kwargs)
        marks.append((time.perf_counter() - started[0]) * 1000)
        return html

    results = {"board_ms": [], "board_and_predictions_ms": [], "full_run_ms": []}
    with patch.object(matches, "match_choices", return_value=[]), \
         patch.object(ddragon, "load_catalog", return_value=catalog), \
         patch.object(app, "board_html", board):
        at = AppTest.from_string("from lolworlds.draft.app import draft_page\ndraft_page()", default_timeout=30).run()
        assert not at.exception
        try:
            for step in range(20):
                marks.clear()
                started[0] = time.perf_counter()
                if step % 2:
                    at.selectbox(key="draft_search").select_index(0).run()
                else:
                    next(b for b in at.button if b.key and b.key.startswith("draft_chip_")).click().run()
                assert not at.exception
                results["board_ms"].append(round(marks[0], 1))
                results["board_and_predictions_ms"].append(round(at.session_state["draft_board_ms"], 1))
                results["full_run_ms"].append(round((time.perf_counter() - started[0]) * 1000, 1))
        finally:
            e = app.engine()
            app.estimate_jobs(f"{e.ctx['snapshot']}:{id(e)}").close()
    print(json.dumps({"samples": results, "summary": {
        k: {"min": min(v), "median": round(statistics.median(v), 1), "max": max(v)}
        for k, v in results.items()}}, indent=2))


if __name__ == "__main__":
    main()
