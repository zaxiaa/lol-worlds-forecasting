"""Shared training replay must preserve features, RNG draws and causal updates."""
from copy import deepcopy

import numpy as np
import pandas as pd

from lolworlds.draft.features import Decayed
from lolworlds.draft.predict import build_dataset
from lolworlds.draft.sequence import GameDraft, ROLES
from lolworlds.draft.value import build_value_dataset, value_frame, value_row


def _drafts():
    champs = [f"C{i}" for i in range(10)]
    players = {t: {r: f"{t}-{r}" for r in ROLES} for t in ("a", "b")}
    roles = {t: dict(zip(picks, ROLES)) for t, picks in (("a", champs[:5]), ("b", champs[5:]))}
    actions = [("a", "ban", None)] + [(t, "pick", c) for t, picks in
               (("a", champs[:5]), ("b", champs[5:])) for c in picks]
    dates = ["2024-01-01", "2025-01-01", "2025-01-01", "2026-06-01", "2026-08-01", "2026-08-02"]
    drafts = [GameDraft(str(i), pd.Timestamp(date), "LCK", "26.1", "a", "b", "a" if i % 2 else "b",
                        i % 2, deepcopy(actions), deepcopy(players), deepcopy(roles))
              for i, date in enumerate(dates)]
    drafts[3].actions = drafts[3].actions[:-1]  # incomplete draft has no value row
    drafts[4].league = "minor"  # still updates history, but emits no training rows
    drafts += [deepcopy(drafts[-1])]  # repeated IDs keep the first value row only
    empty = deepcopy(drafts[-1])
    empty.game_id, empty.actions = "empty", [("a", "ban", None)]
    drafts.append(empty)
    return champs, drafts


def test_shared_replay_matches_separate_features_and_final_store():
    champs, drafts = _drafts()
    elo = {g.game_id: .2 for g in drafts if g.game_id != "2"}  # missing prior
    separate = build_value_dataset(drafts, champs, elo)
    reference = build_dataset(drafts, champs, seed=17)
    rows, calls = [], []

    def collect(g, store):
        calls.append(g.game_id)
        row = value_row(g, store, elo)
        if row is not None:
            rows.append(row)

    shared = build_dataset(drafts, champs, seed=17, on_game=collect)
    assert calls == ["1", "2", "3", "5"]
    assert separate.game_id.tolist() == ["1", "5"]
    pd.testing.assert_frame_equal(value_frame(rows), separate, check_exact=True)
    for expected, actual in zip(reference[:3], shared[:3]):
        np.testing.assert_array_equal(actual, expected)
    pd.testing.assert_frame_equal(reference[3], shared[3], check_exact=True)
    before, after = reference[4], shared[4]
    np.testing.assert_array_equal(before.seen, after.seen)
    assert before.now == after.now
    for name, counter in vars(before).items():
        if isinstance(counter, Decayed):
            other = getattr(after, name)
            assert counter.t == other.t and counter.v.keys() == other.v.keys()
            for key in counter.v:
                np.testing.assert_array_equal(counter.v[key], other.v[key])


def test_shared_value_features_exclude_current_and_future_outcomes():
    champs, drafts = _drafts()
    elo = dict.fromkeys((g.game_id for g in drafts), .2)

    def collect_frame(games):
        rows = []
        def collect(g, store):
            row = value_row(g, store, elo)
            if row is not None:
                rows.append(row)
        build_dataset(games, champs, on_game=collect)
        return value_frame(rows)

    before = collect_frame(drafts)
    changed = deepcopy(drafts)
    for g in changed[1:]:
        g.y_first = 1 - g.y_first
        g.roles = {}
    after = collect_frame(changed)
    # Game 1's own outcome/realized roles are labels or future updates only.
    pd.testing.assert_series_equal(before.drop(columns="y").iloc[0], after.drop(columns="y").iloc[0],
                                   check_exact=True)
