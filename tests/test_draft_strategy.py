"""Strategic histories are causal, role-aware, finite and compatible with serving."""
from copy import deepcopy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lolworlds.draft.features import (ALL_FEATURES, BASE_FEATURES, FEATURE_GROUPS,
                                      DraftState, FeatureStore, _days, replay)
from lolworlds.draft.predict import build_dataset
from lolworlds.draft.sequence import GameDraft, ORDER, ROLES
from lolworlds.draft.strategy import adoption_gate, paired_gains
from lolworlds.draft.strategy_features import (STRATEGY_VALUE_FEATURES, historical,
                                               strategy_columns, value_strategy_diff)
from lolworlds.draft.value import VALUE_FEATURES, value_frame, value_row


def games():
    champs = [f"C{i}" for i in range(24)]
    players = {t: {r: f"{t}-{r}" for r in ROLES} for t in ("a", "b")}
    actions, indices = [], {"F": 0, "S": 5}
    ban = 10
    for actor, kind, _ in ORDER:
        if kind == "pick":
            champ = champs[indices[actor]]
            indices[actor] += 1
        else:
            champ, ban = champs[ban], ban + 1
        actions.append(("a" if actor == "F" else "b", kind, champ))
    roles = {t: dict(zip(cs, ROLES)) for t, cs in (("a", champs[:5]), ("b", champs[5:10]))}
    drafts = [GameDraft(str(i), pd.Timestamp(date), "LCK", "26.1", "a", "b", "a", i % 2,
                        deepcopy(actions), deepcopy(players), deepcopy(roles), ("series", i // 2))
              for i, date in enumerate(("2024-01-01", "2025-01-01", "2026-06-01", "2026-08-01"))]
    return champs, drafts


def seeded():
    champs, drafts = games()
    store = FeatureStore(champs)
    for _ in range(20):
        store.update(drafts[0])
    return store, drafts


def test_all_strategy_features_exclude_current_and_future_labels_roles_and_actions():
    champs, drafts = games()

    def collect(ds):
        vals = []
        elo = dict.fromkeys([g.game_id for g in ds], .1)
        def on_game(g, store):
            vals.append(value_row(g, store, elo, feature_names=VALUE_FEATURES + STRATEGY_VALUE_FEATURES))
        X, y, group, meta, _ = build_dataset(ds, champs, features=ALL_FEATURES, on_game=on_game)
        return X, group, meta, value_frame(vals, feature_names=VALUE_FEATURES + STRATEGY_VALUE_FEATURES)

    before = collect(drafts)
    changed = deepcopy(drafts)
    # The current game's outcome and actual positions must not affect its rows.
    for g in changed[1:]:
        g.y_first = 1 - g.y_first
        g.roles = {t: {c: ROLES[(ROLES.index(r) + 1) % 5] for c, r in roles.items()}
                   for t, roles in g.roles.items()}
    # Changing an arbitrary future draft cannot affect this game either.
    changed[-1].actions.reverse()
    after = collect(changed)
    first_groups = before[2].loc[before[2].game_id == "1", "group"]
    first_rows = np.isin(before[1], first_groups)
    np.testing.assert_array_equal(before[0][first_rows], after[0][first_rows])
    pd.testing.assert_series_equal(before[3].drop(columns="y").iloc[0],
                                   after[3].drop(columns="y").iloc[0])
    assert np.isfinite(before[0]).all()


def test_replay_does_not_update_any_new_history_mid_game():
    champs, drafts = games()
    store = FeatureStore(champs)
    stream = replay(drafts, store)
    for _ in range(20):
        g, _, _, _ = next(stream)
        assert g.game_id == "0"
        assert not store.duo_n.v and not store.first_priority.v
    next(stream)
    assert store.duo_n.get(0, store.now).sum() > 0


def test_duos_use_actual_historical_roles_shrink_and_decay():
    store, drafts = seeded()
    now = store.now
    n = store.duo_n.get(0, now)
    assert n[0, 3, 4] == 20 and n[1, 1, 2] == 20
    assert n[0, 1, 2] == 0 and n[1, 3, 4] == 0
    np.testing.assert_allclose(store.duo_n.get(0, now + 120), n / 2)
    s = DraftState("a", "b", "pick", 9, True, 1, [4], [])
    cols = strategy_columns(store, s, now, set(FEATURE_GROUPS["duos"]))
    assert cols["bot_sup_lift"][3] > cols["bot_sup_lift"][0]
    assert cols["bot_sup_win"][3] < 0  # seeded a loses
    empty = FeatureStore(store.champions)
    h = historical(empty, now)
    assert np.all(h["lift"] == 0) and np.all(h["win"] == 0)
    # Empty histories remain finite even with no roles or lineups.
    assert np.isfinite(empty.step_features(s, now, feature_names=ALL_FEATURES)).all()


def test_counter_timing_reveals_and_second_team_final_pick():
    store, _ = seeded()
    names = set(FEATURE_GROUPS["timing"])
    s = DraftState("a", "b", "pick", 6, True, 1, [], [])
    early = strategy_columns(store, s, store.now, names)
    assert np.all(early["lane_last_role"] == 0)
    assert np.all(early["opp_lane_revealed"] == 0)
    s.own_picks, s.opp_picks, s.is_first = [1, 2, 3, 4], [5, 6, 7, 8, 9], False
    late = strategy_columns(store, s, store.now, names)
    assert late["lane_last_role"][0] < 0
    np.testing.assert_allclose(late["lane_last_role"], late["lane_final_pick"])
    features = store.step_features(s, feature_names=ALL_FEATURES)
    np.testing.assert_allclose(features[:, ALL_FEATURES.index("lane_last_role")],
                               features[:, ALL_FEATURES.index("lane_vs_opp")])
    np.testing.assert_allclose(late["opp_lane_revealed"], 1)
    assert np.all(late["opp_revealed_count"] == 5)
    s.is_first = True
    assert np.all(strategy_columns(store, s, store.now, names)["lane_final_pick"] == 0)


def test_blind_safety_uses_supported_lane_downside_and_only_early_interaction():
    store, _ = seeded()
    names = set(FEATURE_GROUPS["safety"])
    s = DraftState("a", "b", "pick", 6, True, 1)
    early = strategy_columns(store, s, store.now, names)
    assert early["lane_downside"][0] > 0
    assert early["lane_downside"][5] == 0
    assert early["lane_downside"][23] == 0  # no evidence
    assert early["blind_safety_early"][0] < 0
    s.own_picks = [1, 2, 3, 4]
    assert np.all(strategy_columns(store, s, store.now, names)["blind_safety_early"] == 0)


def test_ban_intent_is_team_specific_protective_and_decayed():
    store, drafts = seeded()
    names = set(FEATURE_GROUPS["ban_intent"])
    s = DraftState("a", "b", "ban", 13, True, 1, [0], [], own_players=drafts[0].players["a"])
    cols = strategy_columns(store, s, store.now, names)
    assert cols["ban_protect_picked"][5] > 0
    assert cols["opp_first_priority"][5] > 0
    assert cols["opp_first_priority"][0] == 0
    before = store.first_priority.get("b", store.now)
    np.testing.assert_allclose(store.first_priority.get("b", store.now + 21), before / 2)
    s.own_picks = []
    future = strategy_columns(store, s, store.now, names)
    assert future["ban_protect_likely"][5] > 0
    s.kind = "pick"
    assert all(np.all(v == 0) for v in strategy_columns(store, s, store.now, names).values())


def test_flex_ambiguity_is_posterior_after_candidate_and_early_interaction():
    store, _ = seeded()
    s = DraftState("a", "b", "pick", 6, True, 1)
    names = set(FEATURE_GROUPS["flex"])
    cols = strategy_columns(store, s, store.now, names)
    assert cols["role_ambiguous_after"][0] == 0  # strongly specialized
    assert cols["role_ambiguous_after"][23] == 1  # unseen, uniform roles
    assert cols["flex_early"][23] > cols["flex_early"][0]
    s.own_picks = [1, 2, 3, 4]
    assert np.all(strategy_columns(store, s, store.now, names)["flex_early"] == 0)


def test_value_strategy_uses_live_action_history_and_prior_store_only():
    store, drafts = seeded()
    g = drafts[0]
    actions = [store.idx[c] for _, _, c in g.actions]
    base = value_strategy_diff(store, list(range(5)), list(range(5, 10)), "a", "b",
                               g.players["a"], g.players["b"], store.now, actions)
    no_bans = [c if kind == "pick" else None for c, (_, kind, _) in zip(actions, ORDER)]
    without = value_strategy_diff(store, list(range(5)), list(range(5, 10)), "a", "b",
                                  g.players["a"], g.players["b"], store.now, no_bans)
    assert np.isfinite(base).all() and len(base) == len(STRATEGY_VALUE_FEATURES)
    # Bans in this synthetic fixture have no history: adding them changes no ban score.
    np.testing.assert_array_equal(base, without)
    # Priority denied is affected by a real known first-priority ban.
    actions[0] = 5
    new = value_strategy_diff(store, list(range(5)), list(range(5, 10)), "a", "b",
                              g.players["a"], g.players["b"], store.now, actions)
    assert new[STRATEGY_VALUE_FEATURES.index("priority_denied")] > base[STRATEGY_VALUE_FEATURES.index("priority_denied")]


def test_legacy_store_and_feature_subset_remain_compatible():
    store, _ = seeded()
    old = dict(vars(store))
    for name in ("duo_n", "duo_w", "first_priority", "first_opportunities"):
        old.pop(name)
    restored = FeatureStore.__new__(FeatureStore)
    restored.__setstate__(old)
    s = DraftState("a", "b", "pick", 6, True, 1)
    baseline = restored.step_features(s, feature_names=BASE_FEATURES)
    all_features = restored.step_features(s, feature_names=ALL_FEATURES)
    np.testing.assert_array_equal(baseline, all_features[:, :len(BASE_FEATURES)])
    clone = pickle.loads(pickle.dumps(restored))
    np.testing.assert_array_equal(clone.step_features(s, feature_names=BASE_FEATURES), baseline)


def test_bootstrap_pairs_entire_clusters_and_adoption_requires_significance_and_no_harm():
    # Unequal cluster sizes: estimates must retain row weights.
    before = np.array([[1., 2.], [1., 2.], [1., 2.], [0., 3.]])
    after = before + np.array([.1, -.2])
    comp = paired_gains(["s1", "s1", "s1", "s2"], before, after,
                         ["top5", "logloss"], draws=300)
    assert comp["games"] == 2
    assert comp["metrics"]["top5"]["before"] == .75
    np.testing.assert_allclose(comp["metrics"]["logloss"]["gain_ci"], [.2, .2])
    assert adoption_gate({"all": comp})
    unclear = deepcopy(comp)
    unclear["metrics"]["logloss"]["gain_ci"] = [-.001, .2]
    assert not adoption_gate({"all": unclear})
    harmful = deepcopy(comp)
    harmful["metrics"]["top5"].update(gain=-.006, gain_ci=[-.02, .01])
    assert not adoption_gate({"all": comp, "ban": harmful})


def test_draft_streamlit_app_loads_and_locks_in(tmp_path, monkeypatch):
    import tempfile
    import uuid
    def workspace_temp(*args, **kwargs):
        path = tmp_path / f"streamlit-{uuid.uuid4().hex}"
        path.mkdir()
        return str(path)
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "mkdtemp", workspace_temp)
        from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "src/lolworlds/draft/app.py").run(timeout=90)
    assert not app.exception
    next(b for b in app.button if b.key and b.key.startswith("draft_chip_")).click().run(timeout=90)
    assert not app.exception and len(app.metric) >= 4
    assert len(app.session_state.actions) == 1


def test_training_cache_matches_replay_column_subsets_and_rejects_wrong_snapshot(tmp_path, monkeypatch):
    from lolworlds.draft import strategy
    from lolworlds.draft.features import FEATURES
    from lolworlds.draft.predict import SPLITS
    import json
    champs, drafts = games()
    values = []
    def collect(g, store):
        values.append(value_row(g, store, dict.fromkeys([d.game_id for d in drafts], .1),
                                feature_names=VALUE_FEATURES + STRATEGY_VALUE_FEATURES))
    X, y, grp, meta, store = build_dataset(drafts, champs, features=ALL_FEATURES, on_game=collect)
    for name, array in (("X", X), ("y", y), ("grp", grp)):
        np.save(tmp_path / f"{name}.npy", array)
    meta.to_pickle(tmp_path / "meta.pkl")
    value_frame(values, feature_names=VALUE_FEATURES + STRATEGY_VALUE_FEATURES).to_pickle(tmp_path / "value.pkl")
    (tmp_path / "dataset.json").write_text(json.dumps({"snapshot": "fixture", "strategy_schema": strategy.STRATEGY_SCHEMA,
                                                     "features": ALL_FEATURES, "splits": SPLITS}))
    with open(tmp_path / "store.pkl", "wb") as f:
        pickle.dump(store, f)
    monkeypatch.setattr(strategy, "CACHE", tmp_path)
    cached = strategy.training_cache(Path("fixture"))
    np.testing.assert_array_equal(cached["pick"][0], X[:, [ALL_FEATURES.index(f) for f in FEATURES]])
    np.testing.assert_array_equal(cached["pick"][1], y)
    assert list(cached["value"].columns) == ["game_id", "date", "league", *VALUE_FEATURES, "elo", "first_blue", "y"]
    with pytest.raises(ValueError, match="snapshot/schema/splits"):
        strategy.training_cache(Path("different"))


def test_rollout_batch_reuses_equivalent_features_but_keeps_masks_and_ban_pools():
    from lolworlds.draft.engine import DraftEngine
    from types import SimpleNamespace
    store, _ = seeded()
    states = [DraftState("a", "b", "ban", 0, True, 1, unavailable={i}) for i in (0, 1)]
    engine = DraftEngine.__new__(DraftEngine)
    engine.store, engine.T = store, 1.
    engine.feature_names = BASE_FEATURES
    calls = []
    def predict(X, **kwargs):
        calls.append(len(X))
        return X[:, BASE_FEATURES.index("g_pick")]
    engine.model = SimpleNamespace(predict=predict)
    together = engine._dist(states, True)
    assert calls == [store.C]
    separately = np.vstack([engine._dist([s], True)[0] for s in states])
    np.testing.assert_allclose(together, separately)
    assert together[0, 0] == 0 and together[1, 1] == 0
    assert together[0, 1] > 0 and together[1, 0] > 0
    engine.feature_names = BASE_FEATURES + FEATURE_GROUPS["ban_intent"]
    calls.clear()
    engine._dist(states, True)
    assert calls == [2 * store.C]  # future own pool differs between these bans
