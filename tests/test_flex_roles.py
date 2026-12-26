import numpy as np
import pandas as pd
import pytest

from lolworlds.draft.features import FEATURES, DraftState, FeatureStore
from lolworlds.draft.sequence import ROLES, GameDraft, best_role_assignment, role_assignment_probs
from lolworlds.draft.value import draft_diff, team_draft_features


def test_flex_pick_keeps_top_open():
    # Flex pick: P(top)=0.51, P(mid)=0.46, P(other)=0.01 each.
    # Pure top candidate: P(top)=0.96, P(other)=0.01 each.
    rp = np.array([
        [0.51, 0.01, 0.46, 0.01, 0.01],
        [0.96, 0.01, 0.01, 0.01, 0.01],
    ])
    assign_p, open_p = role_assignment_probs([0], rp)
    assert open_p[0] == pytest.approx(0.49)
    assert open_p[0] > 0.4
    assert open_p[2] == pytest.approx(0.54)

    # Pure top laner (champ 1) still has substantial fit after the flex pick (champ 0).
    store = FeatureStore(["Flex", "PureTop", "OppTop"])
    store.role.add(0, 1.0, np.array([
        [51.0, 1.0, 46.0, 1.0, 1.0],
        [96.0, 1.0, 1.0, 1.0, 1.0],
        [96.0, 1.0, 1.0, 1.0, 1.0],
    ]))
    s = DraftState(
        acting="F", opponent="S", kind="pick", step=3, is_first=True, game_in_series=1,
        own_picks=[0], opp_picks=[2],
        own_players={r: f"F_{r}" for r in ROLES},
        opp_players={r: f"S_{r}" for r in ROLES},
    )
    F = store.step_features(s, now=1.0)
    fi = {f: i for i, f in enumerate(FEATURES)}
    assert F[1, fi["own_fit"]] > 0.4


def test_assignment_distribution_sums_to_one():
    rng = np.random.default_rng(42)
    raw = rng.dirichlet(np.ones(5), size=8)
    for k in range(1, 6):
        picks = list(range(k))
        assign_p, open_p = role_assignment_probs(picks, raw)
        assert assign_p.shape == (k, 5)
        assert open_p.shape == (5,)
        np.testing.assert_allclose(assign_p.sum(axis=1), np.ones(k))
        np.testing.assert_allclose(assign_p.sum(axis=0) + open_p, np.ones(5))
        assert np.all((assign_p >= 0) & (assign_p <= 1))
        assert np.all((open_p >= 0) & (open_p <= 1))
    # When all 5 picks are made, no role is open and column sums are also 1.
    assign_5, open_5 = role_assignment_probs([0, 1, 2, 3, 4], raw)
    np.testing.assert_allclose(open_5, np.zeros(5), atol=1e-12)
    np.testing.assert_allclose(assign_5.sum(axis=0), np.ones(5))


def test_single_unambiguous_pick_matches_hard_assignment():
    rp = np.zeros((5, 5))
    for i in range(5):
        rp[i, i] = 1.0

    for c in range(5):
        hard = best_role_assignment([c], rp)
        assign_p, open_p = role_assignment_probs([c], rp)
        expected_assign = np.zeros((1, 5))
        expected_assign[0, hard[c]] = 1.0
        expected_open = np.ones(5)
        expected_open[hard[c]] = 0.0
        np.testing.assert_allclose(assign_p, expected_assign)
        np.testing.assert_allclose(open_p, expected_open)

        # Open-role features for unambiguous candidates also match hard assignment.
        fit_soft = rp @ open_p
        hard_open = [r for r in range(5) if r not in hard.values()]
        fit_hard = np.max(rp[:, hard_open], axis=1)
        np.testing.assert_allclose(fit_soft, fit_hard)


def test_value_features_match_hard_assignment_when_unambiguous():
    champs = [f"C{i}" for i in range(10)]
    store = FeatureStore(champs)
    now = 10.0
    # Make each champion strongly one-hot in its role (nearly 1.0).
    rv = np.zeros((10, 5))
    for i in range(10):
        rv[i, i % 5] = 1e6
    store.role.add(0, now, rv)
    players_f = {r: f"F_{r}" for r in ROLES}
    players_s = {r: f"S_{r}" for r in ROLES}
    for idx, r in enumerate(ROLES):
        v = np.zeros(10)
        v[idx] = 5.0
        store.player_champ.add(players_f[r], now, v)
        store.player_games.add(players_f[r], now, 10.0)
    fp = [0, 1, 2, 3, 4]
    sp = [5, 6, 7, 8, 9]
    fa, roles = team_draft_features(store, fp, players_f, "F", now)
    rp = store.role_p(now)
    hard = best_role_assignment(fp, rp)
    prof_hard = sum(np.log1p(store.player_champ.get(players_f[ROLES[r]], now)[c]) for c, r in hard.items())
    share_hard = sum(store.player_champ.get(players_f[ROLES[r]], now)[c]
                     / (store.player_games.get(players_f[ROLES[r]], now) + 1.0) for c, r in hard.items())
    fit_hard = sum(np.log(rp[c, r]) for c, r in hard.items())
    np.testing.assert_allclose(fa[:3], [prof_hard, share_hard, fit_hard], rtol=1e-4)

    diff = draft_diff(store, fp, sp, players_f, players_s, "F", "S", now)
    assert np.isfinite(diff).all()


def test_role_dist_caches_per_picks_and_now():
    store = FeatureStore(["C0", "C1", "C2"])
    first = store.role_dist([0, 1], 5.0)
    second = store.role_dist((0, 1), 5.0)
    assert first[0] is second[0] and first[1] is second[1]
    later = store.role_dist([0, 1], 6.0)
    assert later[0] is not first[0]
    g = GameDraft("g1", pd.Timestamp("2025-01-01"), "LCK", "15.1", "F", "S", "F", 1,
                  [("F", "pick", "C0")], {}, {"F": {"C0": "top"}})
    store.update(g)
    assert store._role_cache == {}
