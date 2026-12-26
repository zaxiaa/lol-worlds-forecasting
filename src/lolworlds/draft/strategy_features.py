"""Causal strategic draft signals; no realized roles from the game being scored."""
from __future__ import annotations

import numpy as np

from .features import FEATURE_GROUPS, SHRINK

PAIRS = ((3, 4), (1, 2))  # bot/support, jungle/mid


def historical(store, now):
    """Matrices shared by all draft steps and live rollouts at this history time."""
    cache = store.__dict__.setdefault("_strategy_cache", {})
    if cache.get("now") == now:
        return cache
    n, w = store.duo_n.get(0, now), store.duo_w.get(0, now)
    total = n.sum((1, 2))[:, None, None]
    independent = (n.sum(2)[:, :, None] + .5) * (n.sum(1)[:, None, :] + .5)
    lift = np.log((n + .5) * (total + 1.) / independent) * n / (n + SHRINK)
    win = np.log((w + SHRINK / 2) / (n - w + SHRINK / 2))
    lane_n = store.lane_n.get(0, now)
    lane = store.matchup_logit(True, now)
    # Frequent, supported lane opponents dominate; unknown matchups contribute zero.
    weight = lane_n / (lane_n.sum(1, keepdims=True) + SHRINK)
    mean = (weight * lane).sum(1)
    downside = (weight * np.minimum(lane, 0.) ** 2).sum(1) ** .5
    variance = (weight * (lane - mean[:, None]) ** 2).sum(1)
    cache.clear()
    cache.update(now=now, lift=lift, win=win, downside=downside, variance=variance, lane=lane)
    return cache


def _candidate_roles(store, s, now):
    rp = store.role_p(now)
    own_roles, own_open = store.role_dist(s.own_picks, now)
    opp_roles, _ = store.role_dist(s.opp_picks, now)
    q = rp * own_open
    q /= np.maximum(q.sum(1, keepdims=True), 1e-30)
    return rp, own_roles, own_open, opp_roles, q


def strategy_columns(store, s, now, names):
    if not names:
        return {}
    # Pick-only interactions are identically zero on bans; avoid posterior work
    # on half the live rollout steps. This also preserves frozen replay values.
    zeros = {}
    if s.kind == "ban":
        pick_names = {f for g in ("duos", "timing", "flex") for f in FEATURE_GROUPS[g]}
        zeros = {f: np.zeros(store.C) for f in names.intersection(pick_names)}
        names = names - zeros.keys()
        if not names:
            return zeros
    h = historical(store, now) if names - set(FEATURE_GROUPS["flex"]) else {}
    rp, own_roles, own_open, opp_roles, q = _candidate_roles(store, s, now)
    C = store.C
    result = {}
    pick, ban = float(s.kind == "pick"), float(s.kind == "ban")
    early = pick * max(0., (3 - len(s.own_picks)) / 3.)
    if names.intersection(FEATURE_GROUPS["duos"]):
        for j, (a, b) in enumerate(PAIRS):
            prefix = "bot_sup" if j == 0 else "jng_mid"
            for metric in ("lift", "win"):
                m = h[metric][j]
                score = np.zeros(C)
                if s.own_picks:
                    score = (q[:, a] * (m[:, s.own_picks] @ own_roles[:, b]) +
                             q[:, b] * (m[s.own_picks, :].T @ own_roles[:, a]))
                result[f"{prefix}_{metric}"] = pick * score
    if names.intersection(FEATURE_GROUPS["timing"]):
        revealed = opp_roles.sum(0)
        lane_by_role = (h["lane"][:, s.opp_picks] @ opp_roles) if s.opp_picks else np.zeros((C, 5))
        lane = ((rp * own_open) * lane_by_role).sum(1)
        # Probability this candidate fills the last unresolved role, based only on
        # the current prefixes. The final S5 gets an additional explicit signal.
        last_role = float(len(s.own_picks) == 4)
        result.update(lane_last_role=pick * lane * last_role,
                      lane_final_pick=pick * lane * float(not s.is_first and len(s.own_picks) == 4),
                      opp_lane_revealed=pick * (q @ revealed),
                      opp_revealed_count=np.full(C, pick * len(s.opp_picks)))
    if names.intersection(FEATURE_GROUPS["safety"]):
        result.update(lane_downside=h["downside"], lane_variance=h["variance"],
                      blind_safety_early=-h["downside"] * early)
    if names.intersection(FEATURE_GROUPS["ban_intent"]):
        # Threat of candidate to each known own lane (candidate is the attacker).
        threat = np.maximum(h["lane"], 0.)
        picked = ((rp * (threat[:, s.own_picks] @ own_roles)).sum(1)
                  if s.own_picks else np.zeros(C))
        # Own likely future picks: mixture of team comfort and the lineup's
        # signature pools, weighted by still-open roles and current availability.
        _, _, _, share = store._prof(s.own_players, own_open, rp, now)
        comfort = store._rate(store.team_pick, store.team_games, s.acting, now)
        prior = store.g_pick.get(0, now) / (store.g_games.get(0, now) + 1.)
        pool = (share + comfort + prior) * store.available(s)
        weights = pool[:, None] * rp * own_open
        weights /= np.maximum(weights.sum(0, keepdims=True), 1e-30)
        likely = (rp * (threat @ weights) * own_open).sum(1)
        priority = store.first_priority.get(s.opponent, now) / (store.first_opportunities.get(s.opponent, now) + 5.)
        result.update(ban_protect_picked=ban * picked, ban_protect_likely=ban * likely,
                      opp_first_priority=ban * priority)
    if names.intersection(FEATURE_GROUPS["flex"]):
        entropy = -(rp * np.log(rp)).sum(1)
        # Exact posterior ambiguity after adding each candidate; vectorize the
        # <=120 injective assignments instead of 170 separate role searches.
        from .sequence import _PERMS
        k = min(len(s.own_picks), 4)
        perms = _PERMS[k + 1]
        prefix = (rp[np.array(s.own_picks[:k])[:, None], perms[:, :k].T].prod(0)
                  if k else np.ones(len(perms)))
        weights = rp[:, perms[:, k]] * prefix
        denom = weights.sum(1)
        best = weights.max(1) / np.maximum(denom, 1e-30)
        result.update(flex_early=entropy * early,
                      role_ambiguous_after=pick * (best < .8).astype(float))
    return {**zeros, **{name: result[name] for name in names}}


VALUE_GROUPS = {
    "duos": ["duo_lift", "duo_win"],
    "timing": ["counter_timing", "revealed_lanes"],
    "safety": ["early_safety"],
    "ban_intent": ["protective_bans", "priority_denied"],
    "flex": ["early_flex", "ambiguous_picks"],
}
STRATEGY_VALUE_FEATURES = [f for fs in VALUE_GROUPS.values() for f in fs]


def value_strategy_diff(store, fp, sp, first, second, first_players, second_players, now, actions=None):
    """Team differences with the exact live prefix and inferred role beliefs.

    Timing, safety and flex are measured at the actual pick. Bans are available
    only when their action history is supplied (training and live engine do).
    """
    from .features import DraftState
    from .sequence import ORDER
    h = historical(store, now)
    teams, rosters = (first, second), (first_players, second_players)
    picks, totals, unavailable = [[], []], np.zeros((2, len(STRATEGY_VALUE_FEATURES))), set()
    vi = {name: j for j, name in enumerate(STRATEGY_VALUE_FEATURES)}
    indices = [0, 0]
    for step, (actor, kind, _) in enumerate(ORDER):
        t = int(actor == "S")
        if actions is None:
            c = None
            if kind == "pick" and indices[t] < len((fp, sp)[t]):
                c = (fp, sp)[t][indices[t]]
        else:
            c = actions[step] if step < len(actions) else None
        if kind == "pick":
            indices[t] += 1
        if c is None:
            continue
        s = DraftState(teams[t], teams[1-t], kind, step, t == 0, 1,
                       list(picks[t]), list(picks[1-t]), set(unavailable), set(), rosters[t], rosters[1-t])
        if kind == "pick":
            rp, own_roles, own_open, opp_roles, q = _candidate_roles(store, s, now)
            early = max(0., (3 - len(s.own_picks)) / 3.)
            lane = float(q[c] @ (h["lane"][c, s.opp_picks] @ opp_roles)) if s.opp_picks else 0.
            totals[t, vi["counter_timing"]] += lane * (len(s.own_picks) == 4) * (1 + (t == 1))
            totals[t, vi["revealed_lanes"]] += q[c] @ opp_roles.sum(0)
            totals[t, vi["early_safety"]] -= h["downside"][c] * early
            totals[t, vi["early_flex"]] -= (rp[c] * np.log(rp[c])).sum() * early
            # Compute only the selected candidate's posterior for value rollouts.
            from .sequence import _PERMS
            cp = [*s.own_picks, c][:5]
            p = rp[cp]
            perms = _PERMS[len(cp)]
            weights = p[np.arange(len(cp)), perms].prod(1)
            totals[t, vi["ambiguous_picks"]] += weights.max() / max(weights.sum(), 1e-30) < .8
            picks[t].append(c)
        else:
            names = set(FEATURE_GROUPS["ban_intent"])
            # One vector calculation per ban, cached historical matrices.
            cols = strategy_columns(store, s, now, names)
            totals[t, vi["protective_bans"]] += cols["ban_protect_picked"][c] + cols["ban_protect_likely"][c]
            totals[t, vi["priority_denied"]] += cols["opp_first_priority"][c]
        unavailable.add(c)
    for t in range(2):
        roles, _ = store.role_dist(picks[t], now)
        for j, (a, b) in enumerate(PAIRS):
            for metric in ("lift", "win"):
                m = h[metric][j][np.ix_(picks[t], picks[t])]
                # Ordered role-pair expectation; exclude impossible self pairs.
                joint = roles[:, a, None] * roles[None, :, b]
                np.fill_diagonal(joint, 0.)
                totals[t, vi[f"duo_{metric}"]] += (joint * m).sum()
    return totals[0] - totals[1]
