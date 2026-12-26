"""Reconstruct the 2017-22 formats from offline results; simulate causal slots.

Results verify progression, never determine simulated qualifiers. Multiway
tiebreak byes use random seeds because a rating model has no game-time model.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from itertools import permutations

import numpy as np
import pandas as pd

from . import backtest_tournament as bt
from .series import p_series


def components(series):
    groups = []
    for s in series:
        linked = [c for c in groups if s.a in c or s.b in c]
        merged = {s.a, s.b}.union(*linked)
        groups = [c for c in groups if c not in linked]+[merged]
    return sorted((sorted(c) for c in groups))


def resolve_old_teams(names, g, pg, cutoff, year):
    """Older sources spell the same Riot ID as REGION_number or REGION/number.

    Normalize only that separator, only against already pre-cutoff canonical
    IDs. No name aliases, future matches or approximate joins are used.
    """
    h = bt.before_cutoff(g, cutoff)
    lookup = {str(r.game_id).replace("/", "_"): (r.game_id, r.date, r.team_id_b, r.team_id_r) for r in h.itertuples()}
    domestic = h[(h.year == year) & ~h.league.isin(bt.data.INTERNATIONAL)]
    long = pd.concat([domestic[[f"team_name_{s}", f"team_id_{s}"]].set_axis(["name", "id"], axis=1)
                      for s in ("b", "r")])
    identities = long.groupby("name").id.unique()
    anchors = {name: ids[0] for name, ids in identities.items() if len(ids) == 1}
    source = pg.copy()
    dates = pd.to_datetime(source.datetime_utc, utc=True, format="mixed").dt.tz_localize(None)
    earlier = dates < cutoff
    source, dates = source.loc[earlier].copy(), dates.loc[earlier]
    def canonical(gid, date, blue, red):
        found = lookup.get(str(gid).replace("/", "_"))
        valid = found and abs((found[1]-date).total_seconds()) < 3600
        valid = valid and all(name not in anchors or anchors[name] == tid
                              for name, tid in ((blue, found[2]), (red, found[3])))
        return found[0] if valid else "UNMATCHED_OLD_ID"
    source["riot_game_id"] = [canonical(*row) for row in zip(source.riot_game_id, dates, source.team_blue, source.team_red)]
    return bt.resolve_teams(names, g, source, cutoff, year)


def observed_ranks(names, regular, ties):
    wins = Counter(s.winner for s in regular)
    output = []
    def resolve(tied):
        edges = [(s.winner, s.loser) for s in ties if s.a in tied and s.b in tied]
        if edges:
            roots = [t for t in tied if not any(b == t for _, b in edges)]
            bt._require(roots, "Cyclic round-robin tiebreaks")
            return resolve(roots)+resolve([t for t in tied if t not in roots])
        h2h = Counter(s.winner for s in regular if s.a in tied and s.b in tied)
        if len({h2h[t] for t in tied}) > 1:
            best = max(h2h[t] for t in tied)
            return resolve([t for t in tied if h2h[t] == best])+resolve([t for t in tied if h2h[t] != best])
        ordered = []
        for head_score in sorted({h2h[t] for t in tied}, reverse=True):
            remaining = [t for t in tied if h2h[t] == head_score]
            # Tiebreaks form an acyclic elimination graph. A cycle or an
            # unresolved qualification boundary fails the subsequent replay.
            edges = [(s.winner, s.loser) for s in ties if s.a in remaining and s.b in remaining]
            while remaining:
                roots = sorted(t for t in remaining if not any(b == t and a in remaining for a, b in edges))
                bt._require(roots, "Cyclic round-robin tiebreaks")
                ordered.extend(roots)
                remaining = [t for t in remaining if t not in roots]
        return ordered
    for score in sorted({wins[t] for t in names}, reverse=True):
        output.extend(resolve([t for t in names if wins[t] == score]))
    return output


def groups_from_series(series, *, sizes, repeats, qualify):
    ordinary = [s for s in series if "Tiebreak" not in s.stage]
    groups = components(ordinary)
    bt._require(sorted(map(len, groups)) == sorted(sizes), "Unexpected round-robin group sizes")
    result = []
    for names in groups:
        group_series = [s for s in series if s.a in names]
        bt._require(all(s.a in names and s.b in names and s.best_of == 1 for s in group_series),
                    "Round robin crosses groups or contains non-Bo1")
        count = repeats[len(names)] if isinstance(repeats, dict) else repeats
        pair_counts, regular, ties = Counter(), [], []
        for s in group_series:
            pair = frozenset((s.a, s.b))
            if "Tiebreak" not in s.stage and pair_counts[pair] < count:
                regular.append(s)
                pair_counts[pair] += 1
            else:
                ties.append(s)
        expected = Counter({frozenset((a, b)): count for i, a in enumerate(names) for b in names[i+1:]})
        bt._require(pair_counts == expected, "Incomplete round-robin pair schedule")
        wins = Counter(s.winner for s in regular)
        bt._require(all(wins[s.a] == wins[s.b] for s in ties), "Tiebreak participants had different records")
        ranks = observed_ranks(names, regular, ties)
        result.append({"names": names, "repeats": count, "qualify": qualify,
                       "ranks": ranks, "regular_ids": [s.match_id for s in regular],
                       "tiebreak_ids": [s.match_id for s in ties]})
    return result


def play_in_format(matches, kind, year, main_names):
    """Replay RR ranks into the observed qualification DAG, including 2020."""
    from .backtest_events import _graph
    title = (f"{year} Season World Championship/Play-In" if kind == "worlds" else
             f"{year} Mid-Season Invitational/Play-In")
    rows = matches[matches.tournament == title]
    bt._require(len(rows) and not rows.match_id.duplicated().any(), "Missing/duplicate play-in matches")
    series = sorted((bt._read_series(r) for r in rows.itertuples()), key=lambda s: (s.start, s.match_id))
    regular = [s for s in series if s.best_of == 1]
    knockout = [s for s in series if s.best_of != 1]
    bt._require(all(s.best_of == 5 for s in knockout), "Unsupported play-in knockout length")
    sizes = [3]*4 if kind == "worlds" and year <= 2019 else [5]*2 if kind == "worlds" and year <= 2021 else [6]*2 if kind == "worlds" else [4]*2
    repeats = 2 if year <= 2019 else 1
    groups = groups_from_series(regular, sizes=sizes, repeats=repeats, qualify=2 if kind == "worlds" and year <= 2019 else 1)
    names = sorted({t for s in series for t in (s.a, s.b)})
    qualified = sorted(set(names) & set(main_names))
    expected = 4 if kind == "worlds" else 2 if year == 2018 else 3
    bt._require(len(qualified) == expected and len(knockout) == (4 if kind == "worlds" else expected),
                "Play-in qualifier/knockout count inconsistent")
    group_rank = {t: (i, rank) for i, c in enumerate(groups) for rank, t in enumerate(c["ranks"])}
    first_round = knockout[:4 if kind == "worlds" and year <= 2019 else 2]
    if kind == "worlds" and year <= 2019:
        for s in first_round:
            ga, ra = group_rank[s.a]
            gb, rb = group_rank[s.b]
            bt._require(ga != gb and sorted((ra, rb)) == [0, 1], "Invalid Worlds rank-one vs rank-two play-in pairing")
        bt._require(set(qualified) == {s.winner for s in knockout}, "Play-in winners mismatch main field")
    elif kind == "worlds":
        for s in first_round:
            ga, ra = group_rank[s.a]
            gb, rb = group_rank[s.b]
            bt._require(ga == gb and sorted((ra, rb)) == [2, 3], "Invalid same-group third/fourth elimination")
        for s in knockout[2:]:
            bt._require(any(t in (s.a, s.b) for c in groups for t in c["ranks"][1:2]), "Qualification round missing group runner-up")
        bt._require(set(qualified) == {c["ranks"][0] for c in groups} | {s.winner for s in knockout[2:]},
                    "Play-in direct winners/qualification winners mismatch main field")
    else:
        seeded = set(names)-set(group_rank)
        bt._require(len(seeded) == 2, "MSI play-in direct seed count")
        for s in first_round:
            bt._require(len({s.a, s.b}&seeded) == 1 and
                        any(t in (s.a, s.b) and rank == 0 for t, (_, rank) in group_rank.items()),
                        "MSI group winner/direct seed pairing invalid")
        if year != 2018:
            bt._require({knockout[2].a, knockout[2].b} == {s.loser for s in first_round}, "MSI last chance feeder mismatch")
        bt._require(set(qualified) == {s.winner for s in knockout}, "MSI play-in winners mismatch main field")
    nodes = _graph(knockout, names)
    slots = {t: ("team", t) for t in names}
    for s in knockout:
        slots[s.winner], slots[s.loser] = ("winner", s.match_id), ("loser", s.match_id)
    return {"title": title, "groups": groups, "nodes": [asdict(x) for x in nodes],
            "names": names, "qualified": qualified,
            "qualifier_sources": {t: list(slots[t]) for t in qualified}}, series


def reconstruct(g, matches, pg, kind, year, *, resolve_identities=True):
    from .backtest_events import Event
    from .tournament import Team
    bt._require(kind in ("worlds", "msi") and 2017 <= year <= 2022, "Unsupported historical event")
    bt._require((kind, year) != ("msi", 2020), "MSI 2020 was cancelled")
    title = (f"{year} Season World Championship/Main Event" if kind == "worlds" else
             f"{year} Mid-Season Invitational" + ("/Main Event" if year <= 2019 else ""))
    rows = matches[matches.tournament == title]
    bt._require(len(rows) and not rows.match_id.duplicated().any(), f"{title}: missing/duplicate matches")
    series = sorted((bt._read_series(r) for r in rows.itertuples()), key=lambda s: (s.start, s.match_id))
    bt._require(all(s.start.year == year and s.a != s.b for s in series), "Invalid dates/participants")
    main = [s for s in series if s.stage in ("Quarterfinals", "Semifinals", "Finals")]
    expected = {"Quarterfinals": 4, "Semifinals": 2, "Finals": 1} if kind == "worlds" else {"Semifinals": 2, "Finals": 1}
    bt._require(Counter(s.stage for s in main) == expected and all(s.best_of == 5 for s in main),
                "Unsupported single-elimination bracket")
    group_series = [s for s in series if s not in main]
    notes = ["Group membership recovered from complete pair schedules; outcomes used only for format replay and scoring.",
             "Round-robin ties use head-to-head records followed by Bo1 tiebreaks. Multiway tiebreak seeds/byes are randomized: game-duration seeds cannot be generated by the rating model.",
             "Pre-event knockout draws are sampled from group-rank slots, never observed qualifier names. MSI's top seed chooses the weaker eligible semifinal opponent by pre-event strength; equal strengths are randomized."]
    initial = None
    if kind == "msi" and year >= 2021:
        first = [s for s in group_series if s.stage.startswith("Groups")]
        rumble = [s for s in group_series if s.stage.startswith("Rumble")]
        bt._require(len(first)+len(rumble) == len(group_series), "Unexpected MSI group stage")
        if year == 2022:
            # Three initial RNG matches were voided and replayed. Keep the
            # latest two games per RNG pair; voided wins cannot affect ranks.
            rng_matches = [s for s in first if "Royal Never Give Up" in (s.a, s.b)]
            voided = []
            for pair in {frozenset((s.a, s.b)) for s in rng_matches}:
                played = [s for s in rng_matches if frozenset((s.a, s.b)) == pair]
                bt._require(len(played) == 3, "MSI 2022: missing RNG replay")
                voided.append(played[0])
            first = [s for s in first if s not in voided]
            series = [s for s in series if s not in voided]
            notes.append("MSI 2022: excluded the three voided initial RNG games, retaining their replays; IDs: " + ", ".join(s.match_id for s in voided))
        initial = groups_from_series(first, sizes=[3, 4, 4], repeats={3: 4, 4: 2}, qualify=2)
        groups = groups_from_series(rumble, sizes=[6], repeats=2, qualify=4)
        bt._require({t for c in initial for t in c["ranks"][:2]} == set(groups[0]["names"]),
                    "MSI initial qualifiers do not match rumble field")
    else:
        groups = groups_from_series(group_series, sizes=[4]*4 if kind == "worlds" else [6],
                                    repeats=2, qualify=2 if kind == "worlds" else 4)
    qualified = {t for c in groups for t in c["ranks"][:c["qualify"]]}
    previous = qualified
    last_date = max(s.start for s in group_series)
    for stage in ("Quarterfinals", "Semifinals", "Finals"):
        part = [s for s in main if s.stage == stage]
        if not part:
            continue
        participants = [t for s in part for t in (s.a, s.b)]
        bt._require(set(participants) == previous and len(participants) == len(set(participants))
                    and min(s.start for s in part) > last_date, "Knockout progression inconsistent with groups")
        previous = {s.winner for s in part}
        last_date = max(s.start for s in part)
    names = sorted({t for s in series for t in (s.a, s.b)})
    placements = {t: 0 for t in names}
    for t in qualified:
        placements[t] = 1 if kind == "worlds" else 2
    for s in main:
        placements[s.winner] = {"Quarterfinals": 2, "Semifinals": 3, "Finals": 4}[s.stage]
    # For MSI, boundary one means reaching rumble/main group (six teams),
    # boundary two means top four; this distinguishes the 2021/22 exits.
    if kind == "msi":
        for t in groups[0]["names"]:
            placements[t] = max(1, placements[t])
    rr = {"groups": groups, "initial_groups": initial, "play_in": None}
    if kind == "worlds" or year <= 2019:
        # A play-in can fail its own identity audit without discarding a valid
        # main-event reconstruction. Preserve the precise exclusion reason.
        try:
            play_in, pi_series = play_in_format(matches, kind, year, names)
            pi_names = sorted(set(names) | set(play_in["names"]))
            if resolve_identities:
                resolve_old_teams(pi_names, g, pg, pi_series[0].start, year)
            rr["play_in"] = play_in
            names = pi_names
            series = pi_series+series
            placements.update({t: 0 for t in names if t not in placements})
            notes.append("Includes play-ins, fitted before their first game. Worlds 2020-21 use two five-team single round robins, first seeds direct and third/fourth elimination into cross-group runner-up qualifiers; 2022 uses six-team groups. Earlier Worlds use four three-team double round robins and four Bo5 qualifiers.")
            notes.append("Play-in rank slots feed the qualification DAG. Qualifiers are randomly inserted into the structural main-group slots; the main draw's region restrictions are approximated, not conditioned on actual qualifying team identities.")
        except ValueError as exc:
            rr["play_in_exclusion"] = str(exc)
            notes.append(f"Play-in excluded; main event retained: {exc}")
    cutoff = series[0].start
    if resolve_identities:
        teams, audit = resolve_old_teams(names, g, pg, cutoff, year)
    else:
        teams = [Team(t, "UNRESOLVED", "UNRESOLVED") for t in names]
        audit = {t: {"mapping_method": "unresolved_format_only"} for t in names}
    records = {t: [sum(s.winner == t for s in series), sum(s.loser == t for s in series)] for t in names}
    event = Event(kind, year, cutoff, teams, series, main, [], {}, placements, records, audit, notes,
                  round_robin=rr)
    from .backtest_events import _graph
    event.nodes = _graph(main, names)
    return event


def rank_group(entrants, repeats, p, rng):
    """Vectorized RR, head-to-head and extra Bo1s; entrants are draw x slots."""
    n, size = entrants.shape
    rows = np.arange(n)
    wins = np.zeros((n, size), dtype=int)
    h2h = np.zeros((n, size, size), dtype=int)
    for i in range(size):
        for j in range(i+1, size):
            for _ in range(repeats):
                won = rng.random(n) < p[rows, entrants[:, i], entrants[:, j]]
                wins[:, i] += won
                wins[:, j] += ~won
                h2h[:, i, j] += won
                h2h[:, j, i] += ~won
    # Initial random order is the unbiased substitute for game-time seeding.
    order = np.argsort(-(wins+rng.random((n, size))*.1), axis=1)
    keys = np.take_along_axis(wins, order, axis=1)
    def resolve(which, block):
        width = block.shape[1]
        if width == 1 or not len(which):
            return block
        score = (h2h[which[:, None, None], block[:, :, None], block[:, None, :]].sum(axis=2)
                 if repeats > 1 else np.zeros_like(block))
        best = score == score.max(axis=1, keepdims=True)
        code = (best*(1 << np.arange(width))).sum(axis=1)
        resolved = np.empty_like(block)
        for pattern in np.unique(code):
            mask = code == pattern
            selected_rows = which[mask]
            part = block[mask]
            if pattern != (1 << width)-1:
                selected = np.array([bool(pattern & (1 << i)) for i in range(width)])
                resolved[mask] = np.concatenate((resolve(selected_rows, part[:, selected]),
                                                  resolve(selected_rows, part[:, ~selected])), axis=1)
                continue
            active = [part[:, i] for i in range(width)]
            eliminated = []
            while len(active) > 1:
                next_round = []
                if len(active) % 2:
                    next_round.append(active.pop())
                for a, b in zip(active[::2], active[1::2]):
                    won = rng.random(len(selected_rows)) < p[selected_rows, entrants[selected_rows, a], entrants[selected_rows, b]]
                    next_round.append(np.where(won, a, b))
                    eliminated.append(np.where(won, b, a))
                active = next_round
            resolved[mask] = np.stack(active+eliminated[::-1], axis=1)
        return resolved
    for length in range(size, 1, -1):
        for start in range(size-length+1):
            end = start+length
            mask = (keys[:, start] == keys[:, end-1])
            if start:
                mask &= keys[:, start-1] != keys[:, start]
            if end < size:
                mask &= keys[:, end] != keys[:, start]
            which = rows[mask]
            if not len(which):
                continue
            block = order[mask, start:end]
            order[mask, start:end] = resolve(which, block)
    return np.take_along_axis(entrants, order, axis=1)


def simulate(event, model, fit, checkpoint, *, n, seed, scale=1):
    from .tournament import Simulator
    names = [t.name for t in event.teams]
    index = {name: i for i, name in enumerate(names)}
    size = len(names)
    rng = np.random.default_rng(seed)
    if model is None:
        p = np.full((n, size, size), .5)
        base = np.zeros(size)
    else:
        sim = Simulator(model, event.teams, fit["team_sd"], fit["league_sd"], seed=seed,
                        tournament_scale=scale)
        strengths = (sim.base+rng.normal(0, sim.team_sd, (n, size))
                     + rng.normal(0, sim.league_sd, (n, len(sim.leagues)))[:, sim.team_lg])
        d = (strengths[:, :, None]-strengths[:, None, :])/400*np.log(10)
        a, b = model.calib
        side = model.params.side/400*np.log(10)
        sig = lambda z: 1/(1+np.exp(-z))
        p = .5*(sig(a+b*(d+side))+1-sig(a+b*(-d+side)))
        base = sim.base
    rows = np.arange(n)
    categories = np.zeros((n, size), dtype=int)
    rr = event.round_robin
    team_slots = {t: np.full(n, index[t], dtype=int) for t in names}
    def entrants(group):
        return np.stack([team_slots[t] for t in group["names"]], axis=1)
    def match(a, b):
        return np.where(rng.random(n) < p_series(p[rows, a, b], 5), a, b)
    if checkpoint == "pre_knockout":
        for t, category in event.placements.items():
            if category >= 1:
                categories[:, index[t]] = 1
            if event.kind == "msi" and category >= 2:
                categories[:, index[t]] = 2
        slots = {("team", t): np.full(n, index[t], dtype=int) for t in names}
        for node in event.nodes:
            a, b = slots[node.a], slots[node.b]
            winner = match(a, b)
            loser = np.where(winner == a, b, a)
            slots["winner", node.name], slots["loser", node.name] = winner, loser
            stage = next(s.stage for s in event.main if s.match_id == node.name)
            categories[rows, winner] = {"Quarterfinals": 2, "Semifinals": 3, "Finals": 4}[stage]
    else:
        if rr["play_in"]:
            pi = rr["play_in"]
            for group in pi["groups"]:
                ranks = rank_group(entrants(group), group["repeats"], p, rng)
                for i, name in enumerate(group["ranks"]):
                    team_slots[name] = ranks[:, i]
            slots = {("team", t): team_slots[t] for t in names}
            for node in pi["nodes"]:
                a, b = slots[tuple(node["a"])], slots[tuple(node["b"])]
                winner = match(a, b)
                slots["winner", node["name"]] = winner
                slots["loser", node["name"]] = np.where(winner == a, b, a)
            qualified = np.stack([slots[tuple(pi["qualifier_sources"][t])] for t in pi["qualified"]], axis=1)
            order = np.argsort(rng.random(qualified.shape), axis=1)
            qualified = np.take_along_axis(qualified, order, axis=1)
            for i, name in enumerate(pi["qualified"]):
                team_slots[name] = qualified[:, i]
        if rr["initial_groups"]:
            initial_ranks = [rank_group(entrants(c), c["repeats"], p, rng) for c in rr["initial_groups"]]
            rumble = np.concatenate([r[:, :2] for r in initial_ranks], axis=1)
            categories[rows[:, None], rumble] = 1
            ranks = [rank_group(rumble, 2, p, rng)]
        else:
            ranks = [rank_group(entrants(c), c["repeats"], p, rng) for c in rr["groups"]]
            if event.kind == "msi":
                categories[rows[:, None], entrants(rr["groups"][0])] = 1
        if event.kind == "worlds":
            winners = np.stack([r[:, 0] for r in ranks], axis=1)
            runners = np.stack([r[:, 1] for r in ranks], axis=1)
            draws = np.array([x for x in permutations(range(4)) if all(i != v for i, v in enumerate(x))])
            choice = draws[rng.integers(len(draws), size=n)]
            runners = np.take_along_axis(runners, choice, axis=1)
            qualified = np.concatenate([winners, runners], axis=1)
            categories[rows[:, None], qualified] = 1
            # Randomize bracket halves as well as winner/runner pairings.
            order = np.argsort(rng.random((n, 4)), axis=1)
            winners, runners = np.take_along_axis(winners, order, axis=1), np.take_along_axis(runners, order, axis=1)
            semis = [match(winners[:, i], runners[:, i]) for i in range(4)]
            for t in semis:
                categories[rows, t] = 2
            finalists = [match(semis[0], semis[1]), match(semis[2], semis[3])]
        else:
            rank = ranks[0]
            for i in range(4):
                categories[rows, rank[:, i]] = 2
            weaker = base[rank[:, 2]] < base[rank[:, 3]]
            equal = base[rank[:, 2]] == base[rank[:, 3]]
            weaker = np.where(equal, rng.random(n) < .5, weaker)
            opponent = np.where(weaker, rank[:, 2], rank[:, 3])
            other = np.where(weaker, rank[:, 3], rank[:, 2])
            finalists = [match(rank[:, 0], opponent), match(rank[:, 1], other)]
        for t in finalists:
            categories[rows, t] = 3
        champion = match(*finalists)
        categories[rows, champion] = 4
    bt._require(((categories == 4).sum(axis=1) == 1).all(), "One champion per draw required")
    return (categories[:, :, None] >= np.arange(1, 5)).mean(axis=0)
