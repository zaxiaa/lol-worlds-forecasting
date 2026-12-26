"""Offline international-event reconstruction and cutoff-frozen forecasting.

Worlds-only execution remains in backtest_tournament. This module is opt-in.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import inspect
from pathlib import Path
import pickle
import warnings
import time

import numpy as np
import pandas as pd

from . import backtest_tournament as bt, data
from .tournament import BracketMatch, DoubleEliminationBracket, Simulator

EVENTS = ("worlds", "msi", "first_stand", "ewc")
CHECKPOINTS = ("pre_event", "pre_knockout")
STAGES = bt.STAGES
PLACEMENTS = ("before main bracket", "outside top four", "third/fourth", "runner-up", "champion")


def parse_events(value):
    values = tuple(value.split(",")) if isinstance(value, str) else tuple(value)
    bt._require(values and len(set(values)) == len(values) and set(values) <= set(EVENTS),
                f"events must be a comma-separated subset of {','.join(EVENTS)}")
    return tuple(e for e in EVENTS if e in values)


def event_specs(events, since=None):
    bt._require(since is None or 2017 <= since <= 2026, "since must be in 2017..2026")
    for kind in parse_events(events):
        years = bt.YEARS if kind == "worlds" else range(2025 if kind == "first_stand" else
                                                      2024 if kind == "ewc" else 2023, 2027)
        if since is not None:
            years = range(since, 2026 if kind == "worlds" else 2027) if kind in ("worlds", "msi") else [y for y in years if y >= since]
        for year in years:
            title = (f"{year} Season World Championship/Main Event" if kind == "worlds" else
                     f"{year} Mid-Season Invitational" if kind == "msi" else
                     f"{year} First Stand" if kind == "first_stand" else f"Esports World Cup {year}")
            if kind == "msi" and year <= 2019:
                title += "/Main Event"
            yield kind, year, title


def cached_fit(g, cutoff, *, plain=False, cache_dir=None):
    """Content-addressed local fits, shared by backtest and every scale run.

    The key covers all canonical pre-cutoff inputs and fitting source, not just
    the snapshot's name. No later game can enter a cached model or its audit.
    """
    path = _fit_cache_path(g, cutoff, plain, cache_dir)
    if path.exists():
        model, audit, seconds = pickle.loads(path.read_bytes())
        bt._require(audit["cutoff_utc_exclusive"] == bt._utc(cutoff).isoformat()
                    and audit["n_on_or_after_cutoff_used"] == 0, "Invalid cached cutoff audit")
        return model, audit, seconds, True
    start = time.perf_counter()
    model, audit = bt.fit_before_cutoff(g, cutoff, plain=plain)
    seconds = time.perf_counter() - start
    path.write_bytes(pickle.dumps((model, audit, seconds)))
    return model, audit, seconds, False


def _fit_cache_path(g, cutoff, plain, cache_dir=None):
    h = bt.before_cutoff(g, cutoff)
    digest = hashlib.sha256(pd.util.hash_pandas_object(h, index=False).values.tobytes())
    digest.update(f"{bt._utc(cutoff).isoformat()}:{plain}".encode())
    for module in ("ratings.py", "data.py", "series.py"):
        digest.update(Path(__file__).with_name(module).read_bytes())
    from .cli import _intl_series, _series_prob
    for function in (bt.fit_before_cutoff, bt.before_cutoff, _intl_series, _series_prob):
        digest.update(inspect.getsource(function).encode())
    cache = Path(cache_dir) if cache_dir is not None else data.ROOT / ".tournament_cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache / f"{digest.hexdigest()}.pkl"


@dataclass
class Event:
    kind: str
    year: int
    cutoff: pd.Timestamp
    teams: list
    series: list
    main: list
    nodes: list
    exits: dict
    placements: dict
    records: dict
    identity_evidence: dict
    notes: list
    worlds: object = None
    round_robin: object = None

    @property
    def key(self):
        return f"{self.kind}_{self.year}"

    @property
    def knockout_start(self):
        return min(s.start for s in self.main)

    def report(self):
        if self.worlds is not None:
            return {**self.worlds.report(), "event": self.key, "kind": self.kind,
                    "cutoff_utc_exclusive": self.cutoff.isoformat(), "notes": self.notes}
        return {**({"round_robin": self.round_robin} if self.round_robin is not None else {}),
                "event": self.key, "kind": self.kind, "year": self.year, "verified": True,
                "cutoff_utc_exclusive": self.cutoff.isoformat(),
                "knockout_start_utc": self.knockout_start.isoformat(), "notes": self.notes,
                "teams": [{**asdict(t), **self.identity_evidence[t.name],
                           "series_record": self.records[t.name],
                           "placement": PLACEMENTS[self.placements[t.name]]} for t in self.teams],
                "series": [s.report() for s in self.series],
                "bracket_nodes": [asdict(node) for node in self.nodes],
                "terminal_placement_slots": [{"slot": list(slot), "category": category}
                                             for slot, category in self.exits.items()]}


def _graph(series, names):
    slots = {t: ("team", t) for t in names}
    nodes = []
    for s in series:
        nodes.append(BracketMatch(s.match_id, slots[s.a], slots[s.b], s.best_of))
        slots[s.winner], slots[s.loser] = ("winner", s.match_id), ("loser", s.match_id)
    return nodes


def _validate_msi(main):
    bt._require(Counter(s.stage for s in main) == {
        "Bracket Round 1": 6, "Bracket Round 2": 4, "Bracket Round 3": 1,
        "Bracket Round 4": 2, "Finals": 1}, "MSI: unexpected main-bracket stages")
    bt._require(all(s.best_of == 5 for s in main), "MSI: main bracket must be Bo5")
    losses, wins = Counter(), Counter()
    for s in main:
        bt._require(losses[s.a] < 2 and losses[s.b] < 2, "MSI: eliminated team plays again")
        losses[s.loser] += 1
        wins[s.winner] += 1
    names = {t for s in main for t in (s.a, s.b)}
    final = main[-1]
    bt._require(len(names) == 8 and final.stage == "Finals" and losses[final.winner] <= 1
                and all(losses[t] == 2 for t in names - {final.a, final.b}),
                "MSI: inconsistent eight-team double elimination")
    # Check each round against the entering loss record, including misleading
    # GPTilt Round 4 labels (upper final AND lower final).
    losses.clear()
    pattern = []
    for s in main:
        pattern.append((s.stage, tuple(sorted((losses[s.a], losses[s.b])))))
        losses[s.loser] += 1
    bt._require(Counter(pattern) == Counter({
        ("Bracket Round 1", (0, 0)): 4, ("Bracket Round 1", (1, 1)): 2,
        ("Bracket Round 2", (0, 0)): 2, ("Bracket Round 2", (1, 1)): 2,
        ("Bracket Round 3", (1, 1)): 1, ("Bracket Round 4", (0, 0)): 1,
        ("Bracket Round 4", (1, 1)): 1, ("Finals", (0, 1)): 1}),
        "MSI: unsupported winner/lower-bracket structure")


def reconstruct_event(g, matches, pg, kind, year, *, resolve_identities=True):
    if kind in ("worlds", "msi") and year <= 2022:
        from .backtest_round_robin import reconstruct
        return reconstruct(g, matches, pg, kind, year, resolve_identities=resolve_identities)
    if kind == "worlds":
        w = bt.reconstruct_tournament(g, matches, pg, year)
        return Event(kind, year, w.cutoff, w.teams, w.swiss + w.quarterfinals + w.semifinals + [w.final],
                     w.quarterfinals + w.semifinals + [w.final], [], {}, w.placements, w.records,
                     w.identity_evidence, ["Existing Worlds Swiss and knockout implementation, unchanged."], w)
    title = next(title for k, y, title in event_specs((kind,)) if y == year)
    rows = matches[matches.tournament == title]
    bt._require(len(rows) > 0 and not rows.match_id.duplicated().any(), f"{title}: missing or duplicate series")
    series = sorted((bt._read_series(r) for r in rows.itertuples()), key=lambda s: (s.start, s.match_id))
    bt._require(all(s.start.year == year and s.a != s.b for s in series), f"{title}: invalid dates/participants")
    main = [s for s in series if s.stage.startswith("Bracket") or s.stage in
            ("Quarterfinals", "Semifinals", "Finals")]
    prelim = [s for s in series if s not in main and s.stage != "Third-Place Match"]
    third = [s for s in series if s.stage == "Third-Place Match"]
    bt._require(main and main[-1].stage == "Finals", f"{title}: missing/ambiguous final")
    bt._require(len(third) == int(kind == "ewc" and year >= 2025),
                f"{title}: missing or unexpected third-place match")
    bt._require(not prelim or max(s.start for s in prelim) < min(s.start for s in main),
                f"{title}: qualifying stage overlaps main bracket")
    names = sorted({t for s in series for t in (s.a, s.b)})
    main_names = {t for s in main for t in (s.a, s.b)}
    cutoff = series[0].start
    if kind == "first_stand" and year == 2025:
        bt._require(len(names) == 5 and len(prelim) == 10 and
                    Counter(frozenset((s.a, s.b)) for s in prelim) ==
                    Counter(frozenset((a, b)) for i, a in enumerate(names) for b in names[i+1:])
                    and all(s.best_of == 3 and s.stage.startswith("Groups Day ") for s in prelim),
                    f"{title}: incomplete Bo3 round robin")
        # Scores establish a three-way 1-3 cycle (KC > TES > TL > KC).
        # The actual rule selecting/ordering those teams is not in tab/Bo/score
        # fields. Do not silently substitute game differential or a coin flip.
        raise ValueError("First Stand 2025: five-team Bo3 round robin is complete, but the three-way "
                         "1-3 qualification tie has no tiebreak rule in the snapshot stage/round/best-of fields")
    notes = ["Feeder slots inferred from chronological winner/loser progression; replay verified against every result.",
             "Pre-event uses observed opening seeds and structural feeder slots; later participant names and results are not forecast inputs."]
    if kind == "msi":
        _validate_msi(main)
        expected = {2023: (13, 11, 3), 2024: (12, 10, 3), 2025: (10, 5, 5), 2026: (11, 6, 5)}[year]
        bt._require((len(names), len(prelim)) == expected[:2] and
                    all(s.best_of == (5 if s.stage == "Last Chance Qualifier" else expected[2])
                        and (s.stage.startswith("Play-In Day ") or s.stage == "Last Chance Qualifier")
                        for s in prelim), f"{title}: unsupported play-in")
        notes += ["Eight-team Bo5 double elimination, no grand-final reset; top four includes both upper-final teams and both lower-round-3 teams.",
                  {2023: "Two four-team GSL Bo3 groups: each winner qualifies; the runners-up play a Bo5 last-chance qualifier (three advance).",
                   2024: "Two four-team GSL Bo3 groups, two advance from each (four direct main-bracket seeds).",
                   2025: "One four-team GSL Bo5 group, two advance (six direct seeds).",
                   2026: "Four-team Bo5 double-elimination play-in with an additional final: only its winner advances (seven direct seeds)."}[year]]
    else:
        expected = {"Quarterfinals": 4, "Semifinals": 2, "Finals": 1} if kind == "ewc" else {
            "Semifinals": 2, "Finals": 1}
        bt._require(Counter(s.stage for s in main) == expected, f"{title}: unsupported knockout stages")
        for s in main:
            bt._require(s.best_of == (5 if kind == "first_stand" or s.stage == "Finals" else 3),
                        f"{title}: unexpected knockout best-of")
        previous = main_names
        previous_end = max(s.start for s in prelim) if prelim else None
        for stage in ("Quarterfinals", "Semifinals", "Finals"):
            part = [s for s in main if s.stage == stage]
            if not part:
                continue
            participants = [t for s in part for t in (s.a, s.b)]
            bt._require(len(participants) == len(set(participants)) and set(participants) == previous,
                        f"{title}: inconsistent {stage} feeders")
            bt._require(previous_end is None or min(s.start for s in part) > previous_end,
                        f"{title}: knockout rounds overlap or are out of order")
            previous = {s.winner for s in part}
            previous_end = max(s.start for s in part)
        if third:
            bt._require(kind == "ewc" and third[0].best_of == 3 and
                        {third[0].a, third[0].b} == {s.loser for s in main if s.stage == "Semifinals"},
                        f"{title}: invalid third-place series")
            notes.append("Third-place match verified and included in records; third/fourth share an RPS category, so it is not simulated.")
        expected_groups = {("ewc", 2024): (8, 0), ("ewc", 2025): (12, 10),
                           ("ewc", 2026): (16, 20), ("first_stand", 2026): (8, 10)}
        bt._require((len(names), len(prelim)) == expected_groups[kind, year], f"{title}: incomplete groups")
        allowed = {1} if kind == "ewc" and year == 2025 else {1, 3} if kind == "ewc" else {5}
        bt._require(all(s.best_of in allowed and s.stage.startswith("Group") for s in prelim),
                    f"{title}: unsupported group series")
        notes.append({("ewc", 2024): "Eight-team single elimination; no group stage, so both checkpoints have the same information.",
                      ("ewc", 2025): "Two four-team GSL groups, all Bo1; two advance per group, plus four direct quarterfinal seeds.",
                      ("ewc", 2026): "Four four-team GSL groups; opening/winners matches Bo1, elimination/deciders Bo3; two advance per group.",
                      ("first_stand", 2026): "Two four-team GSL groups, all Bo5; two advance per group to cross-group Bo5 semifinals."}[kind, year])
    played = prelim + main
    nodes = _graph(played, names)
    graph = DoubleEliminationBracket(names, nodes)
    main_ids = {s.match_id for s in main}
    terminal_losses = [s for s in main if ("loser", s.match_id) in graph.terminal_slots]
    bt._require(len(terminal_losses) == len(main_names)-1, f"{title}: incorrect elimination count")
    exits = {}
    for i, s in enumerate(terminal_losses):
        rank = len(terminal_losses) - i + 1
        exits["loser", s.match_id] = 3 if rank == 2 else 2 if rank <= 4 else 1
    for slot in graph.terminal_slots:
        if slot[1] not in main_ids:
            exits[slot] = 0
    exits["winner", main[-1].match_id] = 4
    bt._require(set(exits) == graph.terminal_slots and len(exits) == len(names),
                f"{title}: unresolved terminal bracket slots")
    placements = {t: 0 for t in names}
    observed = {("team", t): t for t in names}
    by_id = {s.match_id: s for s in played}
    for node in nodes:
        s = by_id[node.name]
        bt._require({observed[node.a], observed[node.b]} == {s.a, s.b}, f"{title}: feeder replay failed")
        observed["winner", node.name], observed["loser", node.name] = s.winner, s.loser
    for slot, category in exits.items():
        placements[observed[slot]] = category
    records = {t: [sum(s.winner == t for s in series), sum(s.loser == t for s in series)] for t in names}
    event = Event(kind, year, cutoff, [], series, main, nodes, exits, placements, records, {}, notes)
    _validate_groups(event, prelim)
    bt._require(sum(c == 4 for c in placements.values()) == 1 and
                sum(map(sum, records.values())) == 2 * len(series), f"{title}: invalid team accounting")
    bt._require(Counter(placements.values()) == Counter({0: len(names)-len(main_names),
                1: len(main_names)-4, 2: 2, 3: 1, 4: 1}), f"{title}: inconsistent placement counts")
    if resolve_identities:
        event.teams, event.identity_evidence = bt.resolve_teams(names, g, pg, cutoff, year)
    else:
        # For a failed identity audit, retain a complete format-only replay in
        # the report. These placeholders must never be fitted or forecast.
        from .tournament import Team
        event.teams = [Team(t, "UNRESOLVED", "UNRESOLVED") for t in names]
        event.identity_evidence = {t: {"mapping_method": "unresolved_format_only"} for t in names}
    return event


def _validate_groups(event, prelim):
    if not prelim:
        return
    # GSL components must each contain four teams and the 0-0, 0-0,
    # 0-0 winners, 1-1 losers, then 1-1 decider progression (in any date order).
    components = []
    for s in prelim:
        linked = [c for c in components if s.a in c or s.b in c]
        merged = {s.a, s.b}.union(*linked)
        components = [c for c in components if c not in linked] + [merged]
    for component in components:
        group = [s for s in prelim if s.a in component]
        expected_n = 6 if event.kind == "msi" and event.year == 2026 else 5
        # MSI 2023's last-chance qualifier connects the two GSL groups.
        if event.kind == "msi" and event.year == 2023:
            return _validate_groups_2023(event, prelim)
        bt._require(len(component) == 4 and len(group) == expected_n, f"{event.key}: invalid GSL group")
        records = {t: [0, 0] for t in component}
        pattern = []
        for s in group:
            pattern.append(tuple(sorted((tuple(records[s.a]), tuple(records[s.b])))))
            records[s.winner][0] += 1
            records[s.loser][1] += 1
        expected = Counter({((0, 0), (0, 0)): 2, ((1, 0), (1, 0)): 1,
                            ((0, 1), (0, 1)): 1, ((1, 1), (1, 1)): 1})
        if expected_n == 6:
            expected[((2, 0), (2, 1))] = 1
        bt._require(Counter(pattern) == expected, f"{event.key}: invalid GSL progression")
        if event.kind == "ewc" and event.year == 2026:
            bt._require(all(s.best_of == (1 if max(pattern[i][0][1], pattern[i][1][1]) == 0 else 3)
                            for i, s in enumerate(group)), "EWC 2026: invalid mixed-Bo group format")


def _validate_groups_2023(event, prelim):
    lcq = [s for s in prelim if s.stage == "Last Chance Qualifier"]
    bt._require(len(lcq) == 1, "MSI 2023: missing last-chance qualifier")
    from dataclasses import replace
    # The first ten matches are exactly two independent GSL groups.
    _validate_groups(replace(event, year=2024), [s for s in prelim if s not in lcq])
    prior = Counter(s.winner for s in prelim if s not in lcq)
    losses = Counter(s.loser for s in prelim if s not in lcq)
    bt._require(all(prior[t] == 2 and losses[t] == 1 for t in (lcq[0].a, lcq[0].b)),
                "MSI 2023: last-chance qualifier must contain GSL runners-up")


def uniform_probabilities(event, checkpoint):
    """Exact equal-skill probabilities, including unequal direct-seed access."""
    cp = CHECKPOINTS.index(checkpoint)
    if event.round_robin is not None:
        rr = event.round_robin
        access = {t.name: 1. for t in event.teams}
        pi = rr["play_in"]
        if pi:
            group_names = {t for c in pi["groups"] for t in c["names"]}
            if event.kind == "worlds":
                access.update({t: 4/len(pi["names"]) for t in pi["names"]})
            else:
                seed_access = .5 if event.year == 2018 else .75
                access.update({t: seed_access/(4 if t in group_names else 1) for t in pi["names"]})
        if event.kind == "worlds":
            q = np.array([float(event.placements[t.name] >= 1) if cp else .5*access[t.name] for t in event.teams])
            return q[:, None]*np.array([1., .5, .25, .125])
        if cp:
            return np.array([[float(event.placements[t.name] >= 1),
                              float(event.placements[t.name] >= 2),
                              .5*float(event.placements[t.name] >= 2),
                              .25*float(event.placements[t.name] >= 2)] for t in event.teams])
        for group in rr["initial_groups"] or []:
            for name in group["names"]:
                access[name] = 2/len(group["names"])
        return np.array([access[t.name]*np.array([1., 4/6, 2/6, 1/6]) for t in event.teams])
    if event.worlds is not None:
        return bt.uniform_probabilities(event.worlds, bt.CHECKPOINTS[cp]).to_numpy()
    main_names = {t for s in event.main for t in (s.a, s.b)}
    group_names = {t for s in event.series if s not in event.main and s.stage != "Third-Place Match"
                   for t in (s.a, s.b)}
    if cp:
        qualify = np.array([float(t.name in main_names) for t in event.teams])
    else:
        # Every GSL entrant has 1/2 qualification probability, except 2023
        # MSI's two group winners + LCQ winner (3/8) and 2026's single winner.
        q = 3/8 if (event.kind, event.year) == ("msi", 2023) else 1/4 if (
            event.kind, event.year) == ("msi", 2026) else .5
        qualify = np.array([q if t.name in group_names else 1. for t in event.teams])
    size = len(main_names)
    return qualify[:, None]*np.array([1., 4/size, 2/size, 1/size])


def simulate(event, model, fit, checkpoint, *, n=20000, seed=2026, scale=1.0):
    bt._require(checkpoint in CHECKPOINTS, f"Unknown checkpoint {checkpoint}")
    cp = CHECKPOINTS.index(checkpoint)
    if model is None:
        return uniform_probabilities(event, checkpoint)
    if event.round_robin is not None:
        from .backtest_round_robin import simulate as simulate_round_robin
        return simulate_round_robin(event, model, fit, checkpoint, n=n, seed=seed, scale=scale)
    if event.worlds is not None:
        sim = Simulator(model, event.teams, fit["team_sd"], fit["league_sd"], seed=seed,
                        tournament_scale=scale)
        return sim.run([] if cp == 0 else [s.result() for s in event.worlds.swiss], n=n,
                       knockout_draw=None if cp == 0 else event.worlds.knockout_draw).loc[
                           [t.name for t in event.teams], list(STAGES)].to_numpy()
    rng = np.random.default_rng(seed)
    names = [t.name for t in event.teams]
    size = len(names)
    # Same neutral-side calibration and shared league perturbation as the
    # Worlds simulator, vectorized over independent tournament draws.
    sim = Simulator(model, event.teams, fit["team_sd"], fit["league_sd"], seed=seed,
                    tournament_scale=scale)
    strengths = (sim.base + rng.normal(0, sim.team_sd, (n, size))
                 + rng.normal(0, sim.league_sd, (n, len(sim.leagues)))[:, sim.team_lg])
    d = (strengths[:, :, None] - strengths[:, None, :])/400*np.log(10)
    k = model.params.side/400*np.log(10)
    a, b = model.calib
    sigmoid = lambda z: 1/(1+np.exp(-z))
    p = .5*(sigmoid(a+b*(d+k)) + 1-sigmoid(a+b*(-d+k)))
    fixed = {s.match_id: s.winner for s in event.series if s not in event.main and
             s.stage != "Third-Place Match"} if cp else {}
    nodes = event.nodes
    graph = DoubleEliminationBracket(names, nodes)
    slots = graph.play(p, rng, fixed=fixed)
    categories = np.zeros((n, size), dtype=int)
    assigned = np.zeros_like(categories)
    for slot, category in event.exits.items():
        indices = slots[slot]
        categories[np.arange(n), indices] = category
        assigned[np.arange(n), indices] += 1
    bt._require((assigned == 1).all(), f"{event.key}: simulated placement mass not conserved")
    bt._require(((categories == 4).sum(axis=1) == 1).all(), "Exactly one champion required")
    return (categories[:, :, None] >= np.arange(1, 5)).mean(axis=0)


def pooled_scores(tournaments, variants):
    result = {}
    for group in ("worlds", "non_worlds", "all"):
        selected = [v for v in tournaments.values() if group == "all" or
                    (v["reconstruction"]["kind"] == "worlds") == (group == "worlds")]
        if not selected:
            continue
        result[group] = {}
        for cp in CHECKPOINTS:
            result[group][cp] = {}
            for variant in variants:
                teams = [team for entry in selected for team in entry["checkpoints"][cp][variant]["teams"]]
                probabilities = np.array([[team["stage_probabilities"][stage] for stage in STAGES] for team in teams])
                actual = [team["actual_category"] for team in teams]
                result[group][cp][variant] = {"n_events": len(selected),
                                             **bt.score_probabilities(probabilities, actual)}
    return result


def forecast_entry(event, probabilities):
    actual = [event.placements[t.name] for t in event.teams]
    return {"metrics": bt.score_probabilities(probabilities, actual),
            "teams": [{"name": t.name, "team_id": t.team_id, "actual_category": actual[i],
                       "stage_probabilities": dict(zip(STAGES, probabilities[i]))}
                      for i, t in enumerate(event.teams)]}


def load_events(snap, events, *, skip_unreconstructable=False, since=None):
    g = data.games(snap) if since is None else data.games(snap, since_year=2014)
    cache_path = None
    if since is not None:
        digest = hashlib.sha256(repr((parse_events(events), since)).encode())
        sources = [Path(__file__).with_name(name) for name in
                   ("backtest_events.py", "backtest_round_robin.py", "backtest_tournament.py", "data.py")]
        sources += sorted((snap/"chaincc").glob("teams-*.csv.gz"))
        sources += [snap/"gptilt"/name for name in ("matches.parquet", "games.parquet")]
        for path in sources:
            digest.update(path.read_bytes())
        cache_dir = data.ROOT/".tournament_cache"
        cache_dir.mkdir(exist_ok=True)
        cache_path = cache_dir/f"events_{digest.hexdigest()}.pkl"
        if cache_path.exists():
            reconstructed, skipped = pickle.loads(cache_path.read_bytes())
            if skipped and not skip_unreconstructable:
                raise ValueError(f"Cannot reconstruct {skipped[0]['event']}: {skipped[0]['reason']}")
            return g, reconstructed, skipped
    matches = pd.read_parquet(snap / "gptilt" / "matches.parquet")
    pg = pd.read_parquet(snap / "gptilt" / "games.parquet",
                         columns=["riot_game_id", "datetime_utc", "team_blue", "team_red"])
    reconstructed, skipped = [], []
    specs = event_specs(events) if since is None else event_specs(events, since=since)
    for kind, year, _ in specs:
        try:
            reconstructed.append(reconstruct_event(g, matches, pg, kind, year))
        except ValueError as exc:
            message = f"Cannot reconstruct {kind}_{year}: {exc}"
            if not skip_unreconstructable:
                raise ValueError(message) from exc
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            failure = {"event": f"{kind}_{year}", "reason": str(exc)}
            if kind != "worlds" or year <= 2022:
                try:
                    format_event = reconstruct_event(g, matches, pg, kind, year, resolve_identities=False)
                    failure["verified_format_only"] = format_event.report()
                except ValueError:
                    pass  # The original reconstruction error stays explicit.
            skipped.append(failure)
    bt._require(reconstructed, "No events could be reconstructed")
    if cache_path is not None:
        cache_path.write_bytes(pickle.dumps((reconstructed, skipped)))
    return g, reconstructed, skipped


def run_backtest(snap, *, events=EVENTS, n=20000, seed=2026, verbose=True, tournament_scale=1.0,
                 skip_unreconstructable=False, since=None):
    bt._require(n >= 20000, "Tournament backtest requires at least 20000 simulations")
    g, reconstructed, skipped = load_events(snap, events, skip_unreconstructable=skip_unreconstructable, since=since)
    report = {"schema_version": 2, "snapshot": snap.name, "events": list(parse_events(events)),
              "n": n, "seed": seed, "tournaments": {}, "skipped": skipped,
              "protocol": {"cutoff": "Reuse fit_before_cutoff, strictly before each event's first series; frozen at both checkpoints",
                           "stages": "reach main bracket (8 MSI/EWC, 4 First Stand), top four, final, champion",
                           "rps": "Four-boundary normalized RPS; First Stand duplicates main/top-four boundary to retain the existing four-stage score",
                           "pooling": "Team-event weighted, all original entrants including known eliminated teams",
                           "uniform": "Exact equal-skill probabilities through the verified formats; direct seeds retain guaranteed qualification",
                           "seeds": "Worlds: seed + year*10 + checkpoint index; others add 100000*event family index",
                           "limitations": "Retrospective snapshot; structural draw slots fixed before event; unresolved formats/identities raise unless explicitly excluded; no significance claim"}}
    if since is not None:
        report["since"] = since
        report["protocol"]["training_start_year"] = "2014 for pre-2023 events; 2019 for the original pool, preserving its fits"
        report["protocol"]["old_msi_stages"] = "2017-22: main six-team round robin, top four, final, champion; 2021-22 first groups precede main/rumble"
    for event in reconstructed:
        entry = {"reconstruction": event.report(), "fits": {}, "checkpoints": {cp: {} for cp in CHECKPOINTS}}
        for variant in bt.VARIANTS:
            if verbose:
                print(f"{event.key}: {variant}", flush=True)
            model, fit = None, None
            if variant != "uniform":
                history = g[g.year >= 2019].reset_index(drop=True) if since is not None and event.year >= 2023 else g
                model, fit, seconds, hit = cached_fit(history, event.cutoff, plain=variant == "plain_elo")
                entry["fits"][variant] = {**fit, "fit_seconds": seconds, "cache_hit": hit,
                    "field_ratings": {t.name: model.strength(t.team_id) for t in event.teams}}
                if verbose:
                    print(f"  fit {seconds:.1f}s, cache={hit}", flush=True)
            for cp_index, cp in enumerate(CHECKPOINTS):
                run_seed = event_seed(event, seed, cp_index)
                probs = simulate(event, model, fit, cp, n=n, seed=run_seed, scale=tournament_scale)
                entry["checkpoints"][cp][variant] = {"seed": run_seed, **forecast_entry(event, probs)}
        report["tournaments"][event.key] = entry
    report["pooled"] = pooled_scores(report["tournaments"], bt.VARIANTS)
    return report


def event_seed(event, seed, cp_index):
    return seed + event.year*10 + cp_index + 100000*EVENTS.index(event.kind)


def metric_table(pooled, variants):
    lines = ["| Pool | Checkpoint | Model | Teams | RPS | Main LL | Top-four LL | Final LL | Champion LL |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for group, cps in pooled.items():
        for cp, rows in cps.items():
            for variant in variants:
                m = rows[variant]
                lines.append(f"| {group} | {cp} | {variant} | {m['n_teams']} | {m['rps']:.6f} | " +
                             " | ".join(f"{m['stages'][s]['log_loss']:.6f}" for s in STAGES) + " |")
    return lines


def markdown_report(report):
    lines = ["# International tournament backtest: 2023–2026", "",
             f"Offline snapshot `{report['snapshot']}`; {report['n']:,} draws per model/event/checkpoint; seed {report['seed']}.", "",
             "## Protocol", ""]
    if "since" in report:
        lines[0] = f"# International tournament backtest: {report['since']}-2026"
    lines += [f"- **{k}:** {v}" for k, v in report["protocol"].items()]
    lines += ["", "Worlds-only CLI defaults and its original reports remain unchanged. Expanded results use separate report files.",
              "Ratings, tuning, calibration, identity evidence, region assignment and series noise use only games strictly before the first series. "
              "Qualification results condition only the later checkpoint; ratings remain frozen. "
              "Natural-log stage losses clip realized probabilities at 1e-6. RPS equals the average of the four nested stage Brier scores. "
              "Because formats and field sizes differ, pooled scores describe this event mix; the separate Worlds pool preserves the original benchmark.", "",
              "## Reconstructed events", "",
              "| Event | Teams | Series | Exclusive UTC cutoff | Knockout start | Champion |",
              "|---|---:|---:|---|---|---|"]
    for key, entry in report["tournaments"].items():
        r = entry["reconstruction"]
        teams = entry["checkpoints"]["pre_event"]["uniform"]["teams"]
        champion = next(t["name"] for t in teams if t["actual_category"] == 4)
        count = len(r.get("series", [])) or 40
        lines.append(f"| {key} | {len(teams)} | {count} | {r['cutoff_utc_exclusive']} | "
                     f"{r.get('knockout_start_utc')} | {champion} |")
    lines += ["", "Skipped events: " + ("none." if not report["skipped"] else "listed below; each raises by default."), ""]
    for skipped in report["skipped"]:
        lines += [f"- **{skipped['event']}:** {skipped['reason']}"]
        if "verified_format_only" in skipped:
            r = skipped["verified_format_only"]
            lines += [f"  Format-only replay verified ({len(r['teams'])} teams, {len(r['series'])} series); no forecast/scoring."]
            lines += [f"  {note}" for note in r["notes"]]
    lines += ["", "Worlds 2026 is outside the completed Worlds 2023–2025 benchmark; showmatches, online qualifiers and regional Road to MSI events are excluded.", ""]
    for key, entry in report["tournaments"].items():
        lines.append(f"### {key}")
        lines.append("")
        lines += [f"- {note}" for note in entry["reconstruction"]["notes"]]
        lines.append("")
    lines += ["## Pooled scores", ""] + metric_table(report["pooled"], bt.VARIANTS)
    if "all" in report["pooled"]:
        pre, ko = report["pooled"]["all"]["pre_event"], report["pooled"]["all"]["pre_knockout"]
        count = pre["region_elo"]["n_events"]
        lines += ["", "## Interpretation", "",
                  f"The scored pool has {count} events and {pre['region_elo']['n_teams']} team-event observations per checkpoint. "
                  f"Pre-event RPS is {pre['region_elo']['rps']:.6f} for RegionElo, {pre['plain_elo']['rps']:.6f} for plain Elo "
                  f"and {pre['uniform']['rps']:.6f} for uniform. Before knockouts the corresponding values are "
                  f"{ko['region_elo']['rps']:.6f}, {ko['plain_elo']['rps']:.6f} and {ko['uniform']['rps']:.6f}.", "",
                  f"The all-event knockout champion log-loss is {ko['region_elo']['stages']['champion']['log_loss']:.6f} "
                  f"for RegionElo versus {ko['uniform']['stages']['champion']['log_loss']:.6f} for uniform; "
                  "an RPS gain does not establish good title calibration. Lower knockout RPS also benefits from known qualification outcomes, "
                  "rather than updated ratings. The separate Worlds pool preserves the original benchmark exactly.", "",
                  "The sample still has dependent outcomes within events and repeated teams across events. Format and field-size differences "
                  f"affect pooled scores, and {len(report['skipped'])} exclusions constrain coverage. At {report['n']:,} draws a single Monte Carlo probability "
                  "has at most about 0.35 percentage points standard error. Fixed structural draw slots, the original Worlds draw "
                  "approximations, and retrospective snapshot revisions remain limitations. No statistical significance claim is made. "
                  "See tournament_scale_events.md for the held-out uncertainty-selection gate."]
    lines += ["", "## Per-event scores", ""]
    per_event = {key: entry["checkpoints"] for key, entry in report["tournaments"].items()}
    per_event = {key: {cp: {v: x["metrics"] for v, x in rows.items()} for cp, rows in cps.items()}
                 for key, cps in per_event.items()}
    lines += metric_table(per_event, bt.VARIANTS)
    lines += ["", "## Cutoff audits", "",
              "| Event | Model | Fit seconds | Games | Latest training UTC | Latest calibration UTC | On/after cutoff |",
              "|---|---|---:|---:|---|---|---:|"]
    for key, entry in report["tournaments"].items():
        for variant, fit in entry["fits"].items():
            lines.append(f"| {key} | {variant} | {fit['fit_seconds']:.1f} | {fit['n_games_tuning_and_ratings']} | "
                         f"{fit['latest_game_tuning_and_ratings_utc']} | {fit['latest_calibration_game_utc']} | "
                         f"{fit['n_on_or_after_cutoff_used']} |")
    lines += ["", "Full reconstruction nodes, per-team records/probabilities, identity evidence, tuning grids and training-ID hashes are in the JSON.", "",
              "## Reproduce", "", "```powershell",
              f".venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot {report['snapshot']} --events worlds,msi,first_stand,ewc" + (" --skip-unreconstructable" if report['skipped'] else ""),
              ".venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29 --events worlds,msi,first_stand,ewc" + (" --skip-unreconstructable" if report['skipped'] else ""),
              ".venv/Scripts/python -m pytest -q tests -p no:cacheprovider", "```", ""]
    rendered = "\n".join(lines)
    if "since" in report:
        rendered = rendered.replace("the separate Worlds pool preserves the original benchmark",
                                    "the Worlds pool now includes the earlier events")
        rendered = rendered.replace("The separate Worlds pool preserves the original benchmark exactly.",
                                    "The original nine-event fits and probabilities are retained exactly.")
        rendered = rendered.replace("Worlds 2023–2025 benchmark", f"Worlds {report['since']}–2025 benchmark")
        rendered = rendered.replace("tournament_scale_events.md", "tournament_scale_all.md")
        rendered = rendered.replace("--snapshot 2026-10-29 --events", f"--snapshot {report['snapshot']} --events")
        rendered = rendered.replace("--events worlds,msi,first_stand,ewc", f"--events worlds,msi,first_stand,ewc --since {report['since']}")
    return rendered
