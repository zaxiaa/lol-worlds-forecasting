"""Read-only match setup and prior-game picks, isolated from draft interaction."""
from __future__ import annotations

import datetime as dt

import streamlit as st

from .ddragon import canonical_names, normalize
from .sequence import ORDER


def _when(start) -> str:
    """'Tue Nov 3 · 22:00 UTC' from an ISO time."""
    try:
        t = dt.datetime.fromisoformat(str(start).replace("Z", "+00:00")).astimezone(dt.timezone.utc)
    except ValueError:
        return "Upcoming"
    return f"{t:%a %b} {t.day} · {t:%H:%M} UTC"


def _worlds_names() -> set[str]:
    import yaml
    from lolworlds import data
    try:
        cfg = yaml.safe_load((data.ROOT / "config/worlds2026.yaml").read_text(encoding="utf-8"))
    except OSError:
        return set()
    return {t["name"] for t in cfg.get("teams", [])}


def _team_id(name, names):
    """Feed name -> team id. The names table holds every team ever seen (academies
    included), so fuzzy matches are often several: prefer an exact (case-insensitive)
    name, then a team in the Worlds field."""
    from lolworlds.odds import same_team
    exact = [t for t, n in names.items() if n == name] or         [t for t, n in names.items() if str(n).casefold() == str(name).casefold()]
    hits = exact or [t for t, n in names.items() if same_team(n, name)]
    if len(hits) > 1:
        field = _worlds_names()
        hits = [t for t in hits if names[t] in field] or hits
    return hits[0] if len(hits) == 1 else None


@st.cache_data(ttl=60, show_spinner=False)
def match_choices(names: tuple) -> list[dict]:
    from lolworlds import live, schedule
    names = dict(names)
    try:
        hint = live.current_or_next_match("worlds")
    except Exception:
        hint = None
    try:
        events = schedule.worlds_events()
    except Exception:
        events = []
    choices = []
    recent_cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=2)).isoformat()
    for event in sorted(events, key=lambda e: ({"inProgress": 0, "unstarted": 1}.get(e.get("state"), 2),
                                               e.get("startTime", ""))):
        if event.get("state") not in ("inProgress", "unstarted", "completed"):
            continue
        if event.get("state") == "completed" and event.get("startTime", "") < recent_cutoff:
            continue
        match = event.get("match") or {}
        teams = match.get("teams") or []
        if len(teams) != 2:
            continue
        ids = [_team_id(t.get("name", ""), names) for t in teams]
        if None in ids or ids[0] == ids[1]:
            continue
        wins = [int((t.get("result") or {}).get("gameWins") or 0) for t in teams]
        best_of = int((match.get("strategy") or {}).get("count") or 5)
        best_of = best_of if best_of in (1, 3, 5) else 5
        state = event["state"]
        when = _when(event.get("startTime"))
        prefix = {"inProgress": "LIVE", "completed": f"Played {when}"}.get(state, when)
        stage = event.get("blockName") or ""
        score = f" ({wins[0]}–{wins[1]})" if state != "unstarted" else ""
        choices.append({"id": str(match.get("id") or event.get("id")), "a": ids[0], "b": ids[1],
                        "wins": wins, "best_of": best_of,
                        "game": min(sum(wins) + 1, best_of), "start": event.get("startTime"),
                        "label": " · ".join(x for x in (prefix, stage, f"{names[ids[0]]} vs {names[ids[1]]}{score}",
                                                        f"Bo{best_of}") if x)})
    if hint:
        pair = [_team_id(n, names) for n in hint[:2]]
        if all(t is not None for t in pair) and pair[0] != pair[1]:
            found = next((c for c in choices if {c['a'], c['b']} == set(pair)), None)
            if found:
                choices.remove(found)
                choices.insert(0, found)
            else:
                choices.insert(0, {"id": "hint", "a": pair[0], "b": pair[1], "wins": [0, 0],
                                   "best_of": 5, "game": 1, "start": None,
                                   "label": f"{hint[2].upper()} · {hint[0]} vs {hint[1]}"})
    return choices


@st.cache_data(ttl=60, show_spinner=False)
def event_details(match_id):
    from lolworlds.live import LiveClient
    try:
        return LiveClient().event_details(match_id)
    except Exception:
        return {}


@st.cache_data(ttl=120, show_spinner=False)
def game_metadata(game_id):
    from lolworlds import livestats
    try:
        # For completed games the latest (finished) window still carries the picks.
        window = livestats._get(f"{livestats.FEED}/window/{game_id}", key=False, retries=1, timeout=3)
        return (window or {}).get("gameMetadata") or {}
    except Exception:
        return {}


def feed_defaults(choice, names, details):
    """Apply only published sides; schedule team order is not side information."""
    match = details.get("match") or {}
    games = match.get("games") or []
    active = next((g for g in games if g.get("state") == "inProgress"), None)
    game_no = int(active["number"]) if active else choice["game"]
    game = active or next((g for g in games if g.get("number") == game_no), {})
    teams = {str(t["id"]): _team_id(t.get("name", ""), dict(names)) for t in match.get("teams", [])}
    blue = next((teams.get(str(t["id"])) for t in game.get("teams", []) if t.get("side") == "blue"), None)
    meta = game_metadata(str(game["id"])) if game.get("id") else {}
    metadata_blue = teams.get(str((meta.get("blueTeamMetadata") or {}).get("esportsTeamId", "")))
    blue = metadata_blue or blue
    first = next((teams.get(str(t["id"])) for t in game.get("teams", []) if t.get("firstPick") is True), None)
    return min(game_no, choice["best_of"]), blue or choice["a"], first or blue or choice["a"], blue is not None


def fearless_locks(recent, a, b, game_no, champions, catalog, *, details=None, start=None):
    """ChainCC first, then per-game metadata for missing games; picks only.

    A selected feed series is date matched, so an old encounter between the same
    teams cannot silently lock today's champions. Partial coverage is explicit.
    """
    if game_no <= 1:
        return [], "Game 1: no earlier picks to lock."
    rows = [r for r in recent if {r["first"], r["second"]} == {a, b}]
    if start:
        stamp = dt.datetime.fromisoformat(start.replace("Z", "+00:00")).replace(tzinfo=None)
        rows = [r for r in rows if abs(dt.datetime.fromisoformat(r["date"]).replace(tzinfo=None) - stamp)
                <= dt.timedelta(hours=12)]
    if rows:
        latest = rows[-1]["series"]
        rows = [r for r in rows if r["series"] == latest]
    by_game, sources = {}, set()
    for r in rows:
        number = r["game_in_series"]
        picks = [c for (_, kind, _), c in zip(ORDER, r["actions"]) if kind == "pick" and c in champions]
        if number < game_no and len(picks) == 10:
            by_game[number] = picks
            sources.add("ChainCC")
    names = canonical_names(champions, catalog)
    for game in ((details or {}).get("match") or {}).get("games", []):
        number = int(game.get("number", 0))
        if not 1 <= number < game_no or number in by_game:
            continue
        meta = game_metadata(str(game["id"]))
        picks = [names.get(normalize(p.get("championId", "")))
                 for side in ("blueTeamMetadata", "redTeamMetadata")
                 for p in (meta.get(side) or {}).get("participantMetadata", [])]
        if len(picks) == 10 and all(picks):
            by_game[number] = picks
            sources.add("lolesports livestats")
    used = sorted({c for picks in by_game.values() for c in picks})
    missing = sorted(set(range(1, game_no)) - by_game.keys())
    source = f"Auto locks: {' + '.join(sorted(sources))} · {len(by_game)}/{game_no - 1} earlier games." if sources else "Auto locks unavailable."
    if missing:
        source += f" Missing games {', '.join(map(str, missing))}; add their picks in Advanced."
    return used, source
