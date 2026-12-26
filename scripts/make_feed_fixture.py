"""Keep real responses used by a replay, without unused feed payloads.

Run from the repository root:
  .venv/Scripts/python scripts/make_feed_fixture.py RECORDING OUTPUT

FramePipeline only consumes the earliest and latest frame in each window.
Keep both, with exactly the fields frame_row reads, plus authoritative team ids.
Metadata retains parser inputs, including missing keys and incorrect sides.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lolworlds import ingame, livestats
from lolworlds.live import LiveTracker, load_context
from lolworlds.live_replay import ReplayClient, _timeline, request_key


def keep(obj, keys):
    return {k: obj[k] for k in keys if k in obj}


def compact_event(event):
    out = keep(event, ("id", "type", "state", "startTime"))
    if "league" in event:
        out["league"] = keep(event["league"], ("id", "slug", "name"))
    if "match" in event:
        match = event["match"]
        out["match"] = keep(match, ("id", "strategy"))
        out["match"]["teams"] = [keep(t, ("id", "name", "result")) for t in match["teams"]]
        if "games" in match:
            out["match"]["games"] = [keep(g, ("id", "number", "state", "startTime", "teams"))
                                      for g in match["games"]]
    return out


def compact(entry):
    out = keep(entry, ("t", "url", "params", "empty", "error"))
    if "result" not in entry:
        return out
    result = entry["result"]
    if "/window/" in entry["url"]:
        frames = result.get("frames", [])
        ends = sorted(frames, key=lambda f: livestats._parse_ts(f["rfc460Timestamp"]))
        if len(ends) > 1:
            ends = [ends[0], ends[-1]]
        result = {"frames": [
            keep(f, ("rfc460Timestamp", "gameState")) | {
                side: keep(f[side], ("totalGold", "totalKills", "towers", "inhibitors", "barons", "dragons")) | {
                    "participants": [keep(p, ("creepScore", "level")) for p in f[side]["participants"]]}
                for side in ("blueTeam", "redTeam")}
            for f in ends]}
        if "gameMetadata" in entry["result"]:
            meta = entry["result"]["gameMetadata"]
            result["gameMetadata"] = {side: keep(meta[side], ("esportsTeamId",))
                                      for side in ("blueTeamMetadata", "redTeamMetadata") if side in meta}
    elif entry["url"].endswith("getEventDetails"):
        result = {"data": {"event": compact_event(result["data"]["event"])}}
    elif entry["url"].endswith("getLive"):
        body = result["data"].get("schedule", result["data"])
        result = {"data": {"schedule": {"events": [compact_event(e) for e in body.get("events", [])]}}}
    out["result"] = result
    return out


def make_fixture(source, destination, step_s=10):
    client = ReplayClient(source)
    model, metadata = ingame.load_model()
    tracker = LiveTracker(model, metadata, load_context(), client=client, league="worlds")
    original = _timeline(client, tracker, step_s)
    previous, entries = {}, []
    # Keep boundaries even when their responses duplicate a previous poll: the
    # JSONL timestamps also define the duration of the session.
    boundaries = {min(range(len(client.entries)), key=lambda i: client.entries[i]["t"]),
                  max(range(len(client.entries)), key=lambda i: client.entries[i]["t"])}
    for index, entry in sorted(enumerate(client.entries), key=lambda pair: pair[1]["t"]):
        if index not in client.used_entries | boundaries:
            continue
        out = compact(entry)
        key = request_key(out["url"], out.get("params"))
        value = {k: v for k, v in out.items() if k != "t"}
        if previous.get(key) == value and index not in boundaries:
            continue
        previous[key] = value
        entries.append(out)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n"
                                   for e in entries), encoding="utf-8")
    # Selection/deduplication must preserve the complete observable timeline.
    fixture_client = ReplayClient(destination)
    fixture_tracker = LiveTracker(model, metadata, load_context(), client=fixture_client, league="worlds")
    replayed = _timeline(fixture_client, fixture_tracker, step_s)
    if replayed != original:
        raise ValueError("Compaction changed the replay timeline")
    print(f"{len(client.entries)} -> {len(entries)} requests; {destination.stat().st_size:,} bytes; "
          f"{len(original)} steps; {sum(r['error'] is not None for r in original)} error steps")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--step-s", type=float, default=10)
    args = parser.parse_args()
    make_fixture(args.source, args.destination, args.step_s)
