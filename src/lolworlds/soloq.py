"""High-elo solo queue timelines from the official Riot API (Match-V5).

Needs a key from developer.riotgames.com in the RIOT_API_KEY env var.
A development key allows 20 requests/s and 100 per 2 minutes, which is
~1,500 timelines an hour, so the collector paces itself to that.

UNTESTED end to end: written against Riot's documented endpoints.

Output: data/frames/soloq/<match_id>.parquet, one row per minute (timeline
frames are already 60 s apart), with the same team-level columns as
livestats.py so one in-game model can train on both.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

from .data import ROOT

OUT = ROOT / "data" / "frames" / "soloq"
PLATFORM_TO_REGION = {"kr": "asia", "jp1": "asia", "euw1": "europe", "eun1": "europe",
                      "tr1": "europe", "na1": "americas", "br1": "americas", "vn2": "sea"}
_last: list[float] = []


KEY_FILE = ROOT / ".riot_api_key"  # gitignored; one line, the RGAPI-... key


def _key() -> str:
    key = os.environ.get("RIOT_API_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
    if not key:
        raise SystemExit("No Riot API key: set RIOT_API_KEY or put the key in .riot_api_key in the repo root")
    return key


def _get(url: str):
    key = _key()
    while True:
        now = time.time()
        _last[:] = [t for t in _last if now - t < 120]
        if len(_last) >= 95:  # stay under 100 per 2 minutes
            time.sleep(120 - (now - _last[0]) + 0.5)
            continue
        _last.append(now)
        # Riot's edge 403s the default Python-urllib User-Agent
        req = urllib.request.Request(url, headers={"X-Riot-Token": key, "User-Agent": "lolworlds/0.1 (research)"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", 10)))
                continue
            if e.code == 404:
                return None
            raise
        finally:
            time.sleep(0.06)


def apex_puuids(platform: str) -> list[str]:
    url = f"https://{platform}.api.riotgames.com/lol/league/v4/challengerleagues/by-queue/RANKED_SOLO_5x5"
    return [e["puuid"] for e in _get(url)["entries"] if "puuid" in e]


def match_ids(region: str, puuid: str, count: int = 20) -> list[str]:
    url = (f"https://{region}.api.riotgames.com/lol/match/v5/matches/by-puuid/{puuid}/ids"
           f"?queue=420&type=ranked&count={count}")
    return _get(url) or []


def timeline_frame_table(region: str, match_id: str) -> pd.DataFrame | None:
    base = f"https://{region}.api.riotgames.com/lol/match/v5/matches/{match_id}"
    m, tl = _get(base), _get(base + "/timeline")
    if not m or not tl or m["info"]["gameDuration"] < 15 * 60:  # skip remakes / early surrenders
        return None
    side = {p["participantId"]: ("b" if p["teamId"] == 100 else "r") for p in m["info"]["participants"]}
    blue_win = next(t["win"] for t in m["info"]["teams"] if t["teamId"] == 100)
    counts = {f"{s}_{k}": 0 for s in "br" for k in ("kills", "towers", "inhibs", "barons", "dragons")}
    rows = []
    for i, fr in enumerate(tl["info"]["frames"]):
        # the last frame is stamped at the nexus kill: it IS the outcome, so drop it
        if any(ev.get("type") == "GAME_END" for ev in fr["events"]):
            break
        for ev in fr["events"]:
            t, team = ev["type"], None
            if t == "CHAMPION_KILL" and ev.get("killerId") in side:
                counts[f"{side[ev['killerId']]}_kills"] += 1
            elif t == "BUILDING_KILL":
                # teamId is the team that LOST the building
                team = "r" if ev["teamId"] == 100 else "b"
                counts[f"{team}_{'towers' if ev['buildingType'] == 'TOWER_BUILDING' else 'inhibs'}"] += 1
            elif t == "ELITE_MONSTER_KILL" and ev.get("killerTeamId") in (100, 200):
                team = "b" if ev["killerTeamId"] == 100 else "r"
                if ev["monsterType"] == "DRAGON":
                    counts[f"{team}_dragons"] += 1
                elif ev["monsterType"] == "BARON_NASHOR":
                    counts[f"{team}_barons"] += 1
        row = {"minute": round(fr.get("timestamp", i * 60_000) / 60_000, 2), **counts}
        for s in "br":
            pf = [v for k, v in fr["participantFrames"].items() if side[int(k)] == s]
            row[f"{s}_gold"] = sum(p["totalGold"] for p in pf)
            row[f"{s}_cs"] = sum(p["minionsKilled"] + p["jungleMinionsKilled"] for p in pf)
            row[f"{s}_levels"] = sum(p["level"] for p in pf)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["match_id"], df["patch"] = match_id, ".".join(m["info"]["gameVersion"].split(".")[:2])
    df["blue_win"] = int(blue_win)
    df["start_ms"] = m["info"].get("gameStartTimestamp")  # for time-based splits in ingame.py
    return df


def collect(platform: str = "kr", players: int = 50, per_player: int = 20) -> None:
    region = PLATFORM_TO_REGION[platform]
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    for puuid in apex_puuids(platform)[:players]:
        for mid in match_ids(region, puuid, per_player):
            if mid in seen or (OUT / f"{mid}.parquet").exists():
                continue
            seen.add(mid)
            df = timeline_frame_table(region, mid)
            if df is not None:
                df.to_parquet(OUT / f"{mid}.parquet")
                print(f"  {mid}: {len(df)} min")
