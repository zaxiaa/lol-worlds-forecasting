"""Per-minute pro game frames from the (unofficial) lolesports livestats feed.

UNTESTED against live responses: written from the community OpenAPI spec
(vickz84259.github.io/lolesports-api-docs). The x-api-key below is the public
key the lolesports.com website itself sends; this API isn't documented or
supported by Riot and can change without notice.

Output: data/frames/pro/<esports_game_id>.parquet, one row per sampled minute.
"""
from __future__ import annotations

import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from .data import ROOT

GW = "https://esports-api.lolesports.com/persisted/gw"
FEED = "https://feed.lolesports.com/livestats/v1"
KEY = "0TvQnueqKa5mxJntVWt0w4LpLfEkrV1Ta8rQBb9Z"
OUT = ROOT / "data" / "frames" / "pro"


def _get(url: str, params: dict | None = None, key: bool = True, retries: int = 3,
         timeout: float = 30):
    if params:
        url += "?" + urllib.parse.urlencode(params, doseq=True)
    req = urllib.request.Request(url, headers={"x-api-key": KEY} if key else {})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
                return json.loads(body) if body else None
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):
                return None
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            # read timeouts / dropped connections are transient: back off and retry
            time.sleep(2 ** attempt)
    return None


def _required(url: str, params: dict):
    """Metadata endpoints require a body, unlike unpublished frame windows."""
    result = _get(url, params)
    if result is None:
        raise RuntimeError(f"Required feed metadata unavailable: {url}")
    return result


def leagues() -> list[dict]:
    return _required(f"{GW}/getLeagues", {"hl": "en-US"})["data"]["leagues"]


def completed_matches(league_id: str, since: str) -> list[dict]:
    """Walk getSchedule pages backwards until events are older than `since` (YYYY-MM-DD)."""
    out, token = [], None
    while True:
        params = {"hl": "en-US", "leagueId": league_id}
        if token:
            params["pageToken"] = token
        sched = _required(f"{GW}/getSchedule", params)["data"]["schedule"]
        raw = sched["events"]
        events = [e for e in raw if e.get("type") == "match"]
        out += [e for e in events if e["state"] == "completed" and e["startTime"][:10] >= since]
        token = sched["pages"].get("older")
        # stop on age using ALL events: a page of broadcast "show" entries isn't the end
        if not token or not raw or min(e["startTime"][:10] for e in raw) < since:
            return out


def match_games(match_id: str) -> list[dict]:
    ev = _required(f"{GW}/getEventDetails", {"hl": "en-US", "id": match_id})["data"]["event"]
    teams = {t["id"]: t["name"] for t in ev["match"]["teams"]}
    return [{"esports_game_id": g["id"], "match_id": match_id, "number": g["number"],
             "teams": {s["side"]: teams.get(s["id"]) for s in g["teams"]}}
            for g in ev["match"]["games"] if g["state"] == "completed"]


def _iso(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _parse_ts(x: str) -> dt.datetime:
    return dt.datetime.fromisoformat(x.replace("Z", "+00:00"))


def _align(t: dt.datetime) -> dt.datetime:
    return t.replace(microsecond=0, second=t.second - t.second % 10)  # feed wants 10 s alignment


def frame_row(f: dict) -> dict:
    """Team totals shared by the offline collector and live serving."""
    row = {"ts": f["rfc460Timestamp"], "state": f["gameState"]}
    for side in ("blueTeam", "redTeam"):
        s, p = f[side], side[0]
        row |= {f"{p}_gold": s["totalGold"], f"{p}_kills": s["totalKills"],
                f"{p}_towers": s["towers"], f"{p}_inhibs": s["inhibitors"],
                f"{p}_barons": s["barons"], f"{p}_dragons": len(s["dragons"]),
                f"{p}_dragon_types": ",".join(s["dragons"]),
                f"{p}_cs": sum(x["creepScore"] for x in s["participants"]),
                f"{p}_levels": sum(x["level"] for x in s["participants"])}
    return row


def _find_start(game_id: str, hint: dt.datetime | None, max_probe_min: int = 120):
    """First window whose frame is in_game, probing forward a minute at a time from
    `hint` (match start, or the previous game's end). Without a hint, fall back to the
    parameterless window, which for a finished game may be its END, so it is only
    accepted when that frame is not already 'finished'."""
    if hint is None:
        w = _get(f"{FEED}/window/{game_id}", key=False)
        if w and w.get("frames") and w["frames"][0]["gameState"] == "in_game":
            return w, _align(_parse_ts(w["frames"][0]["rfc460Timestamp"]))
        return None, None
    t = _align(hint)
    for _ in range(max_probe_min):
        w = _get(f"{FEED}/window/{game_id}", {"startingTime": _iso(t)}, key=False)
        if w and w.get("frames"):
            state = w["frames"][0]["gameState"]
            if state == "in_game":
                return w, t
            if state == "finished":  # overshot: the hint was after this game
                return None, None
        t += dt.timedelta(minutes=1)
        time.sleep(0.05)
    return None, None


def game_frames(game_id: str, start_hint: dt.datetime | None = None, step_s: int = 60,
                max_minutes: int = 90) -> pd.DataFrame | None:
    first, t = _find_start(game_id, start_hint)
    if first is None:
        return None
    meta = first.get("gameMetadata") or {}
    rows, last_ts = [], None
    for _ in range(max_minutes * 60 // step_s):
        win = _get(f"{FEED}/window/{game_id}", {"startingTime": _iso(t)}, key=False)
        if not win or not win.get("frames"):
            break
        f = win["frames"][0]
        meta = meta or win.get("gameMetadata") or {}
        if f["gameState"] == "finished" or f["rfc460Timestamp"] == last_ts:
            break  # the finished frame is the outcome itself; a repeated ts means the feed stalled
        last_ts = f["rfc460Timestamp"]
        t += dt.timedelta(seconds=step_s)
        time.sleep(0.1)
        if f["gameState"] != "in_game":  # paused: not game time
            continue
        rows.append(frame_row(f))
    if len(rows) < 5:
        print(f"  WARNING game {game_id}: only {len(rows)} in-game frames; skipped")
        return None
    df = pd.DataFrame(rows)
    # game minutes = in-game samples so far (paused samples were skipped)
    df["minute"] = np.arange(len(df)) * step_s / 60
    df["esports_game_id"] = game_id
    df["patch"] = meta.get("patchVersion")
    for side, p in (("blueTeamMetadata", "b"), ("redTeamMetadata", "r")):
        for pm in (meta.get(side) or {}).get("participantMetadata", []):
            df[f"{p}_{pm['role']}_champ"] = pm["championId"]
    return df


def _collect_match(slug: str, m: dict) -> list[dict]:
    """All games of one match, in order: each game's start is probed from the
    previous game's end, so games within a match stay sequential."""
    rows = []
    hint = _parse_ts(m["startTime"])
    for g in sorted(match_games(m["match"]["id"]), key=lambda x: x["number"]):
        rows.append({k: v for k, v in g.items() if k != "teams"} | {
            "league": slug, "start": m["startTime"],
            "blue": g["teams"].get("blue"), "red": g["teams"].get("red")})
        dest = OUT / f"{g['esports_game_id']}.parquet"
        if dest.exists():
            hint = _parse_ts(pd.read_parquet(dest, columns=["ts"]).ts.iloc[-1])
            continue
        df = game_frames(g["esports_game_id"], start_hint=hint)
        if df is not None:
            hint = _parse_ts(df.ts.iloc[-1])
            df.to_parquet(dest)
        print(f"  {slug} {m['startTime'][:10]} {g['teams']} g{g['number']}: "
              f"{'no frames' if df is None else f'{len(df)} frames'}", flush=True)
    return rows


def collect(league_slugs: list[str], since: str, workers: int = 6) -> None:
    """Fetch every completed game; matches run in parallel (`workers`), and the
    index is rewritten after each match so an interrupted run keeps its progress."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    OUT.mkdir(parents=True, exist_ok=True)
    idx_file = OUT / "index.csv"
    index = pd.read_csv(idx_file).to_dict("records") if idx_file.exists() else []
    seen = {str(r["esports_game_id"]) for r in index}
    ids = {l["slug"]: l["id"] for l in leagues()}
    jobs = [(slug, m) for slug in league_slugs for m in completed_matches(ids[slug], since)]
    print(f"{len(jobs)} matches to check", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_collect_match, slug, m) for slug, m in jobs]
        for f in as_completed(futures):
            try:
                rows = f.result()
            except Exception as e:  # one bad match must not abort hours of fetching
                print(f"  match failed, skipped (rerun to retry): {type(e).__name__}: {e}", flush=True)
                continue
            for r in rows:
                if str(r["esports_game_id"]) not in seen:
                    seen.add(str(r["esports_game_id"]))
                    index.append(r)
            pd.DataFrame(index).to_csv(idx_file, index=False)
