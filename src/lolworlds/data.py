"""Raw snapshots and the canonical game table.

Raw files are saved under data/raw/<YYYY-MM-DD>/ and never modified, so any
forecast can be re-run against exactly the data that existed when it was made.
"""
from __future__ import annotations

import datetime as dt
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

CHAINCC_URL = "https://chaincc.lol/data/chaincc-{kind}-{year}.csv.gz"
GPTILT_URL = "https://huggingface.co/api/datasets/gptilt/lol-esports-matches/parquet/{config}/train/0.parquet"

INTERNATIONAL = {"WLDs", "MSI", "EWC", "FST"}
# Same league under a different name. 2025 merged the Americas into the LTA
# (North/South conferences) and PCS into the LCP; 2026 went back to LCS/CBLOL.
LEAGUE_ALIASES = {"LTA N": "LCS", "LTA S": "CBLOL", "PCS": "LCP"}


def fetch(snapshot: str | None = None, years=range(2014, dt.date.today().year + 1)) -> Path:
    """Download into a NEW snapshot directory. Existing snapshots are never touched:
    a second fetch on the same day gets a time suffix (2026-10-29T2215), which still
    sorts after the day's first snapshot. Files land in a temp dir that is renamed
    only once every download succeeded."""
    name = snapshot or dt.date.today().isoformat()
    if (RAW / name).exists():
        if snapshot:
            raise FileExistsError(f"snapshot {name} exists; raw snapshots are immutable")
        name = dt.datetime.now().strftime("%Y-%m-%dT%H%M")
    snap, tmp = RAW / name, RAW / f".tmp-{name}"
    (tmp / "chaincc").mkdir(parents=True, exist_ok=True)
    (tmp / "gptilt").mkdir(parents=True, exist_ok=True)
    for y in years:
        for kind in ("teams", "players"):
            _download(CHAINCC_URL.format(kind=kind, year=y), tmp / "chaincc" / f"{kind}-{y}.csv.gz")
    for config in ("games", "matches", "tournaments"):
        _download(GPTILT_URL.format(config=config), tmp / "gptilt" / f"{config}.parquet")
    # compare with the newest real snapshot; the temp dir itself must not count
    existing = sorted(d for d in RAW.iterdir() if d.is_dir() and not d.name.startswith("."))
    prev = existing[-1] if existing else None
    if prev is not None and _same_files(tmp, prev):
        import shutil
        shutil.rmtree(tmp)
        print(f"  no new data: identical to snapshot {prev.name}; keeping it")
        return prev
    tmp.rename(snap)
    return snap


def _same_files(a: Path, b: Path) -> bool:
    import hashlib
    digest = lambda d: {f.relative_to(d).as_posix(): hashlib.md5(f.read_bytes()).hexdigest()
                        for f in sorted(d.rglob("*")) if f.is_file()}
    return digest(a) == digest(b)


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "lolworlds/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        f.write(r.read())
    print(f"  {dest.relative_to(ROOT)}  {dest.stat().st_size / 1e6:.1f} MB")


def latest_snapshot() -> Path:
    snaps = sorted(p for p in RAW.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not snaps:
        raise FileNotFoundError("no snapshots; run `lolworlds fetch` first")
    return snaps[-1]


def load_team_rows(snap: Path, since_year: int = 2019) -> pd.DataFrame:
    files = sorted((snap / "chaincc").glob("teams-*.csv.gz"))
    files = [f for f in files if int(f.stem.split("-")[1][:4]) >= since_year]
    t = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    t["date"] = pd.to_datetime(t["date"])
    t["league"] = t["league"].replace(LEAGUE_ALIASES)
    t["result"] = t["result"].astype(str).str.upper().isin(["TRUE", "1"])
    return t


def load_player_rows(snap: Path, since_year: int = 2019) -> pd.DataFrame:
    files = sorted((snap / "chaincc").glob("players-*.csv.gz"))
    files = [f for f in files if int(f.stem.split("-")[1][:4]) >= since_year]
    cols = ["game_id", "side", "position", "playername", "team_name"]
    if not files:
        return pd.DataFrame(columns=cols)
    return pd.concat([pd.read_csv(f, usecols=cols, dtype=object, na_filter=False) for f in files],
                     ignore_index=True)


def _lineup_maps(p: pd.DataFrame) -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    if p.empty:
        return {}, {}
    gids = p["game_id"].to_numpy()
    sides = p["side"].to_numpy()
    names = p["playername"].to_numpy()
    if (len(p) % 5 == 0
            and (gids[0::5] == gids[1::5]).all() and (gids[0::5] == gids[2::5]).all()
            and (gids[0::5] == gids[3::5]).all() and (gids[0::5] == gids[4::5]).all()
            and (sides[0::5] == sides[1::5]).all() and (sides[0::5] == sides[2::5]).all()
            and (sides[0::5] == sides[3::5]).all() and (sides[0::5] == sides[4::5]).all()):
        names_5 = names.reshape(-1, 5)
        valid = (names_5 != "").all(axis=1)
        bg, bs = gids[0::5], sides[0::5]
        bm, rm = (bs == "Blue") & valid, (bs == "Red") & valid
        return dict(zip(bg[bm], map(tuple, names_5[bm]))), dict(zip(bg[rm], map(tuple, names_5[rm])))
    valid = p[p["playername"].notna() & (p["playername"] != "")]
    grouped = valid.groupby(["side", "game_id"], sort=False)["playername"].agg(tuple)
    grouped = grouped[grouped.map(len) == 5]
    blue = grouped.loc["Blue"].to_dict() if "Blue" in grouped.index else {}
    red = grouped.loc["Red"].to_dict() if "Red" in grouped.index else {}
    return blue, red


_GAMES_CACHE: dict = {}


def games(snap: Path, since_year: int = 2019, lineups: bool = False) -> pd.DataFrame:
    """Cached wrapper around `_games` (CSV parsing takes seconds and several
    steps of one command ask for the same table). Returns a copy, so callers
    may add or modify columns freely."""
    key = (str(Path(snap).resolve()), since_year, lineups)
    if key not in _GAMES_CACHE:
        _GAMES_CACHE[key] = _games(Path(snap), since_year, lineups)
    return _GAMES_CACHE[key].copy()


def _games(snap: Path, since_year: int = 2019, lineups: bool = False) -> pd.DataFrame:
    """One row per game from the blue side's perspective, sorted by time.

    Only columns known *before* the game (plus the outcome `y` and the 10/15
    minute snapshots) are kept, so end-of-game totals can't leak into models.
    """
    t = load_team_rows(snap, since_year)
    shared = ["game_id", "date", "league", "year", "split", "playoffs", "patch", "game_number"]
    per_side = ["team_id", "team_name", "result", "first_pick",
                *[f"ban{i}" for i in range(1, 6)], *[f"pick{i}" for i in range(1, 6)],
                *[f"{s}at{m}" for m in (10, 15)
                  for s in ("gold", "golddiff", "xpdiff", "csdiff", "kills", "deaths")]]
    per_side = [c for c in per_side if c in t.columns]
    blue = t.loc[t.side == "Blue", shared + per_side]
    red = t.loc[t.side == "Red", ["game_id"] + per_side]
    g = blue.merge(red, on="game_id", suffixes=("_b", "_r"))
    g["y"] = g.pop("result_b").astype(int)
    g = g.drop(columns=["result_r"])
    # stable, with game_number as tie-break: some series games share a timestamp
    g = g.sort_values(["date", "game_number", "game_id"], kind="mergesort").reset_index(drop=True)
    # "WLDs" also tags regional qualifiers, so international = teams from different home leagues
    hl = home_leagues(g)
    hb = pd.Series(list(zip(g.team_id_b, g.year))).map(hl)
    hr = pd.Series(list(zip(g.team_id_r, g.year))).map(hl)
    g["cross_league"] = (g.league.isin(INTERNATIONAL) & (hb != hr) & hb.notna() & hr.notna()).values
    # starting fives (players_b / players_r) are needed for roster/player ratings;
    # loading every player file costs ~100 MB of CSV, so it's opt-in
    blue_lu, red_lu = _lineup_maps(load_player_rows(snap, since_year)) if lineups else ({}, {})
    if blue_lu or red_lu:
        gids = g["game_id"].to_numpy(dtype=object)
        g["players_b"] = [blue_lu.get(gid, ()) for gid in gids]
        g["players_r"] = [red_lu.get(gid, ()) for gid in gids]
    return g


def home_leagues(g: pd.DataFrame) -> dict[tuple[str, int], str]:
    """(team_id, year) -> the domestic league the team played most that year.

    League membership is fixed before a season starts, so using the whole
    year here isn't leakage.
    """
    long = pd.concat([
        g[["team_id_b", "year", "league"]].set_axis(["team_id", "year", "league"], axis=1),
        g[["team_id_r", "year", "league"]].set_axis(["team_id", "year", "league"], axis=1),
    ])
    dom = long[~long.league.isin(INTERNATIONAL)]
    mode = dom.groupby(["team_id", "year"]).league.agg(lambda s: s.value_counts().index[0])
    return mode.to_dict()


def team_names(g: pd.DataFrame) -> dict[str, str]:
    """team_id -> most recent display name."""
    long = pd.concat([
        g[["date", "team_id_b", "team_name_b"]].set_axis(["date", "id", "name"], axis=1),
        g[["date", "team_id_r", "team_name_r"]].set_axis(["date", "id", "name"], axis=1),
    ]).sort_values("date")
    return long.groupby("id").name.last().to_dict()


def series_from_games(g: pd.DataFrame, gap_hours: float = 8.0) -> pd.DataFrame:
    """Group consecutive games between the same two teams into series.

    ChainCC leaves the series fields empty for recent seasons, so a series is
    a run of games between one team pair with gaps under `gap_hours`, broken
    early whenever game_number fails to increase (two Bo1s on the same day).
    """
    g = g.copy()
    a = np.where(g.team_id_b < g.team_id_r, g.team_id_b, g.team_id_r)
    b = np.where(g.team_id_b < g.team_id_r, g.team_id_r, g.team_id_b)
    g["team_a"], g["team_b"] = a, b
    g["a_won"] = np.where(g.team_id_b == g.team_a, g.y, 1 - g.y)
    has_gn = "game_number" in g
    g = g.sort_values(["date", "game_number"] if has_gn else ["date"], kind="mergesort")
    grp = g.groupby(["team_a", "team_b"])
    new = grp.date.diff() > pd.Timedelta(hours=gap_hours)
    if has_gn:
        new |= g.game_number <= grp.game_number.shift()
    g["series_no"] = new.astype(int).groupby([g.team_a, g.team_b]).cumsum()
    s = g.groupby(["team_a", "team_b", "series_no"]).agg(
        start=("date", "min"), league=("league", "first"), games=("game_id", "size"),
        a_wins=("a_won", "sum")).reset_index()
    s["b_wins"] = s.games - s.a_wins
    return s.sort_values("start").reset_index(drop=True)
