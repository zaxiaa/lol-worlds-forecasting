"""Data Dragon identity mapping. Icons are optional; champion text is always visible."""
from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from lolworlds.data import ROOT

CDN = "https://ddragon.leagueoflegends.com"
CACHE = ROOT / "data/ddragon/champion.json"
ALIASES = {"wukong": "monkeyking", "nunuandwillump": "nunu", "nunuwillump": "nunu",
           "renataglasc": "renata"}


def normalize(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


def champion_mapping(champions, catalog: dict) -> dict[str, str]:
    lookup = {}
    for c in catalog.get("data", {}).values():
        for name in (c["id"], c["name"], c["key"]):
            lookup[normalize(name)] = c["id"]
    return {name: lookup[ALIASES.get(normalize(name), normalize(name))]
            for name in champions if ALIASES.get(normalize(name), normalize(name)) in lookup}


def canonical_names(champions, catalog: dict) -> dict[str, str]:
    """Resolve feed championId (numeric key, CDN id, or display name) to our name."""
    by_id = {v: k for k, v in champion_mapping(champions, catalog).items()}
    result = {normalize(c): c for c in champions}
    for c in catalog.get("data", {}).values():
        if c["id"] in by_id:
            for alias in (c["id"], c["name"], c["key"]):
                result[normalize(alias)] = by_id[c["id"]]
    # Text aliases still work when the disk cache is unavailable.
    for alias, target in ALIASES.items():
        if alias in result:
            result[target] = result[alias]
    return result


def load_catalog(path: Path = CACHE, refresh: bool = False) -> dict:
    """Refresh from Riot on demand, retaining a disk copy for offline starts."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    if saved and not refresh:
        return saved
    try:
        with urllib.request.urlopen(f"{CDN}/api/versions.json", timeout=3) as response:
            version = json.load(response)[0]
        with urllib.request.urlopen(f"{CDN}/cdn/{version}/data/en_US/champion.json", timeout=3) as response:
            raw = json.load(response)
        catalog = {"version": version, "data": {key: {k: c[k] for k in ("id", "key", "name")}
                                              for key, c in raw["data"].items()}}
    except (OSError, ValueError, KeyError, IndexError):
        return saved
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # A read-only disk should not discard a successfully fetched catalog.
    return catalog


def icon_url(champion: str, catalog: dict, mapping: dict) -> str | None:
    champ_id = mapping.get(champion)
    return f"{CDN}/cdn/{catalog['version']}/img/champion/{champ_id}.png" if champ_id and catalog.get("version") else None
