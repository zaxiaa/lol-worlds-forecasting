"""Per-minute blue win probability; offline training and game-disjoint evaluation.

Pro frame labels and walk-forward priors are joined through metadata only. Solo
queue is a deliberately retrospective augmentation experiment: its current meta
postdates most held-out pro games. All reported test metrics use pro frames.
"""
from __future__ import annotations

import json
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import data

FRAMES = data.ROOT / "data" / "frames"
BASE_STATE = ["gold_diff", "kill_diff", "cs_diff", "level_diff", "tower_diff", "dragon_diff",
              "baron_diff", "inhib_diff"]
LATE_STATE = ["soul_diff", "elder_diff", "baron_buff_diff", "inhib_down_diff"]
ALL_LATE_STATE = ["soul_point_diff", *LATE_STATE]
STATE = [*BASE_STATE, *LATE_STATE]
FEATURES = ["minute", *STATE, "prior_logit", "domain_pro"]
KNOTS = np.array([0., 5., 10., 15., 20., 25., 30., 40., 60.])
BASE_SCALES = np.array([1000., 1., 10., 1., 1., 1., 1., 1.])
SCALES = np.array([1000., 1., 10., 1., 1., 1., 1., 1., 1., 1., 1., 1.])
FEATURE_SCALES = {**dict(zip(BASE_STATE, BASE_SCALES)), **{f: 1. for f in ALL_LATE_STATE}}
BASE_TV_FEATURES = [*BASE_STATE, "prior_logit"]
TV_FEATURES = [*STATE, "prior_logit"]
C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
UNITS = {**dict(zip(BASE_TV_FEATURES, ["1,000 gold", "kill", "10 CS", "summed team level",
                                       "tower", "dragon", "baron", "inhibitor", "pre-game logit"])),
         "soul_point_diff": "soul point", "soul_diff": "dragon soul",
         "elder_diff": "active elder buff", "baron_buff_diff": "active baron buff",
         "inhib_down_diff": "downed inhibitor"}
MONOTONE = [0, *([1] * len(STATE)), 1, 0]
DOMAINS = {"pro_snapshot": 1, "pro_frames": 1, "soloq": 0}
VALID_FROM, TEST_FROM = "2026-06-01", "2026-08-01"
META_COLUMNS = ["game_id", "date", "game_number", "team_name_b", "team_name_r"]
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 100, "monotone_constraints": MONOTONE,
          # The advanced method can violate gold monotonicity with mixed-domain
          # missing priors in the installed LightGBM. Basic enforces strict bounds.
          "monotone_constraints_method": "basic", "verbosity": -1,
          "num_threads": 4, "seed": 20261029, "deterministic": True, "force_col_wise": True}
SOLOQ_CAVEAT = ("Solo-queue games postdate most pro test games. They cannot reveal pro outcomes, "
                "but carry the current meta; variant B is an upper bound on the benefit of solo queue.")


def _state_cols(late_state=True) -> list[str]:
    if late_state is True:
        return list(STATE)
    if not late_state:
        return list(BASE_STATE)
    return [*BASE_STATE, *late_state]


def _tv_features(late_state=True) -> list[str]:
    return [*_state_cols(late_state), "prior_logit"]


def pro_snapshots(snap: Path, elo_logit=None, games=None) -> pd.DataFrame:
    g = data.games(snap) if games is None else games
    rows = []
    for m in (10, 15):
        rows.append(pd.DataFrame({
            "game_id": g.game_id.astype(str), "domain": "pro_snapshot", "date": g.date,
            "minute": float(m), "gold_diff": g[f"golddiffat{m}_b"],
            "kill_diff": g[f"killsat{m}_b"] - g[f"deathsat{m}_b"],
            "cs_diff": g[f"csdiffat{m}_b"], "blue_win": g.y, "league": g.league,
        }))
    out = pd.concat(rows, ignore_index=True).dropna(subset=["gold_diff"])
    for c in ("level_diff", "tower_diff", "dragon_diff", "baron_diff", "inhib_diff", *ALL_LATE_STATE):
        out[c] = np.nan
    out["prior_logit"] = out.game_id.map(elo_logit or {})
    out["domain_pro"] = 1
    return out


def derive_late_features(df: pd.DataFrame, game_col: str | None = None) -> pd.DataFrame:
    """Compute causal per-minute late-game state features using only frames <= t within each game."""
    n = len(df)
    if n == 0:
        return pd.DataFrame({f: pd.Series(dtype=float) for f in ALL_LATE_STATE}, index=df.index)
    if game_col is None or game_col not in df.columns:
        game_col = next((c for c in ("esports_game_id", "game_id", "match_id") if c in df.columns), None)

    soul_point_diff = np.zeros(n, dtype=float)
    soul_diff = np.zeros(n, dtype=float)
    elder_diff = np.zeros(n, dtype=float)
    baron_buff_diff = np.zeros(n, dtype=float)
    inhib_down_diff = np.zeros(n, dtype=float)

    has_types = "b_dragon_types" in df.columns and "r_dragon_types" in df.columns
    minutes_all = df["minute"].to_numpy(dtype=float)
    b_bar_all = df["b_barons"].to_numpy(dtype=float)
    r_bar_all = df["r_barons"].to_numpy(dtype=float)
    b_inh_all = df["b_inhibs"].to_numpy(dtype=float)
    r_inh_all = df["r_inhibs"].to_numpy(dtype=float)

    if has_types:
        b_ne_all = np.zeros(n, dtype=float)
        b_el_all = np.zeros(n, dtype=float)
        r_ne_all = np.zeros(n, dtype=float)
        r_el_all = np.zeros(n, dtype=float)
        for i, v in enumerate(df["b_dragon_types"]):
            if v and not pd.isna(v):
                parts = [p.strip() for p in str(v).split(",") if p.strip()]
                el = sum(1 for p in parts if p == "elder")
                b_el_all[i] = el
                b_ne_all[i] = len(parts) - el
        for i, v in enumerate(df["r_dragon_types"]):
            if v and not pd.isna(v):
                parts = [p.strip() for p in str(v).split(",") if p.strip()]
                el = sum(1 for p in parts if p == "elder")
                r_el_all[i] = el
                r_ne_all[i] = len(parts) - el
        soul_point_diff[:] = (b_ne_all == 3).astype(float) - (r_ne_all == 3).astype(float)
        soul_diff[:] = (b_ne_all >= 4).astype(float) - (r_ne_all >= 4).astype(float)
    else:
        b_drag_all = df["b_dragons"].to_numpy(dtype=float)
        r_drag_all = df["r_dragons"].to_numpy(dtype=float)

    if game_col is None:
        slices = [slice(0, n)]
    else:
        codes, _ = pd.factorize(df[game_col], sort=False)
        changes = np.flatnonzero(np.diff(codes) != 0) + 1
        boundaries = np.r_[0, changes, n]
        if len(changes) + 1 == (codes.max() + 1 if n else 0):
            slices = [slice(boundaries[i], boundaries[i + 1]) for i in range(len(boundaries) - 1)]
        else:
            slices = list(df.groupby(game_col, sort=False).indices.values())

    for sl in slices:
        m = minutes_all[sl]
        k_len = len(m)
        if not has_types:
            bd = b_drag_all[sl]
            rd = r_drag_all[sl]
            b_ne = np.zeros(k_len, dtype=float)
            r_ne = np.zeros(k_len, dtype=float)
            b_el = np.zeros(k_len, dtype=float)
            r_el = np.zeros(k_len, dtype=float)
            soul_taken = False
            for k in range(k_len):
                base_b = bd[k - 1] if k > 0 else (0.0 if m[0] > 0 else bd[0])
                base_r = rd[k - 1] if k > 0 else (0.0 if m[0] > 0 else rd[0])
                db = max(0.0, bd[k] - base_b)
                dr = max(0.0, rd[k] - base_r)
                pb_ne = b_ne[k - 1] if k > 0 else (min(4.0, bd[0]) if m[0] <= 0 else 0.0)
                pr_ne = r_ne[k - 1] if k > 0 else (min(4.0, rd[0]) if m[0] <= 0 else 0.0)
                pb_el = b_el[k - 1] if k > 0 else (max(0.0, bd[0] - 4.0) if m[0] <= 0 else 0.0)
                pr_el = r_el[k - 1] if k > 0 else (max(0.0, rd[0] - 4.0) if m[0] <= 0 else 0.0)
                if not soul_taken and pb_ne < 4.0 and pr_ne < 4.0:
                    nb_ne = min(4.0, pb_ne + db)
                    nr_ne = min(4.0, pr_ne + dr)
                    b_ne[k] = nb_ne
                    r_ne[k] = nr_ne
                    b_el[k] = pb_el + max(0.0, pb_ne + db - 4.0)
                    r_el[k] = pr_el + max(0.0, pr_ne + dr - 4.0)
                    if nb_ne >= 4.0 or nr_ne >= 4.0:
                        soul_taken = True
                else:
                    soul_taken = True
                    b_ne[k] = pb_ne
                    r_ne[k] = pr_ne
                    b_el[k] = pb_el + db
                    r_el[k] = pr_el + dr
            soul_point_diff[sl] = (b_ne == 3).astype(float) - (r_ne == 3).astype(float)
            soul_diff[sl] = (b_ne >= 4).astype(float) - (r_ne >= 4).astype(float)
        else:
            b_el = b_el_all[sl]
            r_el = r_el_all[sl]

        b_bar = b_bar_all[sl]
        r_bar = r_bar_all[sl]
        b_inh = b_inh_all[sl]
        r_inh = r_inh_all[sl]

        p_b_el = 0.0 if m[0] > 0 else b_el[0]
        p_r_el = 0.0 if m[0] > 0 else r_el[0]
        p_b_bar = 0.0 if m[0] > 0 else b_bar[0]
        p_r_bar = 0.0 if m[0] > 0 else r_bar[0]
        p_b_inh = 0.0 if m[0] > 0 else b_inh[0]
        p_r_inh = 0.0 if m[0] > 0 else r_inh[0]

        db_el = np.maximum(0.0, np.diff(b_el, prepend=p_b_el))
        dr_el = np.maximum(0.0, np.diff(r_el, prepend=p_r_el))
        db_bar = np.maximum(0.0, np.diff(b_bar, prepend=p_b_bar))
        dr_bar = np.maximum(0.0, np.diff(r_bar, prepend=p_r_bar))
        db_inh = np.maximum(0.0, np.diff(b_inh, prepend=p_b_inh))
        dr_inh = np.maximum(0.0, np.diff(r_inh, prepend=p_r_inh))

        dt = m[:, None] - m[None, :]
        tril = np.tril(np.ones((k_len, k_len), dtype=bool))
        el_win = tril & (dt >= 0.0) & (dt < 2.0)   # ~150 s (2.5 min from preceding frame, 2 frames on 1-min grid)
        bar_win = tril & (dt >= 0.0) & (dt < 3.0)  # ~180 s (3.0 min from preceding frame, 3 frames on 1-min grid)
        inh_win = tril & (dt >= 0.0) & (dt < 5.0)  # 5 min respawn (5 frames on 1-min grid)

        elder_diff[sl] = (el_win @ db_el > 0).astype(float) - (el_win @ dr_el > 0).astype(float)
        baron_buff_diff[sl] = (bar_win @ db_bar > 0).astype(float) - (bar_win @ dr_bar > 0).astype(float)
        inhib_down_diff[sl] = np.minimum(3.0, inh_win @ db_inh) - np.minimum(3.0, inh_win @ dr_inh)

    return pd.DataFrame({
        "soul_point_diff": soul_point_diff,
        "soul_diff": soul_diff,
        "elder_diff": elder_diff,
        "baron_buff_diff": baron_buff_diff,
        "inhib_down_diff": inhib_down_diff,
    }, index=df.index)


def _frame_rows(df: pd.DataFrame, domain: str, game_col: str) -> pd.DataFrame:
    late = derive_late_features(df, game_col)
    return pd.DataFrame({
        "game_id": df[game_col].astype(str), "domain": domain, "minute": df.minute.astype(float),
        "gold_diff": df.b_gold - df.r_gold, "kill_diff": df.b_kills - df.r_kills,
        "cs_diff": df.b_cs - df.r_cs, "level_diff": df.b_levels - df.r_levels,
        "tower_diff": df.b_towers - df.r_towers, "dragon_diff": df.b_dragons - df.r_dragons,
        "baron_diff": df.b_barons - df.r_barons, "inhib_diff": df.b_inhibs - df.r_inhibs,
        "soul_point_diff": late.soul_point_diff, "soul_diff": late.soul_diff,
        "elder_diff": late.elder_diff, "baron_buff_diff": late.baron_buff_diff,
        "inhib_down_diff": late.inhib_down_diff,
    })


def _read_frames(root: Path) -> pd.DataFrame:
    files = sorted(root.glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def soloq_frames(root: Path = FRAMES / "soloq") -> pd.DataFrame:
    df = _read_frames(root)
    if df.empty:
        return df
    out = _frame_rows(df, "soloq", "match_id")
    out["game_id"] = "soloq:" + out.game_id
    out["blue_win"] = df.blue_win.values
    out["date"] = pd.to_datetime(df["start_ms"], unit="ms") if "start_ms" in df else pd.NaT
    out["prior_logit"], out["domain_pro"] = np.nan, 0
    return out[out.minute >= 1].drop_duplicates(["game_id", "minute"])


def _norm(name) -> str:
    if pd.isna(name):
        return ""
    # NFKD handles accents, but ø needs explicit transliteration (LØS / LOS).
    value = unicodedata.normalize("NFKD", str(name).casefold().replace("ø", "o"))
    return "".join(ch for ch in value if ch.isalnum() and not unicodedata.combining(ch))


def _same_name(a, b):
    return bool(a and b) and (a == b or (min(len(a), len(b)) >= 3 and (a in b or b in a)))


def match_pro_index(index: pd.DataFrame, metadata: pd.DataFrame) -> dict:
    """Return identities/orientation using only the explicit pre-game allowlist.

    Some schedule entries reverse ChainCC's sides. An unordered team-pair join
    recovers identities; frame champion metadata verifies the actual sides
    separately. Ambiguous or many-to-one matches are excluded.
    """
    g = metadata[META_COLUMNS].copy()
    g["day"] = pd.to_datetime(g.date, utc=True).dt.tz_localize(None).dt.normalize()
    g["nb"], g["nr"] = g.team_name_b.map(_norm), g.team_name_r.map(_norm)
    by_game = {}
    for c in g.itertuples(index=False):
        if pd.notna(c.day) and pd.notna(c.game_number):
            by_game.setdefault((c.day, c.game_number), []).append(c)
    out = {}
    for r in index.itertuples():
        day = pd.to_datetime(r.start, utc=True).tz_localize(None).normalize()
        nb, nr = _norm(r.blue), _norm(r.red)
        for d in (day, day - pd.Timedelta(days=1), day + pd.Timedelta(days=1)):
            hit = []
            for c in by_game.get((d, r.number), []):
                direct = _same_name(nb, c.nb) and _same_name(nr, c.nr)
                reverse = _same_name(nb, c.nr) and _same_name(nr, c.nb)
                if direct != reverse:
                    hit.append({"game_id": str(c.game_id), "reversed": bool(reverse),
                                "date": c.date, "day_offset": int((d - day).days),
                                "blue": r.blue, "red": r.red, "league": r.league})
            if len(hit) == 1:
                out[str(r.esports_game_id)] = hit[0]
                break
            if hit:  # don't resolve an ambiguous day using a neighbouring day
                break
    counts = pd.Series([r["game_id"] for r in out.values()]).value_counts()
    return {k: v for k, v in out.items() if counts[v["game_id"]] == 1}


def _champ(name):
    return {"monkeyking": "wukong", "renataglasc": "renata", "nunuwillump": "nunu"}.get(_norm(name), _norm(name))


def frame_orientations(frames, drafts):
    """Resolve feed blue versus ChainCC blue from pre-game champion rosters only.

    Schedule side labels are unreliable (notably LCK Cup); they are never used
    to flip a label when actual frame champion metadata is available.
    """
    picks = [f"pick{i}_{s}" for s in ("b", "r") for i in range(1, 6)]
    champs = [f"{s}_{role}_champ" for s in ("b", "r")
              for role in ("top", "jungle", "mid", "bottom", "support")]
    if not set(picks).issubset(drafts.columns) or not set(champs).issubset(frames.columns):
        return {}
    rosters = drafts[["game_id", *picks]].set_index("game_id")
    out = {}
    for r in frames[["esports_game_id", *champs]].drop_duplicates("esports_game_id").to_dict("records"):
        out[str(r["esports_game_id"])] = [{_champ(r[c]) for c in champs if c.startswith(s + "_")} for s in ("b", "r")]
    return out, rosters


def pro_frame_outcomes(snap: Path, root: Path = FRAMES / "pro", games=None, frame_data=None) -> dict:
    """Map esports id to ChainCC id, feed-oriented outcome, date and team names."""
    if not (root / "index.csv").exists():
        return {}
    index = pd.read_csv(root / "index.csv", dtype={"esports_game_id": str})
    g = data.games(snap) if games is None else games
    identities = match_pro_index(index, g[META_COLUMNS])
    frames = _read_frames(root) if frame_data is None else frame_data
    orientations = frame_orientations(frames, g) if not frames.empty else {}
    available = set(frames.esports_game_id.astype(str)) if not frames.empty else set()
    dropped = []
    game_meta = g.set_index("game_id")
    for key, identity in identities.items():
        reverse = identity["reversed"]
        identity["index_reversed"] = reverse
        identity["orientation_source"] = "schedule"
        if orientations and key in orientations[0]:
            fb, fr = orientations[0][key]
            row = orientations[1].loc[identity["game_id"]]
            cb = {_champ(row[f"pick{i}_b"]) for i in range(1, 6)}
            cr = {_champ(row[f"pick{i}_r"]) for i in range(1, 6)}
            direct, flipped = len(fb & cb) + len(fr & cr), len(fb & cr) + len(fr & cb)
            if max(direct, flipped) < 6 or direct == flipped:
                dropped.append(key)
                continue
            reverse = flipped > direct
            identity["orientation_source"] = "draft_champions"
        elif reverse and key in available:
            dropped.append(key)  # do not trust a disputed schedule side without evidence
            continue
        identity["reversed"] = reverse
        row = game_meta.loc[identity["game_id"]]
        identity["blue"] = row.team_name_r if reverse else row.team_name_b
        identity["red"] = row.team_name_b if reverse else row.team_name_r
    for key in dropped:
        del identities[key]
    # Outcomes are looked up ONLY AFTER all identities have been fixed.
    labels = g.set_index("game_id").y.to_dict()
    return {k: {**v, "blue_win": int(1 - labels[v["game_id"]] if v["reversed"]
                                      else labels[v["game_id"]])} for k, v in identities.items()}


def pro_frames(root: Path = FRAMES / "pro", outcomes=None, elo_logit=None, frame_data=None) -> pd.DataFrame:
    df = _read_frames(root) if frame_data is None else frame_data
    if df.empty or not outcomes:
        return pd.DataFrame()
    out = _frame_rows(df, "pro_frames", "esports_game_id")
    out = out.rename(columns={"game_id": "esports_game_id"})
    meta = pd.DataFrame.from_dict(outcomes, orient="index").rename_axis("esports_game_id").reset_index()
    out = out.merge(meta, on="esports_game_id", validate="many_to_one")
    out["prior_logit"] = out.game_id.map(elo_logit or {}) * np.where(out.reversed, -1, 1)
    out["domain_pro"] = 1
    return out[out.minute >= 1].drop_duplicates(["game_id", "minute"])


def assemble(snap: Path, elo_logit=None, games=None):
    """Only frames enter v1: snapshots remain the separately reproduced v0 baseline."""
    frames = _read_frames(FRAMES / "pro")
    outcomes = pro_frame_outcomes(snap, games=games, frame_data=frames)
    parts = [pro_frames(outcomes=outcomes, elo_logit=elo_logit, frame_data=frames), soloq_frames()]
    return pd.concat([p for p in parts if not p.empty], ignore_index=True), outcomes


def split(df: pd.DataFrame, test_from=TEST_FROM, valid_from=VALID_FROM, variant="both"):
    """All pro games split by canonical game date; retrospective solo queue trains only."""
    assert variant in ("pro", "both")
    pro = df.domain_pro == 1
    date = pd.to_datetime(df.date)
    test = pro & (date >= test_from)
    valid = pro & (date >= valid_from) & (date < test_from)
    train = (pro & (date < valid_from)) | (~pro & (variant == "both"))
    masks = [m.to_numpy() for m in (train, valid, test)]
    ids = [set(df.loc[m, "game_id"]) for m in masks]
    for a, b in ((0, 1), (1, 2), (0, 2)):
        assert not ids[a] & ids[b], "a game appears in two splits"
    return tuple(masks)


def metrics(y, p):
    from sklearn.metrics import roc_auc_score
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-7, 1 - 1e-7)
    if not len(y):
        return {"n": 0, "logloss": None, "brier": None, "acc": None, "auc": None}
    return {"n": len(y), "logloss": float(-np.mean(y * np.log(p) + (1-y) * np.log1p(-p))),
            "brier": float(np.mean((p-y)**2)), "acc": float(((p >= .5) == y).mean()),
            "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None}


def buckets(minutes):
    """Right-closed five-minute buckets: 1..5, 6..10, etc., without a late-game catch-all."""
    return (np.ceil(np.asarray(minutes, dtype=float) / 5) * 5).astype(int)


def bucket_label(end):
    return f"({end - 5}, {end}]"


def reliability(y, p):
    rows = []
    for i in range(10):
        mask = (p >= i/10) & ((p < (i+1)/10) if i < 9 else (p <= 1))
        rows.append({"bin": f"{i/10:.1f}-{(i+1)/10:.1f}", "n": int(mask.sum()),
                     "pred": float(p[mask].mean()) if mask.any() else None,
                     "actual": float(y[mask].mean()) if mask.any() else None})
    return rows


def time_basis(minutes):
    """Linear interpolation between knots, with constant endpoint extrapolation."""
    m = np.clip(np.asarray(minutes, dtype=float), KNOTS[0], KNOTS[-1])
    if not np.isfinite(m).all():
        raise ValueError("Minute must be finite")
    return np.column_stack([np.interp(m, KNOTS, np.eye(len(KNOTS))[j])
                            for j in range(len(KNOTS))])


def state_values(rows, late_state=True):
    """Both frame sources observe every state field; never conceal corrupt nulls."""
    cols = _state_cols(late_state)
    scales = np.array([FEATURE_SCALES[c] for c in cols], dtype=float)
    missing_late = [c for c in cols if c not in rows.columns and c in ALL_LATE_STATE]
    if missing_late:
        rows = rows.copy()
        if {"b_dragons", "r_dragons", "b_barons", "r_barons", "b_inhibs", "r_inhibs"}.issubset(rows.columns):
            gcol = "game_id" if "game_id" in rows.columns else ("esports_game_id" if "esports_game_id" in rows.columns else None)
            derived = derive_late_features(rows, gcol)
            for c in missing_late:
                rows[c] = derived[c].to_numpy()
        else:
            for c in missing_late:
                rows[c] = 0.0
    state = rows[cols].to_numpy(dtype=float)
    if not np.isfinite(state).all():
        raise ValueError("All state fields must be finite; both frame sources provide every field")
    prior = rows.prior_logit.to_numpy(dtype=float).copy()
    missing = np.isnan(prior)
    # Solo queue has no team-rating prior. No other missingness is imputable.
    allowed = rows.domain.eq("soloq").to_numpy() if "domain" in rows else np.zeros(len(rows), dtype=bool)
    if np.any(missing & ~allowed) or np.isinf(prior).any():
        raise ValueError("Only solo queue may lack a pre-game prior")
    prior[missing] = 0.
    return np.column_stack([state / scales, prior])


def design(rows, scaling=False, late_state=True):
    """Hat basis, then basis times each scaled state feature and the prior."""
    basis, values = time_basis(rows.minute), state_values(rows, late_state=late_state)
    x = np.hstack([basis, *(basis * values[:, [j]] for j in range(values.shape[1]))])
    if scaling:
        score = rows.scaling_diff.to_numpy(dtype=float) / .1
        if not np.isfinite(score).all():
            raise ValueError("Scaling scores must be finite and computed before the game")
        x = np.column_stack([x, score, score * rows.minute.to_numpy(dtype=float) / 30.])
    return x


@dataclass
class TimeVaryingLogit:
    coef: np.ndarray
    intercept: float
    C: float
    tuning: list = field(default_factory=list)
    unconstrained_gold: list = field(default_factory=list)
    gold_bound_refit: bool = False
    scaling: bool = False
    late_state: bool | tuple[str, ...] = True

    def __post_init__(self):
        self.coef = np.asarray(self.coef, dtype=float)
        n_scale = 2 if self.scaling else 0
        n_tv = (len(self.coef) - n_scale) // len(KNOTS) - 1
        if n_tv == len(BASE_TV_FEATURES) and self.late_state is True:
            self.late_state = False
        elif isinstance(self.late_state, list):
            self.late_state = tuple(self.late_state)

    @property
    def tv_features(self) -> list[str]:
        return _tv_features(self.late_state)

    @property
    def state_scales(self) -> np.ndarray:
        return np.array([FEATURE_SCALES[c] for c in _state_cols(self.late_state)], dtype=float)

    def decision_function(self, rows):
        return self.intercept + design(rows, scaling=self.scaling, late_state=self.late_state) @ self.coef

    def save_model(self, path, metadata=None):
        payload = {"model_type": "tv-logit", "knots": KNOTS.tolist(), "features": self.tv_features,
                   "scales": self.state_scales.tolist(), "coef": self.coef.tolist(), "intercept": self.intercept,
                   "C": self.C, "tuning": self.tuning, "unconstrained_gold": self.unconstrained_gold,
                   "gold_bound_refit": self.gold_bound_refit, "scaling": self.scaling,
                   "late_state": list(self.late_state) if isinstance(self.late_state, tuple) else self.late_state,
                   "metadata": metadata or {}}
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def fit_model(train_rows, valid_rows, c_grid=C_GRID, scaling=False, late_state=True):
    """Select L2 using pro validation only; scaling is an opt-in offline experiment.

    Gold knot slopes stay nonnegative with or without the extra composition
    terms. Callers opting in supply pre-game, feed-oriented scaling_diff.
    With valid_rows=None, fit once with exactly one frozen C and score nothing.
    """
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression
    from threadpoolctl import threadpool_limits
    if valid_rows is None and len(c_grid) != 1:
        raise ValueError("A refit without validation requires exactly one frozen C")
    for rows in (train_rows, valid_rows):
        if rows is None:
            continue
        if "domain" in rows and not rows.domain.isin(["pro_frames", "soloq"]).all():
            raise ValueError("tv-logit trains and validates on frame rows only")
    x = design(train_rows, scaling=scaling, late_state=late_state)
    xv = design(valid_rows, scaling=scaling, late_state=late_state) if valid_rows is not None else None
    y = train_rows.blue_win.to_numpy()
    best, trials = None, []
    gold_slice = slice(len(KNOTS), 2 * len(KNOTS))
    with threadpool_limits(limits=4):
        for c in c_grid:
            lr = LogisticRegression(C=c, max_iter=3000).fit(x, y)
            coef, intercept = lr.coef_[0].copy(), float(lr.intercept_[0])
            original_gold = coef[gold_slice].tolist()
            refit = bool(np.any(coef[gold_slice] < 0))
            if refit:
                # Same penalized likelihood as sklearn; only gold has lower bounds.
                def objective(w):
                    z = x @ w[:-1] + w[-1]
                    residual = expit(z) - y
                    loss = (np.logaddexp(0, z) - y*z).sum() + (w[:-1] @ w[:-1]) / (2*c)
                    grad = np.r_[x.T @ residual + w[:-1]/c, residual.sum()]
                    return loss / len(y), grad / len(y)
                bounds = [(None, None)] * (x.shape[1] + 1)
                bounds[gold_slice] = [(0., None)] * len(KNOTS)
                coef[gold_slice] = np.maximum(coef[gold_slice], 0)
                opt = minimize(objective, np.r_[coef, intercept], jac=True, bounds=bounds,
                               method="L-BFGS-B", options={"maxiter": 3000, "gtol": 1e-7, "ftol": 1e-12})
                if not opt.success:
                    raise RuntimeError(f"Gold-constrained logistic fit failed: {opt.message}")
                coef, intercept = opt.x[:-1], float(opt.x[-1])
            model = TimeVaryingLogit(coef, intercept, c, unconstrained_gold=original_gold,
                                    gold_bound_refit=refit, scaling=scaling, late_state=late_state)
            if valid_rows is None:
                return model
            loss = metrics(valid_rows.blue_win.to_numpy(), expit(intercept + xv @ coef))["logloss"]
            trials.append({"C": c, "validation_logloss": loss, "iterations": int(lr.n_iter_[0]),
                           "gold_bound_refit": refit, "unconstrained_gold": original_gold})
            if best is None or loss < best[0]:
                best = loss, model
    best[1].tuning = trials
    return best[1]


def fit_lightgbm(train_rows, valid_rows, params=None):
    import lightgbm as lgb
    dtr = lgb.Dataset(train_rows[FEATURES].astype(float), train_rows.blue_win)
    dva = lgb.Dataset(valid_rows[FEATURES].astype(float), valid_rows.blue_win, reference=dtr)
    return lgb.train({**PARAMS, **(params or {})}, dtr, num_boost_round=3000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_calibration(y, raw):
    """Positive-slope Platt fit, selected only by validation log-loss; preserves monotonicity."""
    from scipy.optimize import minimize
    y = np.asarray(y)
    def loss(ab):
        z = ab[0] + ab[1] * raw
        return float(np.mean(np.logaddexp(0, z) - y * z))
    opt = minimize(loss, [0., 1.], method="L-BFGS-B", bounds=[(None, None), (0., None)])
    base = loss([0., 1.])
    use = bool(opt.success and opt.fun < base - 1e-8)
    a, b = opt.x if use else (0., 1.)
    return {"intercept": float(a), "slope": float(b), "used": use,
            "raw_validation_logloss": base, "validation_logloss": float(opt.fun) if use else base}


def predict(model, rows, calibration=None):
    cal = calibration or {"intercept": 0., "slope": 1.}
    raw = (model.decision_function(rows) if isinstance(model, TimeVaryingLogit) else
           model.predict(rows[FEATURES].astype(float), raw_score=True, num_threads=4))
    return expit(cal.get("intercept", 0.) + cal.get("slope", 1.) * raw)


def check_gold_monotonicity(model, rows, calibration=None):
    """Check knot slopes and real fixed states using features only, never outcomes."""
    gold_curve = model.coef[len(KNOTS):2*len(KNOTS)]
    assert np.all(gold_curve >= 0), "gold coefficient is negative at a knot"
    states = rows.iloc[::max(1, len(rows) // 128)].copy()
    # Include every knot, including the unobserved/clamped endpoints.
    endpoints = pd.concat([states.iloc[[0]]] * len(KNOTS), ignore_index=True)
    endpoints["minute"] = KNOTS
    states = pd.concat([states, endpoints], ignore_index=True)
    gold = np.linspace(-30000, 30000, 121)
    grid = states.loc[states.index.repeat(len(gold))].reset_index(drop=True)
    grid["gold_diff"] = np.tile(gold, len(states))
    p = predict(model, grid, calibration).reshape(len(states), len(gold))
    assert np.all(np.diff(p, axis=1) >= -1e-12), "gold monotonicity violated at a fixed state"
    negative = [{"minute": float(t), "coefficient": float(c)}
                for t, c in zip(KNOTS, model.unconstrained_gold) if c < 0]
    return {"states": len(states), "gold_grid_points": len(gold), "passed": True,
            "knots": KNOTS.tolist(), "coef_per_1000_gold": gold_curve.tolist(),
            "nonnegative_at_every_knot": True, "bound_refit": model.gold_bound_refit,
            "unconstrained_gold": model.unconstrained_gold,
            "negative_unconstrained_knots": negative,
            "explanation": (("Negative unconstrained gold knots: " + ", ".join(
                                f"minute {d['minute']:g}: {d['coefficient']:.6f}" for d in negative) + ". " +
                            "Unconstrained negative slopes can arise from correlated gold, CS, kills and objectives, "
                            "especially at sparsely observed endpoints. Refit the same penalized likelihood with gold >= 0 "
                            "before validation selection.") if model.gold_bound_refit else
                            "All unconstrained gold knot coefficients were nonnegative. Hat weights are nonnegative, "
                            "so interpolation and constant endpoint extrapolation preserve monotonicity.")}


def load_model(root=None, *, deploy=True):
    """Shared app loader; offline protocol analysis can explicitly opt out."""
    root = Path(root) if root is not None else data.ROOT / "reports" / "models"
    path = root / "ingame_wp_deploy.json"
    if not deploy or not path.exists():
        path = root / "ingame_wp.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    feats = payload.get("features")
    if feats == TV_FEATURES:
        late_state = True
    elif feats == BASE_TV_FEATURES:
        late_state = False
    elif (isinstance(feats, list) and len(feats) > len(BASE_TV_FEATURES)
          and feats[:len(BASE_STATE)] == BASE_STATE and feats[-1] == "prior_logit"
          and set(feats[len(BASE_STATE):-1]).issubset(ALL_LATE_STATE)):
        late_state = tuple(feats[len(BASE_STATE):-1])
    else:
        raise ValueError("Incompatible time-varying logistic model")
    expected_scales = [FEATURE_SCALES[c] for c in _state_cols(late_state)]
    if (payload["model_type"] != "tv-logit" or payload["knots"] != KNOTS.tolist() or
            payload["scales"] != expected_scales):
        raise ValueError("Incompatible time-varying logistic model")
    model = TimeVaryingLogit(np.asarray(payload["coef"]), payload["intercept"], payload["C"],
                            payload["tuning"], payload["unconstrained_gold"], payload["gold_bound_refit"],
                            payload.get("scaling", False), late_state=late_state)
    return model, payload["metadata"]


def gold_baseline(train_rows, test_rows):
    from sklearn.linear_model import LogisticRegression
    result, fits = np.empty(len(test_rows)), {}
    tr_b, te_b = buckets(train_rows.minute), buckets(test_rows.minute)
    for end in sorted(set(te_b)):
        tr = (tr_b == end) & train_rows.gold_diff.notna().to_numpy()
        te = te_b == end
        y = train_rows.blue_win.to_numpy()[tr]
        if len(np.unique(y)) < 2:
            # Explicit sparse-tail fallback, learned on train only (never test).
            p = float((y.sum() + 1) / (len(y) + 2))
            result[te] = p
            fits[bucket_label(end)] = {"n_train": int(tr.sum()), "constant": p}
        else:
            x = train_rows.gold_diff.to_numpy()[tr, None] / 1000
            lr = LogisticRegression(C=1e6).fit(x, y)
            result[te] = lr.predict_proba(test_rows.gold_diff.to_numpy()[te, None] / 1000)[:, 1]
            fits[bucket_label(end)] = {"n_train": int(tr.sum()), "intercept": float(lr.intercept_[0]),
                                       "coef_per_1000_gold": float(lr.coef_[0, 0])}
    return result, fits


def coefficient_curves(model):
    feats = model.tv_features
    curves = model.coef[:(1 + len(feats)) * len(KNOTS)].reshape(1 + len(feats), len(KNOTS))
    report = {"knots": KNOTS.tolist(), "units": {f: UNITS[f] for f in feats}, "intercept": model.intercept,
              "time_intercept": curves[0].tolist(),
              "features": {f: curves[i+1].tolist() for i, f in enumerate(feats)}}
    if model.scaling:
        report["scaling"] = {"unit": "0.1 blue-minus-red scaling score",
                             "main": float(model.coef[-2]), "per_30_minutes": float(model.coef[-1])}
    return report


def feature_contributions(model, rows):
    feats = model.tv_features
    curves = model.coef[:(1 + len(feats)) * len(KNOTS)].reshape(1 + len(feats), len(KNOTS))
    contributions = (time_basis(rows.minute) @ curves[1:].T) * state_values(rows, late_state=model.late_state)
    if model.scaling:
        contributions = np.column_stack([contributions, design(rows, scaling=True, late_state=model.late_state)[:, -2:] * model.coef[-2:]])
    return contributions


def importance_by_bucket(model, test_rows):
    contributions = feature_contributions(model, test_rows)
    b = buckets(test_rows.minute)
    names = model.tv_features + (["scaling_diff", "scaling_x_minute"] if model.scaling else [])
    return {bucket_label(end): {"n": int((b == end).sum()),
                                "mean_abs_contribution": dict(zip(names, map(float, np.abs(contributions[b == end]).mean(axis=0))))}
            for end in sorted(set(b))}


def interpret_importance(importance):
    rows = list(importance.items())
    first = rows[0][1]["mean_abs_contribution"]
    prior_rank = 1 + sum(v > first["prior_logit"] for v in first.values())
    text = (f"In {rows[0][0]} minutes, pre-game strength ranks {prior_rank} by mean |coefficient x value| "
            f"({first['prior_logit']:.3f} logit units). ")
    for feature, label in (("gold_diff", "Gold"), ("tower_diff", "Towers"), ("baron_diff", "Barons")):
        if feature == "gold_diff":
            crosses = [k for k, v in rows if v["mean_abs_contribution"][feature] > v["mean_abs_contribution"]["prior_logit"]]
            text += f"Gold first exceeds the prior in {crosses[0]} minutes. " if crosses else "Gold never exceeds the prior. "
        else:
            crosses = [k for k, v in rows if v["mean_abs_contribution"][feature] > v["mean_abs_contribution"]["gold_diff"]]
            text += f"{label} first exceed gold in {crosses[0]} minutes. " if crosses else f"{label} never overtake gold in these buckets. "
    for bucket, d in rows:
        top = sorted(d["mean_abs_contribution"].items(), key=lambda item: -item[1])[:3]
        text += f"{bucket}: " + ", ".join(f"{f.removesuffix('_diff')} {v:.3f}" for f, v in top) + " logit units. "
    if all(d["mean_abs_contribution"]["prior_logit"] > 0 for _, d in rows):
        text += "The prior retains some influence in every bucket. "
    return text + "These are model attributions among correlated state features, not causal effects; late buckets contain fewer surviving games."


def train(snap: Path, elo_logit=None, variant=None, *, deploy=False) -> dict:
    """Run the protocol, or deployment-only recency evidence and a frozen refit."""
    if deploy:
        from .deployment import deploy_ingame
        return deploy_ingame(snap, elo_logit=elo_logit, variant=variant)
    from .draft.value import elo_by_game
    if elo_logit is None:
        elo_logit, _ = elo_by_game(snap)
    g = data.games(snap)
    df, outcomes = assemble(snap, elo_logit, games=g)
    df = df[df.domain.isin(["pro_frames", "soloq"])].copy()
    state_values(df)  # Fail on unexpected missing fields before fitting any model.
    tr, va, te = split(df, variant="pro")
    if not all(m.any() for m in (tr, va, te)):
        raise ValueError("Need pro frames in train (<June), validation (June-July), and test (August+) splits")
    if df.loc[df.domain_pro == 1, "prior_logit"].isna().any():
        raise ValueError("Matched pro frames must all have a walk-forward prior")
    test_rows, valid_rows = df.loc[te].copy(), df.loc[va].copy()
    y = test_rows.blue_win.to_numpy()
    b = buckets(test_rows.minute)
    model_dir = data.ROOT / "reports" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports = data.ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    available = {p.stem for p in (FRAMES / "pro").glob("*.parquet")}
    matched = available & outcomes.keys()
    idx = pd.read_csv(FRAMES / "pro" / "index.csv", dtype={"esports_game_id": str})
    matching = {"available_games": len(available), "matched_games": len(matched),
                "match_rate": len(matched)/len(available), "index_games": len(idx),
                "matched_index_games": len(outcomes), "index_match_rate": len(outcomes)/len(idx),
                "reversed_sides": sum(outcomes[k]["reversed"] for k in matched),
                "schedule_side_disagreements": sum(outcomes[k]["index_reversed"] != outcomes[k]["reversed"] for k in matched),
                "champion_verified_sides": sum(outcomes[k]["orientation_source"] == "draft_champions" for k in matched),
                "adjacent_day": sum(outcomes[k]["day_offset"] != 0 for k in matched),
                "unmatched_available_ids": sorted(available - matched),
                "unmatched_index": idx[~idx.esports_game_id.isin(outcomes)].to_dict("records"),
                "keys": META_COLUMNS, "orientation_keys": "pre-game draft and frame champion identities",
                "note": "Identity and frame orientation fixed before outcome lookup; verified reversed frames flip both outcome and prior."}
    print(f"Pro outcome match: {len(matched)}/{len(available)} ({matching['match_rate']:.1%}); "
          f"{matching['reversed_sides']} reversed-side entries", flush=True)
    result = {"schema_version": 2, "snapshot": snap.name, "features": TV_FEATURES, "default_model": "tv-logit",
              "matching": matching, "solo_queue_caveat": SOLOQ_CAVEAT,
              "evaluation": "Frame-weighted metrics on held-out pro games only. Minutes are collector samples of in-game time; "
                            "rows within a game are correlated. No test data selects iterations, calibration or default variant.",
              "split_dates": {"valid_from": VALID_FROM, "test_from": TEST_FROM},
              "model_params": {"knots": KNOTS.tolist(), "C_grid": C_GRID, "penalty": "L2",
                               "gold_lower_bound": 0, "lightgbm_comparison": PARAMS},
              "prior_method": "elo_by_game: walk-forward pre-game blue logits, oriented to verified frame blue. "
                              "Earlier completed held-out games may update ratings for later games; the current game's result never enters its prior.",
              "attribution_method": "Exact logit contribution = interpolated coefficient(minute) x scaled feature value. "
                                    "Report test-bucket means of absolute contributions, excluding time intercept and bias. "
                                    "Coefficients are conditional associations among correlated features, not causal effects.",
              "missing_values": {"state": "Both pro and solo-queue frames supply all state fields; "
                                           "no missing state values are imputed. Unexpected missing or infinite values raise an error. "
                                           "Snapshots lack levels and objectives and are excluded from tv-logit.",
                                 "prior": "Solo queue has no team-rating prior; only that source's missing prior is set to 0 (neutral). "
                                          "All pro priors must be present.",
                                 "missing_state_counts": {d: df.loc[df.domain == d, STATE].isna().sum().astype(int).to_dict()
                                                          for d in sorted(df.domain.unique())}},
              "training_sources": "V1 uses per-minute frames only; historical ChainCC snapshots fit the separate v0 baseline.",
              "sources": {k: int(v) for k, v in df.domain.value_counts().items()}, "variants": {}}
    models, predictions, light_predictions, gold_predictions = {}, {}, {}, {}
    prior = expit(test_rows.prior_logit.to_numpy())
    def evaluation(p):
        return {"test": metrics(y, p),
                "by_minute": {bucket_label(end): metrics(y[b == end], p[b == end]) for end in sorted(set(b))}}
    for name in ("pro", "both"):
        print(f"Training {name}...", flush=True)
        masks = split(df, variant=name)
        train_rows = df.loc[masks[0]]
        model = fit_model(train_rows, valid_rows)
        monotonicity = check_gold_monotonicity(model, valid_rows)
        p = predict(model, test_rows)
        importance = importance_by_bucket(model, test_rows)
        print(f"  tv-logit C={model.C}: validation {metrics(valid_rows.blue_win, predict(model, valid_rows))['logloss']:.4f}", flush=True)
        comparison = fit_lightgbm(train_rows, valid_rows)
        light_p = predict(comparison, test_rows)
        gold, gold_fits = gold_baseline(train_rows, test_rows)
        light_predictions[name], gold_predictions[name] = light_p, gold
        tv_report = {**evaluation(p), "C": model.C, "C_grid_results": model.tuning,
                     "validation": metrics(valid_rows.blue_win, predict(model, valid_rows)),
                     "gold_monotonicity": monotonicity, "coefficient_curves": coefficient_curves(model),
                     "training_knot_support": {str(int(t)): int(n) for t, n in
                                               zip(KNOTS, (time_basis(train_rows.minute) > 0).sum(axis=0))},
                     "calibration": reliability(y, p), "importance_by_minute": importance,
                     "importance_interpretation": interpret_importance(importance)}
        v = {"rows": dict(zip(("train", "valid", "test"), [int(m.sum()) for m in masks])),
             "games": {k: int(df.loc[m, "game_id"].nunique()) for k, m in zip(("train", "valid", "test"), masks)},
             "split_game_ids": {k: sorted(set(df.loc[m, "game_id"])) for k, m in zip(("train", "valid", "test"), masks)},
             **tv_report,
             "models": {"tv_logit": tv_report,
                        "lightgbm": {**evaluation(light_p), "best_iteration": comparison.best_iteration,
                                     "validation": metrics(valid_rows.blue_win, predict(comparison, valid_rows)),
                                     "calibration_method": "Raw probabilities, matching the frames-only diagnostic comparison."}},
             "baselines": {"prior": evaluation(prior), "gold_only": {**evaluation(gold), "fits": gold_fits}}}
        result["variants"][name], models[name], predictions[name] = v, model, p
        model.save_model(model_dir / f"ingame_wp_{name}.json", {"variant": name, "snapshot": snap.name})
        print(f"  LightGBM validation {v['models']['lightgbm']['validation']['logloss']:.4f}, test {v['models']['lightgbm']['test']['logloss']:.4f}", flush=True)
    winner = min(result["variants"], key=lambda n: result["variants"][n]["validation"]["logloss"])
    selected = variant or winner
    test_winner = min(result["variants"], key=lambda n: result["variants"][n]["test"]["logloss"])
    result.update({"validation_winner": winner, "default_variant": selected, "test_winner": test_winner,
                   "validation_test_disagree": winner != test_winner,
                   "selection_reason": "explicit --variant" if variant else "lowest tv-logit pro validation log-loss",
                   "selection_interpretation": (f"Validation prefers {winner}; test prefers {test_winner}. "
                                                f"{'Validation and test disagree. ' if winner != test_winner else ''}"
                                                "Test results do not change the validation-selected default. "
                                                + (f"An explicit --variant override serves {selected}." if variant else "")),
                   "serving_file": "reports/models/ingame_wp.json"})
    models[selected].save_model(model_dir / "ingame_wp.json", {"variant": selected, "snapshot": snap.name})
    result["baseline_method"] = ("Gold-only unregularized logistic regression per five-minute bucket, fitted on each variant's training frames only "
                                 "(gold in thousands); single-class/empty training tails use a Laplace-smoothed train rate. "
                                 "Prior-only uses sigmoid(prior_logit) with no test calibration.")
    print("Reproducing snapshot-only v0 (original historical split)...", flush=True)
    snapshots = pro_snapshots(snap, elo_logit, games=g)
    old_masks = split(snapshots, test_from="2026-01-01", valid_from="2025-07-01", variant="pro")
    old_model = fit_lightgbm(snapshots.loc[old_masks[0]], snapshots.loc[old_masks[1]],
                          params={"monotone_constraints_method": "advanced"})
    old_model.save_model(str(model_dir / "ingame_wp_v0.lgb"))
    old_rows = test_rows.copy()
    old_rows[["level_diff", "tower_diff", "dragon_diff", "baron_diff", "inhib_diff", *ALL_LATE_STATE]] = np.nan
    old_p = predict(old_model, old_rows)
    for v in result["variants"].values():
        v["baselines"]["v0"] = evaluation(old_p)
    result["baselines"] = result["variants"][selected]["baselines"]
    at_minute = {}
    for minute in (10, 15):
        mask = test_rows.minute.to_numpy() == minute
        at_minute[str(minute)] = {"pro": metrics(y[mask], predictions["pro"][mask]),
                                  "both": metrics(y[mask], predictions["both"][mask]),
                                  "prior": metrics(y[mask], prior[mask]),
                                  "lightgbm_pro": metrics(y[mask], light_predictions["pro"][mask]),
                                  "lightgbm_both": metrics(y[mask], light_predictions["both"][mask]),
                                  "gold_only_pro": metrics(y[mask], gold_predictions["pro"][mask]),
                                  "gold_only_both": metrics(y[mask], gold_predictions["both"][mask]),
                                  "v0": metrics(y[mask], old_p[mask])}
    result["at_minute"] = at_minute
    result["v0"] = {"description": "Reproduced snapshot-only v0: train before July 2025, validate July-Dec 2025; "
                                    "no 2026 games fitted. All-bucket comparison extrapolates a model trained only at 10/15 minutes; "
                                    "the supported exact-minute comparison is also reported. Unobserved levels/objectives remain NaN for this tree baseline.",
                     "rows": dict(zip(("train", "valid", "test"), [int(m.sum()) for m in old_masks])),
                     "best_iteration": old_model.best_iteration}
    selected_result = result["variants"][selected]
    # Keep the existing dashboard/ops report keys usable.
    for key in ("rows", "by_minute", "calibration", "importance_by_minute", "importance_interpretation", "coefficient_curves", "C", "gold_monotonicity"):
        result[key] = selected_result[key]
    games_out = []
    trajectory = test_rows.assign(p_blue=predictions[selected], p_pro=predictions["pro"], p_both=predictions["both"])
    for gid, group in trajectory.groupby("game_id", sort=True):
        group = group.sort_values("minute")
        r = group.iloc[0]
        games_out.append({"game_id": gid, "esports_game_id": r.esports_game_id,
                          "date": r.date.isoformat(), "blue": r.blue, "red": r.red, "league": r.league,
                          "blue_win": int(r.blue_win), "winner": r.blue if r.blue_win else r.red,
                          "frames": group[["minute", "p_blue", "p_pro", "p_both"]].to_dict("records")})
    curves = {"snapshot": snap.name, "model": "tv-logit", "variant": selected, "split": "pro test from 2026-08-01", "games": games_out}
    (reports / f"ingame_curves_{snap.name}.json").write_text(json.dumps(curves, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (reports / f"ingame_{snap.name}.json").write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")
    print(f"Selected {selected} ({result['selection_reason']}); wrote report, curves and models", flush=True)
    return result
