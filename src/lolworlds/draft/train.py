"""Train the pick model and the value model, then save the live context."""
from __future__ import annotations

import json

from .. import data
from .predict import MODELS, load_drafts, train as train_pick
from .value import elo_by_game, train_value, value_frame, value_row


def train_all(snap, *, deploy=False, strategy_cache=False):
    cached = None
    if strategy_cache:
        from .strategy import training_cache
        cached = training_cache(snap)
    if deploy:
        from ..deployment import deploy_draft
        return deploy_draft(snap) if cached is None else deploy_draft(snap, dataset=cached)
    drafts, champs = load_drafts(snap)
    elo_logits, elo = elo_by_game(snap)
    rows = []

    def collect_value(g, store):
        row = value_row(g, store, elo_logits)
        if row is not None:
            rows.append(row)

    kwargs = {} if cached is None else {"dataset": cached["pick"]}
    pick_res, imp, _, _ = train_pick(snap, drafts=drafts, champs=champs, on_game=collect_value, **kwargs)
    value_res, _ = train_value(snap, drafts, champs, dataset=value_frame(rows) if cached is None else cached["value"])

    ctx = live_context(snap, drafts, elo)
    (MODELS / "draft_context.json").write_text(json.dumps(ctx, ensure_ascii=False), encoding="utf-8")

    report = {"pick": {k: (v.round(4).to_dict(orient="index") if hasattr(v, "to_dict") else v)
                       for k, v in pick_res.items()},
              "pick_importance": (imp / imp.sum()).round(4).to_dict(),
              "value": value_res}
    out = data.ROOT / "reports" / f"draft_models_{snap.name}.json"
    out.write_text(json.dumps(report, indent=1, default=float))
    return report, out


def live_context(snap, drafts, elo):
    bt = json.loads((data.ROOT / "reports" / f"backtest_{snap.name}.json").read_text())
    names = data.team_names(data.games(snap))
    lineups, last_seen = {}, {}
    for g in drafts:  # chronological: later games overwrite
        for tid in (g.first, g.second):
            if g.players.get(tid):
                lineups[tid] = g.players[tid]
                last_seen[tid] = str(g.date.date())
    recent = [{"date": str(g.date), "first": g.first, "second": g.second, "blue": g.blue,
               "game_in_series": g.game_in_series, "series": list(g.series_key),
               "actions": [c for _, _, c in g.actions], "y_first": g.y_first}
              for g in drafts if g.league == "WLDs" and g.date.year == drafts[-1].date.year]
    ctx = {"snapshot": snap.name, "names": names, "lineups": lineups, "last_seen": last_seen,
           "strength": {t: elo.strength(t) for t in elo.team},
           "side": bt["params"]["side"], "recent_worlds": recent}
    return ctx
