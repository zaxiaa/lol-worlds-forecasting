"""Deployment serving preference, frozen fits, and protocol isolation."""
import json
import pickle
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from lolworlds import cli, data, deployment, ingame, live
from lolworlds.draft import predict as pick, train as draft_train, value
from lolworlds.draft.engine import DraftEngine, LiveGame
from lolworlds.draft.features import FEATURES, FeatureStore


@pytest.fixture
def work_dir():
    base = Path(__file__).resolve().parents[1] / ".tmp-test"
    base.mkdir(exist_ok=True)
    path = base / f"deploy-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == base.resolve()
        shutil.rmtree(path)


def test_game_bootstrap_keeps_steps_together_and_uses_paired_differences():
    b = np.array([[0.], [0.], [0.], [1.]])
    a = b + .2
    result = deployment.paired_metrics(["a", "a", "a", "b"], b, a, ["score"], draws=1000)
    v = result["metrics"]["score"]
    assert result["games"] == 2
    assert v["before"] == .25  # step weighted, not a mean of game means
    np.testing.assert_allclose(v["delta_ci"], [.2, .2])
    assert v["before_ci"] == [0., 1.]  # whole games, not four independent steps


def test_recency_boundary_and_harm_gate():
    deployment.pretest(pd.DataFrame({"date": pd.to_datetime(["2026-07-31 23:59:59"])}))
    with pytest.raises(ValueError, match="strictly before"):
        deployment.pretest(pd.DataFrame({"date": pd.to_datetime(["2026-08-01"])}))
    assert deployment.no_clear_harm({"metrics": {"logloss": {"delta_ci": [-.01, .02]}}})
    assert not deployment.no_clear_harm({"metrics": {"logloss": {"delta_ci": [.001, .02]}}})
    assert not deployment.no_clear_harm({"metrics": {"logloss": {"delta_ci": [-.01, .02]},
                                                    "top5": {"delta_ci": [-.03, -.001]}}})


def test_ingame_apps_prefer_deploy_and_fall_back(work_dir, monkeypatch):
    root = work_dir / "reports/models"
    root.mkdir(parents=True)
    coef = np.zeros(len(ingame.KNOTS) * (len(ingame.TV_FEATURES) + 1))
    ingame.TimeVaryingLogit(coef, -.5, .003).save_model(root / "ingame_wp.json", {"variant": "pro"})
    ingame.TimeVaryingLogit(coef, .5, .003).save_model(root / "ingame_wp_deploy.json", {"variant": "both"})
    monkeypatch.setattr(data, "ROOT", work_dir)
    assert ingame.load_model()[0].intercept == .5  # draft and live apps use this shared loader
    assert ingame.load_model()[1]["variant"] == "both"
    assert ingame.load_model(deploy=False)[0].intercept == -.5
    (root / "ingame_wp_deploy.json").unlink()
    assert ingame.load_model()[0].intercept == -.5
    context = work_dir / "data/models"
    context.mkdir(parents=True)
    (context / "draft_context.json").write_text('{"source": "protocol"}')
    (context / "draft_context_deploy.json").write_text('{"source": "deploy"}')
    assert live.load_context()["source"] == "deploy"
    (context / "draft_context_deploy.json").unlink()
    assert live.load_context()["source"] == "protocol"


def test_draft_app_prefers_each_deploy_artifact_and_falls_back(work_dir):
    import lightgbm as lgb
    # Reuse the saved booster, but exercise the actual DraftEngine loading path.
    src = pick.MODELS
    for name in ("draft_pick.lgb", "draft_pick.json", "draft_value.pkl"):
        shutil.copyfile(src / name, work_dir / name)
    champs = [f"C{i}" for i in range(10)]
    with open(work_dir / "draft_store.pkl", "wb") as f:
        pickle.dump(FeatureStore(champs), f)
    (work_dir / "draft_context.json").write_text('{"source": "protocol"}')
    with open(work_dir / "draft_store_deploy.pkl", "wb") as f:
        pickle.dump(FeatureStore(champs + ["DeployChampion"]), f)
    (work_dir / "draft_context_deploy.json").write_text('{"source": "deploy"}')
    (work_dir / "draft_pick_deploy.json").write_text('{"temperature": 1.7}')
    # A different iteration count distinguishes which booster actually loaded.
    lgb.Booster(model_file=str(src / "draft_pick.lgb")).save_model(
        str(work_dir / "draft_pick_deploy.lgb"), num_iteration=1)
    dv = value.DraftValue(np.zeros(10), 7., np.zeros(10), np.ones(10))
    with open(work_dir / "draft_value_deploy.pkl", "wb") as f:
        pickle.dump(dv, f)
    e = DraftEngine(work_dir)
    assert e.model.current_iteration() == 1 and e.T == 1.7
    assert e.ctx["source"] == "deploy" and "DeployChampion" in e.champions
    assert e.value.intercept == 7.
    (work_dir / "draft_pick_deploy.lgb").unlink()
    (work_dir / "draft_value_deploy.pkl").unlink()
    e = DraftEngine(work_dir)
    assert e.model.current_iteration() > 1 and e.T == 1.
    assert e.ctx["source"] == "protocol" and "DeployChampion" not in e.champions
    assert e.value.intercept != 7.


def test_ingame_deploy_flag_preserves_protocol_and_never_scores_test(work_dir, monkeypatch):
    source = data.ROOT
    model_dir = work_dir / "reports/models"
    model_dir.mkdir(parents=True)
    shutil.copyfile(source / "reports/models/ingame_wp.json", model_dir / "ingame_wp.json")
    protocol_report = work_dir / "reports/ingame_2026-10-30.json"
    protocol_report.write_bytes(b'{"held_out": "keep these exact bytes"}\n')
    dates = ["2025-01-01", "2026-04-01", "2026-06-01", "2026-07-31", "2026-08-01", "2026-10-20"]
    rows = []
    for i, date in enumerate(dates):
        for y in (0, 1):
            rows.append({**dict.fromkeys(ingame.STATE, 0.), "game_id": f"{i}-{y}",
                         "date": pd.Timestamp(date), "minute": 10., "domain": "pro_frames",
                         "domain_pro": 1, "prior_logit": 0., "blue_win": y})
    # Future solo queue cannot enter either recency fit, even with variant both.
    rows.append({**rows[-1], "game_id": "soloq:future", "domain": "soloq", "domain_pro": 0})
    df = pd.DataFrame(rows)
    monkeypatch.setattr(data, "ROOT", work_dir)
    monkeypatch.setattr(data, "games", lambda snap: None)
    monkeypatch.setattr(ingame, "assemble", lambda *a, **k: (df, {}))
    original = deployment.protocol_hashes()
    fitted_dates = []
    real_fit = ingame.fit_model

    def fit(train_rows, valid_rows, **kwargs):
        assert valid_rows is None and kwargs["c_grid"] == (.003,)
        fitted_dates.append(train_rows.date.max())
        return real_fit(train_rows, valid_rows, **kwargs)

    monkeypatch.setattr(ingame, "fit_model", fit)
    # The deployment path must not invoke any evaluation/selection helper.
    monkeypatch.setattr(ingame, "metrics", lambda *a: pytest.fail("No protocol or test scoring in --deploy"))
    result = ingame.train(Path("2026-10-30"), {}, deploy=True)
    assert result["refit"] and result["held_out_numbers_unchanged"]
    assert fitted_dates == [pd.Timestamp("2025-01-01"), pd.Timestamp("2026-04-01"), pd.Timestamp("2026-10-20")]
    assert deployment.protocol_hashes() == original
    assert protocol_report.read_bytes() == b'{"held_out": "keep these exact bytes"}\n'
    assert (model_dir / "ingame_wp_deploy.json").exists()
    assert ingame.load_model()[0].tuning == []  # no C search


def test_draft_deploy_flag_preserves_protocol_with_one_replay(work_dir, monkeypatch):
    source = pick.MODELS
    models = work_dir / "data/models"
    models.mkdir(parents=True)
    (work_dir / "reports").mkdir()
    for name in ("draft_pick.lgb", "draft_pick.json"):
        shutil.copyfile(source / name, models / name)
    protocol_report = work_dir / "reports/draft_models_2026-10-30.json"
    protocol_report.write_bytes(b'{"held_out": "unchanged"}\n')
    monkeypatch.setattr(data, "ROOT", work_dir)
    monkeypatch.setattr(pick, "MODELS", models)
    champs = [f"C{i}" for i in range(10)]
    drafts = [SimpleNamespace(game_id=str(i), date=pd.Timestamp(d), y_first=y)
              for i, (d, y) in enumerate((d, y) for d in
                  ["2025-01-01", "2026-04-01", "2026-05-01", "2026-07-31", "2026-08-01", "2026-10-20"]
                  for y in (0, 1))]
    monkeypatch.setattr(pick, "load_drafts", lambda snap: (drafts, champs))
    monkeypatch.setattr(value, "elo_by_game", lambda snap: ({}, None))
    monkeypatch.setattr(value, "value_row", lambda g, s, e:
                        [g.game_id, g.date, "LCK", *np.zeros(8), 0., 1., g.y_first])
    context = {"names": {"a": "A", "b": "B"}, "lineups": {"a": {}, "b": {}},
               "strength": {}, "side": 0.}
    monkeypatch.setattr(draft_train, "live_context", lambda *a: context)
    calls = []

    def dataset(games, champions, *, on_game):
        calls.append(1)
        store = FeatureStore(champions)
        store.seen[:] = True
        for g in games:
            on_game(g, store)
        meta = pd.DataFrame({"group": np.arange(len(games)), "date": [g.date for g in games],
                             "game_id": [g.game_id for g in games], "kind": "pick", "n_cand": 10})
        # Include a ban so the separate ban evidence table is nonempty.
        meta.loc[meta.group % 2 == 1, "kind"] = "ban"
        return (np.zeros((len(games) * 10, len(FEATURES))), np.tile([1, *([0] * 9)], len(games)),
                np.repeat(meta.group.to_numpy(), 10), meta, store)

    monkeypatch.setattr(pick, "build_dataset", dataset)
    original = deployment.protocol_hashes()
    result, _ = draft_train.train_all(Path("2026-10-30"), deploy=True)
    assert calls == [1] and result["pick"]["refit"] and result["value"]["refit"]
    assert deployment.protocol_hashes() == original
    assert protocol_report.read_bytes() == b'{"held_out": "unchanged"}\n'
    e = DraftEngine(models)
    p = e._dist([e._state(LiveGame("a", "b", "a", {}), [])], True)[0]
    assert np.isfinite(p).all() and np.isclose(p.sum(), 1)


def test_cli_deploy_flags_dispatch_without_protocol_training(monkeypatch):
    import sys
    calls = []
    monkeypatch.setattr(cli, "cmd_draft_train", lambda args: calls.append(("draft", args.deploy)))
    monkeypatch.setattr(cli, "cmd_ingame_train", lambda args: calls.append(("ingame", args.deploy)))
    for command in ("draft-train", "ingame-train"):
        monkeypatch.setattr(sys, "argv", ["lolworlds", command, "--deploy"])
        cli.main()
    assert calls == [("draft", True), ("ingame", True)]


def test_offline_regional_analysis_explicitly_loads_protocol(monkeypatch):
    from lolworlds import region_styles
    coef = np.zeros(len(ingame.KNOTS) * (len(ingame.TV_FEATURES) + 1))
    calls = []

    def load(*, deploy):
        calls.append(deploy)
        return ingame.TimeVaryingLogit(coef, 0., .003), {}

    monkeypatch.setattr(ingame, "load_model", load)
    rows = pd.DataFrame([{**dict.fromkeys(ingame.TV_FEATURES, 0.), "minute": 10., "game_id": "a"}])
    assert region_styles.prepare_frames(rows).p_blue.iloc[0] == .5
    assert calls == [False]
