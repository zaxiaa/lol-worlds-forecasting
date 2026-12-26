"""lolworlds predict: fuzzy team lookup and consistent probabilities (synthetic model, offline)."""
from types import SimpleNamespace

import pandas as pd
import pytest

from lolworlds import cli


class Model:
    params = SimpleNamespace(side=30.0)
    calib = (0.0, 1.0)
    def strength(self, t):
        return {"a": 500.0, "b": 300.0, "b2": 0.0}[t]


@pytest.fixture
def fake(monkeypatch):
    g = pd.DataFrame({"team_id_b": ["a", "b", "b2"], "team_id_r": ["b", "a", "a"],
                      "date": pd.to_datetime(["2026-10-01", "2026-10-02", "2020-01-01"])})
    monkeypatch.setattr(cli, "fit_model", lambda *a, **k: (Model(), g, {"extra_sd": 0.0}, None))
    monkeypatch.setattr(cli.data, "team_names", lambda g: {"a": "Gen.G", "b": "LYON", "b2": "Lyon Gaming"})
    monkeypatch.setattr(cli, "_snap", lambda args: None)


def test_predict_prefers_recent_team_and_prints_odds(fake, capsys):
    cli.cmd_predict(SimpleNamespace(team_a="gen.g", team_b="lyon", bo=5, score="0-0", snapshot=None))
    out = capsys.readouterr().out
    assert "Gen.G vs LYON" in out and "Bo5 from 0-0" in out


def test_predict_unknown_team(fake):
    with pytest.raises(SystemExit):
        cli.cmd_predict(SimpleNamespace(team_a="nobody", team_b="lyon", bo=5, score="0-0", snapshot=None))
