import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import continual_adaptation_stream as stream


def test_acs_cycles_default_builds_year_state_grid():
    cycles = stream.acs_cycles_default(years=(2018, 2019), states=("CA", "TX"))

    assert cycles == [
        stream.ACSCycleSpec(0, 2018, "CA"),
        stream.ACSCycleSpec(1, 2018, "TX"),
        stream.ACSCycleSpec(2, 2019, "CA"),
        stream.ACSCycleSpec(3, 2019, "TX"),
    ]


def test_try_import_folktables_reports_install_hint(monkeypatch):
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "folktables":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)

    with pytest.raises(RuntimeError, match="Install folktables"):
        stream._try_import_folktables()


def test_measure_drift_uses_l1_label_distribution_distance():
    drift = stream.measure_drift(
        [
            {"labels": [0, 0, 1, 1]},
            {"labels": [0, 1, 1, 1]},
            {"labels": [2, 2, 2, 2]},
        ]
    )

    assert drift == pytest.approx([0.0, 0.5, 2.0])


def test_run_acs_stream_emits_jsonl_with_monkeypatched_dependencies(
    monkeypatch,
    tmp_path,
):
    class FakeSource:
        def __init__(self, survey_year, horizon, survey):
            self.survey_year = survey_year
            self.horizon = horizon
            self.survey = survey

        def get_data(self, states, download):
            assert states == ["CA"]
            assert download is True
            return {"fake": True}

    class FakeIncome:
        @staticmethod
        def df_to_numpy(data):
            assert data == {"fake": True}
            features = np.arange(20).reshape(10, 2)
            labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
            return features, labels, None

    class FakeClassifier:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, x_train, y_train):
            self.n_seen = len(y_train)
            return self

        def predict_proba(self, x_val):
            probs = np.zeros((len(x_val), 2))
            probs[:, 0] = [0.9, 0.2, 0.8]
            probs[:, 1] = 1 - probs[:, 0]
            return probs

    class FakeXGBModule:
        XGBClassifier = FakeClassifier

    def fake_split(features, labels, train_size, random_state):
        assert train_size == 0.7
        assert random_state == 42
        return features[:7], features[7:], labels[:7], labels[7:]

    monkeypatch.setattr(stream, "_try_import_folktables", lambda: (FakeSource, FakeIncome))
    monkeypatch.setitem(sys.modules, "xgboost", FakeXGBModule())
    monkeypatch.setattr(
        "sklearn.model_selection.train_test_split",
        fake_split,
    )

    output = tmp_path / "acs.jsonl"
    stream.run_acs_stream(
        [stream.ACSCycleSpec(cycle_id=5, year=2018, state="CA")],
        str(output),
        theta=0.60,
        train_frac=0.7,
        seed=42,
    )

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 1
    record = records[0]
    assert record["cycle_id"] == 5
    assert record["benchmark"] == "acs_income"
    assert record["year"] == 2018
    assert record["state"] == "CA"
    assert record["predictions"] == [0, 1, 0]
    assert record["labels"] == [1, 0, 1]
    assert record["full_acc"] == 0.0
    assert record["full_decision"] == "hold"
    assert record["n_train"] == 7
    assert record["n_val"] == 3
