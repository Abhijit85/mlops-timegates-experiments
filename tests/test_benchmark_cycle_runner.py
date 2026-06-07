import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import benchmark_cycle_runner as runner


class FakeDataset:
    def __init__(self, labels, text=None):
        self._labels = list(labels)
        self._text = list(text or [f"row-{i}" for i in range(len(labels))])

    def __len__(self):
        return len(self._labels)

    def __getitem__(self, key):
        if key == "label":
            return self._labels
        if key == "text":
            return self._text
        raise KeyError(key)

    def select(self, indices):
        return FakeDataset(
            [self._labels[i] for i in indices],
            [self._text[i] for i in indices],
        )


def test_imbalance_subset_downsamples_minority_ratio():
    dataset = FakeDataset([0] * 90 + [1] * 90)
    subset = runner.imbalance_subset(
        dataset,
        target_ratio=0.10,
        minority_class=1,
        seed=3,
    )
    labels = np.asarray(subset["label"])

    assert len(labels) == 100
    assert int((labels == 1).sum()) == 10
    assert int((labels == 0).sum()) == 90


def test_imbalance_subset_rejects_invalid_ratio():
    with pytest.raises(ValueError, match="target_ratio"):
        runner.imbalance_subset(FakeDataset([0, 1]), target_ratio=1.0)


def test_subsample_for_cycle_uses_label_and_train_fractions():
    dataset = FakeDataset(range(100))
    cfg = runner.CycleConfig(
        cycle_id=2,
        tau_label=0.50,
        tau_train=0.25,
        theta=0.9,
        seed=4,
        benchmark="agnews",
    )

    subset = runner._subsample_for_cycle(dataset, cfg)

    assert len(subset) == 12


def test_subsample_for_cycle_is_reproducible():
    dataset = FakeDataset(range(50))
    cfg = runner.CycleConfig(1, 0.4, 0.5, 0.9, 7, "agnews")

    first = runner._subsample_for_cycle(dataset, cfg)["label"]
    second = runner._subsample_for_cycle(dataset, cfg)["label"]

    assert first == second


def test_subsample_for_cycle_rejects_bad_tau_values():
    dataset = FakeDataset(range(10))
    with pytest.raises(ValueError, match="tau_label"):
        runner._subsample_for_cycle(dataset, runner.CycleConfig(1, 0.0, 0.5, 0.9, 1, "agnews"))
    with pytest.raises(ValueError, match="tau_train"):
        runner._subsample_for_cycle(dataset, runner.CycleConfig(1, 0.5, 0.0, 0.9, 1, "agnews"))


def test_default_grid_matches_three_by_three_seed_grid():
    grid = runner.default_grid("agnews", theta=0.90, n_seeds=2)

    assert len(grid) == 18
    assert grid[0] == runner.CycleConfig(0, 0.25, 0.25, 0.90, 0, "agnews")
    assert grid[-1] == runner.CycleConfig(17, 1.00, 1.00, 0.90, 1, "agnews")


def test_custom_grid_builds_fine_tau_sweep():
    grid = runner.custom_grid(
        "tweeteval_hate",
        theta=0.62,
        tau_labels=(0.05, 0.10, 1.00),
        tau_trains=(0.10, 0.50),
        n_seeds=2,
    )

    assert len(grid) == 12
    assert grid[0] == runner.CycleConfig(0, 0.05, 0.10, 0.62, 0, "tweeteval_hate")
    assert grid[-1] == runner.CycleConfig(11, 1.00, 0.50, 0.62, 1, "tweeteval_hate")


def test_shard_configs_round_robins_grid():
    grid = runner.default_grid("agnews", theta=0.90, n_seeds=1)
    shard0 = runner.shard_configs(grid, shard_index=0, num_shards=3)
    shard1 = runner.shard_configs(grid, shard_index=1, num_shards=3)
    shard2 = runner.shard_configs(grid, shard_index=2, num_shards=3)

    assert [cfg.cycle_id for cfg in shard0] == [0, 3, 6]
    assert [cfg.cycle_id for cfg in shard1] == [1, 4, 7]
    assert [cfg.cycle_id for cfg in shard2] == [2, 5, 8]


def test_load_for_benchmark_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown benchmark"):
        runner._load_for_benchmark("unknown")


def test_run_cycles_emits_jsonl_records(monkeypatch, tmp_path):
    train = FakeDataset([0, 1, 0, 1, 0, 1, 0, 1])
    validation = FakeDataset([0, 1, 1, 1])

    def fake_load(name):
        assert name == "agnews"
        return train, validation

    def fake_train_and_predict(train_ds, val_ds, cfg):
        assert len(train_ds) == 2
        assert cfg.cycle_id == 3
        return np.array([0, 1, 0, 1]), np.array(
            [
                [0.9, 0.1],
                [0.1, 0.9],
                [0.7, 0.3],
                [0.2, 0.8],
            ]
        )

    monkeypatch.setattr(runner, "_load_for_benchmark", fake_load)
    output = tmp_path / "cycles.jsonl"
    cfg = runner.CycleConfig(3, 0.5, 0.5, 0.75, 11, "agnews")

    runner.run_cycles([cfg], str(output), train_and_predict=fake_train_and_predict)

    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["cycle_id"] == 3
    assert records[0]["predictions"] == [0, 1, 0, 1]
    assert records[0]["labels"] == [0, 1, 1, 1]
    assert records[0]["full_acc"] == 0.75
    assert records[0]["full_decision"] == "promote"
    assert records[0]["probs"][0] == [0.9, 0.1]
