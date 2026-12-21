from dataclasses import FrozenInstanceError

import pytest

from recommender.training.experiment_config import ExperimentConfig


def test_experiment_config_uses_baseline_defaults():
    config = ExperimentConfig()

    assert config.name == "baseline"
    assert config.architecture == "transformer"
    assert config.seed == 42
    assert config.max_sequence_length == 5
    assert config.embedding_dim == 64
    assert config.num_heads == 2
    assert config.num_layers == 1
    assert config.dropout == 0.1
    assert config.learning_rate == 0.001
    assert config.batch_size == 128
    assert config.num_epochs == 3
    assert config.selection_metric == "validation_loss"


def test_experiment_config_is_immutable():
    config = ExperimentConfig()

    with pytest.raises(FrozenInstanceError):
        config.num_epochs = 10


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": ""},
        {"architecture": "unsupported"},
        {"name": "../baseline"},
        {"name": "experiment name"},
        {"seed": 0},
        {"max_sequence_length": 0},
        {"embedding_dim": 0},
        {"num_heads": 0},
        {"num_layers": 0},
        {"batch_size": 0},
        {"num_epochs": 0},
        {"log_interval": 0},
        {"embedding_dim": 30, "num_heads": 4},
        {"dropout": -0.1},
        {"dropout": 1.0},
        {"dropout": float("nan")},
        {"learning_rate": 0},
        {"learning_rate": float("inf")},
        {"selection_metric": "ndcg@10"},
    ],
)
def test_experiment_config_rejects_invalid_values(overrides):
    with pytest.raises((TypeError, ValueError)):
        ExperimentConfig(**overrides)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("seed", 42.0),
        ("batch_size", True),
        ("num_epochs", "3"),
        ("dropout", "0.1"),
        ("learning_rate", False),
    ],
)
def test_experiment_config_rejects_invalid_types(field, value):
    with pytest.raises(TypeError):
        ExperimentConfig(**{field: value})
