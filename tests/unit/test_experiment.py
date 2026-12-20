import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from recommender.training.experiment import run_experiment
from recommender.training.experiment_config import ExperimentConfig


def make_dataloader():
    inputs = torch.arange(8).reshape(4, 2).float()
    targets = torch.tensor([0, 1, 0, 1])

    return DataLoader(
        TensorDataset(inputs, targets),
        batch_size=2,
        shuffle=True,
    )


def install_checkpoint_mocks(monkeypatch):
    from recommender.training import experiment

    saved = {}

    def fake_save_checkpoint(
        path,
        model,
        optimizer=None,
        epoch=None,
        validation_loss=None,
    ):
        saved["state_dict"] = copy.deepcopy(model.state_dict())
        saved["epoch"] = epoch
        saved["validation_loss"] = validation_loss

    def fake_load_checkpoint(path, model, optimizer=None):
        model.load_state_dict(saved["state_dict"])
        return {
            "epoch": saved["epoch"],
            "validation_loss": saved["validation_loss"],
        }

    monkeypatch.setattr(experiment, "save_checkpoint", fake_save_checkpoint)
    monkeypatch.setattr(experiment, "load_checkpoint", fake_load_checkpoint)

    return saved


def install_evaluation_mocks(monkeypatch, validation_losses):
    from recommender.training import experiment

    losses = iter(validation_losses)

    monkeypatch.setattr(
        experiment,
        "evaluate",
        lambda **kwargs: next(losses),
    )
    monkeypatch.setattr(
        experiment,
        "evaluate_ranking_metrics",
        lambda **kwargs: {
            "total_users": 4,
            "warm_item_users": 4,
            "cold_start_targets": 0,
            "candidate_catalogue_size": 10,
            "recall@5": 0.25,
            "ndcg@5": 0.15,
            "recall@10": 0.50,
            "ndcg@10": 0.30,
            "recall@20": 0.75,
            "ndcg@20": 0.40,
        },
    )


def test_run_experiment_records_metrics_and_restores_best_checkpoint(
    monkeypatch,
    tmp_path,
):
    from recommender.training import experiment

    saved = install_checkpoint_mocks(monkeypatch)
    install_evaluation_mocks(monkeypatch, [0.5, 0.3, 0.4])

    training_calls = 0

    def fake_train_epoch(model, **kwargs):
        nonlocal training_calls
        training_calls += 1

        with torch.no_grad():
            model.weight.fill_(float(training_calls))

        return 1.0 / training_calls

    monkeypatch.setattr(experiment, "train_epoch", fake_train_epoch)

    config = ExperimentConfig(
        name="checkpoint-test",
        num_epochs=3,
        batch_size=2,
    )

    result = run_experiment(
        config=config,
        model_factory=lambda: nn.Linear(2, 2),
        training_dataloader=make_dataloader(),
        validation_dataloader=make_dataloader(),
        validation_examples=[([1, 2], 3)],
        training_sequences=[[1, 2, 3]],
        checkpoint_path=tmp_path / "checkpoint.pt",
        results_root=tmp_path / "results",
    )

    assert len(result["history"]) == 3
    assert result["best_epoch"] == 2
    assert result["best_validation_loss"] == 0.3
    assert saved["epoch"] == 2
    assert saved["validation_loss"] == 0.3

    assert [entry["epoch"] for entry in result["history"]] == [1, 2, 3]
    assert [entry["validation_loss"] for entry in result["history"]] == [
        0.5,
        0.3,
        0.4,
    ]

    for entry in result["history"]:
        assert entry["training_loss"] > 0
        assert entry["recall@10"] == 0.5
        assert entry["ndcg@10"] == 0.3
        assert entry["duration_seconds"] >= 0

    assert torch.all(saved["state_dict"]["weight"] == 2.0)
    assert (tmp_path / "results" / "checkpoint-test" / "config.json").exists()
    assert (tmp_path / "results" / "checkpoint-test" / "history.json").exists()
    assert (tmp_path / "results" / "results.csv").exists()


def test_run_experiment_reproduces_initialization_and_shuffle_order(
    monkeypatch,
    tmp_path,
):
    from recommender.training import experiment

    install_checkpoint_mocks(monkeypatch)
    install_evaluation_mocks(monkeypatch, [0.5, 0.5])

    initial_weights = []
    batch_orders = []

    def model_factory():
        model = nn.Linear(2, 2)
        initial_weights.append(model.weight.detach().clone())
        return model

    def fake_train_epoch(model, dataloader, **kwargs):
        order = []
        for inputs, _ in dataloader:
            order.extend(inputs[:, 0].tolist())

        batch_orders.append(order)
        return 1.0

    monkeypatch.setattr(experiment, "train_epoch", fake_train_epoch)

    config = ExperimentConfig(
        name="reproducibility-test",
        seed=123,
        num_epochs=1,
        batch_size=2,
    )

    common_args = {
        "config": config,
        "model_factory": model_factory,
        "validation_dataloader": make_dataloader(),
        "validation_examples": [([1, 2], 3)],
        "training_sequences": [[1, 2, 3]],
    }

    run_experiment(
        **common_args,
        training_dataloader=make_dataloader(),
        checkpoint_path=tmp_path / "first.pt",
        results_root=tmp_path / "first-results",
    )

    run_experiment(
        **common_args,
        training_dataloader=make_dataloader(),
        checkpoint_path=tmp_path / "second.pt",
        results_root=tmp_path / "second-results",
    )

    assert torch.equal(initial_weights[0], initial_weights[1])
    assert batch_orders[0] == batch_orders[1]
