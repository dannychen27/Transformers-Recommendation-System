import csv
import json

import pytest

from recommender.training import experiment_results


def make_result(name="baseline"):
    config = {
        "name": name,
        "seed": 42,
        "max_sequence_length": 5,
        "embedding_dim": 64,
        "num_heads": 2,
        "num_layers": 1,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "batch_size": 128,
        "num_epochs": 3,
        "log_interval": 10,
        "selection_metric": "validation_loss",
    }

    history = [
        {
            "epoch": 1,
            "training_loss": 6.5,
            "validation_loss": 6.4,
            "recall@5": 0.1,
            "ndcg@5": 0.06,
            "recall@10": 0.2,
            "ndcg@10": 0.09,
            "duration_seconds": 30.0,
        },
        {
            "epoch": 2,
            "training_loss": 6.0,
            "validation_loss": 6.1,
            "recall@5": 0.15,
            "ndcg@5": 0.08,
            "recall@10": 0.25,
            "ndcg@10": 0.12,
            "duration_seconds": 31.0,
        },
        {
            "epoch": 3,
            "training_loss": 5.8,
            "validation_loss": 6.2,
            "recall@5": 0.2,
            "ndcg@5": 0.1,
            "recall@10": 0.3,
            "ndcg@10": 0.14,
            "duration_seconds": 32.0,
        },
    ]

    return {
        "experiment_name": name,
        "config": config,
        "history": history,
        "best_epoch": 2,
        "best_validation_loss": 6.1,
        "checkpoint_path": f"experiments/checkpoints/{name}.pt",
        "total_duration_seconds": 95.0,
    }


def test_save_experiment_results_writes_json_files(tmp_path):
    result = make_result()

    paths = experiment_results.save_experiment_results(
        result,
        results_root=tmp_path,
    )

    config = json.loads((tmp_path / "baseline" / "config.json").read_text())
    history = json.loads((tmp_path / "baseline" / "history.json").read_text())

    assert config == result["config"]
    assert history == result["history"]

    assert paths["config_path"] == str(tmp_path / "baseline" / "config.json")
    assert paths["history_path"] == str(tmp_path / "baseline" / "history.json")
    assert paths["summary_path"] == str(tmp_path / "results.csv")


def test_save_experiment_results_creates_csv_using_best_epoch(tmp_path):
    result = make_result()

    experiment_results.save_experiment_results(
        result,
        results_root=tmp_path,
    )

    with (tmp_path / "results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["experiment_name"] == "baseline"
    assert rows[0]["best_epoch"] == "2"
    assert float(rows[0]["best_validation_loss"]) == 6.1
    assert float(rows[0]["recall@5"]) == 0.15
    assert float(rows[0]["ndcg@10"]) == 0.12


def test_save_experiment_results_appends_csv_rows(tmp_path):
    first = make_result("baseline")
    second = make_result("seq-len-10")
    second["config"]["max_sequence_length"] = 10

    experiment_results.save_experiment_results(first, tmp_path)
    experiment_results.save_experiment_results(second, tmp_path)

    with (tmp_path / "results.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 2
    assert [row["experiment_name"] for row in rows] == [
        "baseline",
        "seq-len-10",
    ]


def test_save_experiment_results_rejects_duplicate_name_without_changes(
    tmp_path,
):
    result = make_result()
    experiment_results.save_experiment_results(result, tmp_path)

    csv_before = (tmp_path / "results.csv").read_bytes()
    config_before = (tmp_path / "baseline" / "config.json").read_bytes()

    with pytest.raises(FileExistsError):
        experiment_results.save_experiment_results(result, tmp_path)

    assert (tmp_path / "results.csv").read_bytes() == csv_before
    assert (tmp_path / "baseline" / "config.json").read_bytes() == config_before


def test_save_experiment_results_rejects_different_metric_schema(tmp_path):
    first = make_result()
    experiment_results.save_experiment_results(first, tmp_path)

    second = make_result("different-cutoffs")
    for entry in second["history"]:
        entry.pop("recall@10")
        entry.pop("ndcg@10")

    with pytest.raises(ValueError, match="different schema"):
        experiment_results.save_experiment_results(second, tmp_path)

    assert not (tmp_path / "different-cutoffs").exists()


@pytest.mark.parametrize(
    ("mutate", "exception"),
    [
        (lambda result: result.update(config=None), TypeError),
        (lambda result: result.update(history=[]), ValueError),
        (lambda result: result.update(best_epoch=99), ValueError),
        (lambda result: result.update(best_validation_loss=9.0), ValueError),
        (lambda result: result.update(total_duration_seconds=float("nan")), ValueError),
        (lambda result: result.update(checkpoint_path=""), ValueError),
        (
            lambda result: result["history"][0].update(training_loss=float("inf")),
            ValueError,
        ),
        (
            lambda result: result["history"][1].update(**{"recall@5": float("nan")}),
            ValueError,
        ),
        (lambda result: result["history"][2].pop("ndcg@10"), ValueError),
    ],
)
def test_save_experiment_results_rejects_invalid_data(
    tmp_path,
    mutate,
    exception,
):
    result = make_result()
    mutate(result)

    with pytest.raises(exception):
        experiment_results.save_experiment_results(result, tmp_path)

    assert not (tmp_path / "baseline").exists()
    assert not (tmp_path / "results.csv").exists()


def test_save_experiment_results_rolls_back_directory_if_csv_replace_fails(
    tmp_path,
    monkeypatch,
):
    first = make_result()
    experiment_results.save_experiment_results(first, tmp_path)

    csv_before = (tmp_path / "results.csv").read_bytes()
    second = make_result("second")

    def fail_replace(source, destination):
        raise OSError("Simulated CSV replacement failure.")

    monkeypatch.setattr(experiment_results.os, "replace", fail_replace)

    with pytest.raises(OSError, match="Simulated"):
        experiment_results.save_experiment_results(second, tmp_path)

    assert not (tmp_path / "second").exists()
    assert (tmp_path / "results.csv").read_bytes() == csv_before
