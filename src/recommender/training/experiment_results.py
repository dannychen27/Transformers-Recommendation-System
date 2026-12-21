import csv
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

CONFIG_FIELDS = (
    "seed",
    "max_sequence_length",
    "embedding_dim",
    "num_heads",
    "num_layers",
    "dropout",
    "learning_rate",
    "batch_size",
    "num_epochs",
    "log_interval",
    "selection_metric",
)

SUMMARY_FIELDS = (
    "experiment_name",
    *CONFIG_FIELDS,
    "best_epoch",
    "best_validation_loss",
    "total_duration_seconds",
    "checkpoint_path",
)


def _require_finite_number(value: Any, field: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{field} must be a finite number.")


def _validate_result(result: dict[str, Any]) -> tuple[dict, list, dict, dict]:
    if not isinstance(result, dict):
        raise TypeError("result must be a dictionary.")

    name = result.get("experiment_name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(
            "experiment_name must contain only letters, numbers, underscores, and hyphens."
        )

    config = result.get("config")
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary.")

    if config.get("name") != name:
        raise ValueError("config.name must match experiment_name.")

    missing_config = set(CONFIG_FIELDS) - config.keys()
    if missing_config:
        raise ValueError(f"config is missing fields: {sorted(missing_config)}")

    history = result.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("history must be a non-empty list.")

    best_epoch = result.get("best_epoch")
    if (
        not isinstance(best_epoch, int)
        or isinstance(best_epoch, bool)
        or best_epoch <= 0
    ):
        raise ValueError("best_epoch must be a positive integer.")

    matching_epochs = [
        entry
        for entry in history
        if isinstance(entry, dict) and entry.get("epoch") == best_epoch
    ]
    if len(matching_epochs) != 1:
        raise ValueError("history must contain exactly one entry for best_epoch.")

    best_entry = matching_epochs[0]

    for field in ("training_loss", "validation_loss", "duration_seconds"):
        for entry in history:
            if not isinstance(entry, dict) or field not in entry:
                raise ValueError(f"Every history entry must contain {field}.")
            _require_finite_number(entry[field], f"history.{field}")

    for entry in history:
        epoch = entry.get("epoch")
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch <= 0:
            raise ValueError("Every history epoch must be a positive integer.")

        for field, value in entry.items():
            if field.startswith(("recall@", "ndcg@")):
                _require_finite_number(value, f"history.{field}")

    metric_fields = sorted(
        field for field in best_entry if field.startswith(("recall@", "ndcg@"))
    )

    if not metric_fields:
        raise ValueError("The best epoch must contain ranking metrics.")

    for entry in history:
        entry_metrics = sorted(
            field for field in entry if field.startswith(("recall@", "ndcg@"))
        )
        if entry_metrics != metric_fields:
            raise ValueError("Every epoch must contain the same ranking metrics.")

    best_validation_loss = result.get("best_validation_loss")
    _require_finite_number(best_validation_loss, "best_validation_loss")

    if not math.isclose(
        best_validation_loss,
        best_entry["validation_loss"],
        rel_tol=1e-9,
        abs_tol=1e-12,
    ):
        raise ValueError("best_validation_loss must match the selected epoch.")

    total_duration = result.get("total_duration_seconds")
    _require_finite_number(total_duration, "total_duration_seconds")

    if total_duration < 0:
        raise ValueError("total_duration_seconds cannot be negative.")

    checkpoint_path = result.get("checkpoint_path")
    if not isinstance(checkpoint_path, str) or not checkpoint_path:
        raise ValueError("checkpoint_path must be a non-empty string.")

    return (
        config,
        history,
        best_entry,
        {
            "experiment_name": name,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "total_duration_seconds": total_duration,
            "checkpoint_path": checkpoint_path,
            "metric_fields": metric_fields,
        },
    )


def save_experiment_results(
    result: dict[str, Any],
    results_root: str | Path = "experiments/results",
) -> dict[str, str]:
    """Persist one experiment's configuration, history, and summary row."""
    config, history, best_entry, metadata = _validate_result(result)

    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)

    experiment_dir = results_root / metadata["experiment_name"]
    csv_path = results_root / "results.csv"

    if experiment_dir.exists():
        raise FileExistsError(
            f"Results already exist for experiment '{metadata['experiment_name']}'."
        )

    csv_fields = [
        *SUMMARY_FIELDS,
        *metadata["metric_fields"],
    ]

    if csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as file:
            existing_header = next(csv.reader(file), None)

        if existing_header != csv_fields:
            raise ValueError(
                "Existing results.csv has a different schema. "
                "Use the same ranking cutoffs for all experiments."
            )

    summary_row = {
        "experiment_name": metadata["experiment_name"],
        **{field: config[field] for field in CONFIG_FIELDS},
        "best_epoch": metadata["best_epoch"],
        "best_validation_loss": metadata["best_validation_loss"],
        "total_duration_seconds": metadata["total_duration_seconds"],
        "checkpoint_path": metadata["checkpoint_path"],
        **{field: best_entry[field] for field in metadata["metric_fields"]},
    }

    staging_dir = Path(tempfile.mkdtemp(prefix=".experiment-", dir=results_root))
    csv_temp_path = None
    experiment_created = False

    try:
        for filename, data in (
            ("config.json", config),
            ("history.json", history),
        ):
            with (staging_dir / filename).open("w", encoding="utf-8") as file:
                json.dump(data, file, indent=2, allow_nan=False)
                file.write("\n")

        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=results_root,
            prefix=".results-",
            suffix=".csv",
            delete=False,
        ) as file:
            csv_temp_path = Path(file.name)
            writer = csv.DictWriter(file, fieldnames=csv_fields)
            writer.writeheader()

            if csv_path.exists():
                with csv_path.open("r", newline="", encoding="utf-8") as existing_file:
                    reader = csv.DictReader(existing_file)
                    for row in reader:
                        writer.writerow(row)

            writer.writerow(summary_row)

        os.rename(staging_dir, experiment_dir)
        experiment_created = True

        os.replace(csv_temp_path, csv_path)
        csv_temp_path = None

    except Exception:
        if experiment_created:
            shutil.rmtree(experiment_dir)
        raise

    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        if csv_temp_path is not None and csv_temp_path.exists():
            csv_temp_path.unlink()

    return {
        "experiment_directory": str(experiment_dir),
        "config_path": str(experiment_dir / "config.json"),
        "history_path": str(experiment_dir / "history.json"),
        "summary_path": str(csv_path),
    }
