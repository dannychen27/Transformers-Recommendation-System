import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from recommender.evaluation.validation import evaluate_ranking_metrics
from recommender.models.transformer import TransformerRecommender
from recommender.training.checkpoint import load_checkpoint, save_checkpoint
from recommender.training.evaluate import evaluate
from recommender.training.experiment_config import ExperimentConfig
from recommender.training.experiment_results import save_experiment_results
from recommender.training.reproducibility import set_seed
from recommender.training.train import train_epoch


def run_experiment(
    config: ExperimentConfig,
    model_factory: Callable[[], TransformerRecommender],
    training_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    validation_examples: list[tuple[list[int], int]],
    training_sequences: list[list[int]],
    checkpoint_path: str | Path,
    k_values: tuple[int, ...] = (5, 10, 20),
    results_root: str | Path = "experiments/results",
) -> dict[str, Any]:
    """Train one experiment and record its validation performance."""
    set_seed(config.seed)
    model = model_factory()

    generator = torch.Generator().manual_seed(config.seed)
    training_dataloader.generator = generator

    if isinstance(training_dataloader.sampler, torch.utils.data.RandomSampler):
        training_dataloader.sampler.generator = generator

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
    )

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_validation_loss = float("inf")
    history = []
    experiment_start = time.perf_counter()

    for epoch in range(1, config.num_epochs + 1):
        epoch_start = time.perf_counter()

        training_loss = train_epoch(
            model=model,
            dataloader=training_dataloader,
            optimizer=optimizer,
            criterion=criterion,
            log_interval=config.log_interval,
        )

        validation_loss = evaluate(
            model=model,
            dataloader=validation_dataloader,
            criterion=criterion,
        )

        ranking_metrics = evaluate_ranking_metrics(
            model=model,
            examples=validation_examples,
            training_sequences=training_sequences,
            batch_size=config.batch_size,
            k_values=k_values,
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            save_checkpoint(
                checkpoint_path,
                model,
                optimizer=optimizer,
                epoch=epoch,
                validation_loss=validation_loss,
            )

        epoch_duration = time.perf_counter() - epoch_start

        epoch_result = {
            "epoch": epoch,
            "training_loss": training_loss,
            "validation_loss": validation_loss,
            **ranking_metrics,
            "duration_seconds": epoch_duration,
        }
        history.append(epoch_result)

        ranking_summary = " | ".join(
            f"Recall@{k}: {ranking_metrics[f'recall@{k}']:.4f} | "
            f"NDCG@{k}: {ranking_metrics[f'ndcg@{k}']:.4f}"
            for k in k_values
        )

        print(
            f"Epoch {epoch:2d}/{config.num_epochs} | "
            f"Training Loss: {training_loss:.4f} | "
            f"Validation Loss: {validation_loss:.4f} | "
            f"{ranking_summary} | "
            f"Time: {epoch_duration:.2f}s"
        )

    checkpoint_metadata = load_checkpoint(
        checkpoint_path,
        model,
        optimizer=optimizer,
    )

    total_duration = time.perf_counter() - experiment_start

    result = {
        "experiment_name": config.name,
        "config": {
            field: getattr(config, field) for field in config.__dataclass_fields__
        },
        "history": history,
        "best_epoch": checkpoint_metadata["epoch"],
        "best_validation_loss": checkpoint_metadata["validation_loss"],
        "checkpoint_path": str(checkpoint_path),
        "total_duration_seconds": total_duration,
    }

    result["result_paths"] = save_experiment_results(
        result,
        results_root=results_root,
    )

    return result
