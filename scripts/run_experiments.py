"""Run controlled hyperparameter experiments."""

from pathlib import Path

from torch.utils.data import DataLoader

from recommender.config import DATA_PATH
from recommender.data.dataset import SequenceDataset
from recommender.data.preprocessing import (
    build_user_sequences,
    load_ratings,
    make_training_examples,
    make_validation_examples,
    split_sequence,
)
from recommender.models.transformer import TransformerRecommender
from recommender.training.experiment import run_experiment
from recommender.training.experiment_config import ExperimentConfig

K_VALUES = (5, 10, 20)

# Compare sequence lengths while keeping other hyperparameters fixed.
EXPERIMENT_CONFIGS = (
    ExperimentConfig(
        name="baseline-framework-v2",
        max_sequence_length=5,
    ),
    ExperimentConfig(
        name="sequence-length-10",
        max_sequence_length=10,
    ),
    ExperimentConfig(
        name="sequence-length-20",
        max_sequence_length=20,
    ),
    ExperimentConfig(
        name="sequence-length-50",
        max_sequence_length=50,
    ),
    # Matched-seed confirmation: baseline versus sequence length 20.
    ExperimentConfig(
        name="baseline-seed-21",
        seed=21,
        max_sequence_length=5,
    ),
    ExperimentConfig(
        name="length-20-seed-21",
        seed=21,
        max_sequence_length=20,
    ),
    ExperimentConfig(
        name="baseline-seed-123",
        seed=123,
        max_sequence_length=5,
    ),
    ExperimentConfig(
        name="length-20-seed-123",
        seed=123,
        max_sequence_length=20,
    ),
    ExperimentConfig(
        name="embedding-dim-32",
        embedding_dim=32,
    ),
    ExperimentConfig(
        name="embedding-dim-128",
        embedding_dim=128,
    ),
    # Matched-seed confirmation for embedding dimension 128.
    ExperimentConfig(
        name="embedding-dim-128-seed-21",
        seed=21,
        embedding_dim=128,
    ),
    ExperimentConfig(
        name="embedding-dim-128-seed-123",
        seed=123,
        embedding_dim=128,
    ),
    # Compare attention head counts with embedding dimension fixed at 64.
    ExperimentConfig(
        name="attention-heads-1",
        num_heads=1,
    ),
    ExperimentConfig(
        name="attention-heads-4",
        num_heads=4,
    ),
    ExperimentConfig(name="attention-heads-1-seed-21", seed=21, num_heads=1),
    ExperimentConfig(name="attention-heads-1-seed-123", seed=123, num_heads=1),
    ExperimentConfig(name="transformer-layers-2", num_layers=2),
    ExperimentConfig(name="transformer-layers-3", num_layers=3),
    ExperimentConfig(name="dropout-0", dropout=0.0),
    ExperimentConfig(name="dropout-2", dropout=0.2),
    ExperimentConfig(
        name="learning-rate-0005",
        learning_rate=0.0005,
        dropout=0.2,
    ),
    ExperimentConfig(
        name="learning-rate-001",
        learning_rate=0.001,
        dropout=0.2,
    ),
    ExperimentConfig(
        name="learning-rate-002",
        learning_rate=0.002,
        dropout=0.2,
    ),
    ExperimentConfig(
        name="learning-rate-005",
        learning_rate=0.005,
        dropout=0.2,
    ),
    ExperimentConfig(name="dropout-3", dropout=0.3),
    ExperimentConfig(
        name="dropout-2-seed-21",
        seed=21,
        dropout=0.2,
    ),
    ExperimentConfig(
        name="dropout-2-seed-123",
        seed=123,
        dropout=0.2,
    ),
    ExperimentConfig(
        name="learning-rate-001-seed-21",
        learning_rate=0.001,
        dropout=0.2,
        seed=21,
    ),
    ExperimentConfig(
        name="learning-rate-001-seed-123",
        learning_rate=0.001,
        dropout=0.2,
        seed=123,
    ),
    ExperimentConfig(
        name="learning-rate-002-seed-21",
        learning_rate=0.002,
        dropout=0.2,
        seed=21,
    ),
    ExperimentConfig(
        name="learning-rate-002-seed-123",
        learning_rate=0.002,
        dropout=0.2,
        seed=123,
    ),
    # Architectural ablations: selected hyperparameters, matched seeds.
    ExperimentConfig(
        name="ablation-no-positional-seed-42",
        architecture="no_positional_embeddings",
        seed=42,
        max_sequence_length=5,
        embedding_dim=64,
        num_heads=2,
        num_layers=1,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=128,
        num_epochs=3,
    ),
    ExperimentConfig(
        name="ablation-no-positional-seed-21",
        architecture="no_positional_embeddings",
        seed=21,
        max_sequence_length=5,
        embedding_dim=64,
        num_heads=2,
        num_layers=1,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=128,
        num_epochs=3,
    ),
    ExperimentConfig(
        name="ablation-no-positional-seed-123",
        architecture="no_positional_embeddings",
        seed=123,
        max_sequence_length=5,
        embedding_dim=64,
        num_heads=2,
        num_layers=1,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=128,
        num_epochs=3,
    ),
    ExperimentConfig(
        name="ablation-no-attention-seed-42",
        architecture="no_attention",
        seed=42,
        max_sequence_length=5,
        embedding_dim=64,
        num_heads=2,
        num_layers=1,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=128,
        num_epochs=3,
    ),
    ExperimentConfig(
        name="ablation-no-attention-seed-21",
        architecture="no_attention",
        seed=21,
        max_sequence_length=5,
        embedding_dim=64,
        num_heads=2,
        num_layers=1,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=128,
        num_epochs=3,
    ),
    ExperimentConfig(
        name="ablation-no-attention-seed-123",
        architecture="no_attention",
        seed=123,
        max_sequence_length=5,
        embedding_dim=64,
        num_heads=2,
        num_layers=1,
        dropout=0.2,
        learning_rate=0.001,
        batch_size=128,
        num_epochs=3,
    ),
)


def main() -> None:
    # 1. Load interactions and build chronological histories.
    df = load_ratings(DATA_PATH)
    sequences = build_user_sequences(df)

    num_items = int(df["movie_id"].max()) + 1

    # 2. Prepare shared validation data.
    training_sequences = [
        split_sequence(sequence)[0] for sequence in sequences.values()
    ]

    validation_examples = make_validation_examples(sequences)

    # 3. Run each experiment independently.
    for config in EXPERIMENT_CONFIGS:
        results_path = Path("experiments/results") / config.name
        checkpoint_path = Path("experiments/checkpoints") / f"{config.name}.pt"

        # Skip only experiments with all expected artifacts.
        required_results = (
            results_path / "config.json",
            results_path / "history.json",
        )

        results_complete = all(path.is_file() for path in required_results)
        checkpoint_complete = checkpoint_path.is_file()

        if results_complete and checkpoint_complete:
            print(f"Skipping completed experiment: {config.name}")
            continue

        if results_path.exists() or checkpoint_path.exists():
            raise FileExistsError(
                f"Incomplete artifacts exist for {config.name}; "
                "refusing to overwrite them."
            )

        print("\n" + "=" * 70)
        print(f"Experiment: {config.name}")
        print("=" * 70)

        # Rebuild training examples for this sequence length.
        training_examples = []

        for sequence in training_sequences:
            training_examples.extend(
                make_training_examples(
                    sequence,
                    max_sequence_length=config.max_sequence_length,
                )
            )

        training_dataset = SequenceDataset(
            training_examples,
            max_sequence_length=config.max_sequence_length,
        )

        validation_dataset = SequenceDataset(
            validation_examples,
            max_sequence_length=config.max_sequence_length,
        )

        training_dataloader = DataLoader(
            training_dataset,
            batch_size=config.batch_size,
            shuffle=True,
        )

        validation_dataloader = DataLoader(
            validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
        )

        # Capture this experiment's configuration in its model factory.
        def model_factory(config=config):
            return TransformerRecommender(
                num_items=num_items,
                max_sequence_length=config.max_sequence_length,
                embedding_dim=config.embedding_dim,
                num_heads=config.num_heads,
                num_layers=config.num_layers,
                dropout=config.dropout,
                architecture=config.architecture,
            )

        result = run_experiment(
            config=config,
            model_factory=model_factory,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            validation_examples=validation_examples,
            training_sequences=training_sequences,
            checkpoint_path=str(checkpoint_path),
            k_values=K_VALUES,
        )

        print(f"\nBest epoch: {result['best_epoch']}")
        print(f"Best validation loss: {result['best_validation_loss']:.4f}")

        best_entry = next(
            entry
            for entry in result["history"]
            if entry["epoch"] == result["best_epoch"]
        )

        print(
            f"Recall@10: {best_entry['recall@10']:.4f} | "
            f"NDCG@10: {best_entry['ndcg@10']:.4f}"
        )

        print(f"Duration: {result['total_duration_seconds']:.2f}s")
        print(f"Results: {result['result_paths']['experiment_directory']}")


if __name__ == "__main__":
    main()
