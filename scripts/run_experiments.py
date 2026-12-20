"""Run controlled hyperparameter experiments."""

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

# Begin by reproducing the existing baseline.
EXPERIMENT_CONFIGS = (ExperimentConfig(name="baseline-framework-v2"),)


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
            )

        result = run_experiment(
            config=config,
            model_factory=model_factory,
            training_dataloader=training_dataloader,
            validation_dataloader=validation_dataloader,
            validation_examples=validation_examples,
            training_sequences=training_sequences,
            checkpoint_path=(f"experiments/checkpoints/{config.name}.pt"),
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
