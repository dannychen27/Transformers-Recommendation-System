"""Evaluate a checkpoint using full-catalogue validation ranking metrics."""

from recommender.config import DATA_PATH, TRAIN_BATCH_SIZE
from recommender.data.preprocessing import (
    build_user_sequences,
    load_ratings,
    make_validation_examples,
    split_sequence,
)
from recommender.evaluation.validation import evaluate_ranking_metrics
from recommender.training.checkpoint import load_model_from_checkpoint

CHECKPOINT_PATH = "experiments/checkpoints/baseline.pt"
K_VALUES = (5, 10, 20)


def main():
    df = load_ratings(DATA_PATH)
    sequences = build_user_sequences(df)

    training_sequences = [
        split_sequence(sequence)[0] for sequence in sequences.values()
    ]

    validation_examples = make_validation_examples(sequences)

    model = load_model_from_checkpoint(CHECKPOINT_PATH)

    results = evaluate_ranking_metrics(
        model=model,
        examples=validation_examples,
        training_sequences=training_sequences,
        batch_size=TRAIN_BATCH_SIZE,
        k_values=K_VALUES,
    )

    print("\nWarm-item validation evaluation")
    print("================================")
    print(f"Total users:                  {results['total_users']}")
    print(f"Warm-item validation users:   {results['warm_item_users']}")
    print(f"Cold-start validation targets: {results['cold_start_targets']}")
    print(f"Warm-item candidate catalogue: {results['candidate_catalogue_size']}")

    print("\nRanking metrics (macro-averaged)")
    print("--------------------------------")
    for k in K_VALUES:
        print(f"Recall@{k:<3}: {results[f'recall@{k}']:.4f}")
        print(f"NDCG@{k:<3}:   {results[f'ndcg@{k}']:.4f}")


if __name__ == "__main__":
    main()
