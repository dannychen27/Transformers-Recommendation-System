"""Evaluate the selected recommender against a popularity baseline."""

import torch
from torch.utils.data import DataLoader

from recommender.config import DATA_PATH, TRAIN_BATCH_SIZE
from recommender.data.dataset import SequenceDataset
from recommender.data.preprocessing import (
    build_user_sequences,
    load_ratings,
    split_sequence,
)
from recommender.evaluation.metrics import ndcg_at_k, recall_at_k
from recommender.evaluation.popularity import build_popularity_scores
from recommender.evaluation.ranking import build_candidate_items, rank_items
from recommender.training.checkpoint import load_model_from_checkpoint

CHECKPOINT_PATH = "experiments/checkpoints/ablation-no-attention-seed-42.pt"
K_VALUES = (5, 10, 20)


def main():
    # 1. Load interactions and reconstruct chronological user histories.
    df = load_ratings(DATA_PATH)
    sequences = build_user_sequences(df)

    # 2. Extract training histories and build the warm-item catalogue.
    training_sequences = {
        user_id: split_sequence(sequence)[0] for user_id, sequence in sequences.items()
    }

    # 3. Load the best saved model without retraining.
    model = load_model_from_checkpoint(CHECKPOINT_PATH)
    model.eval()

    candidate_items = build_candidate_items(
        list(training_sequences.values()),
        pad_token=model.pad_token,
    )

    # 4. Build warm-item test examples.
    # Test histories include the validation interaction.
    test_examples = []
    seen_items = []
    cold_start_count = 0

    candidate_set = set(candidate_items.tolist())

    for sequence in sequences.values():
        history = sequence[:-1]
        target = sequence[-1]

        if target not in candidate_set:
            cold_start_count += 1
            continue

        test_examples.append((history, target))
        seen_items.append(history)

    if not test_examples:
        raise ValueError("No warm-item test examples are available.")

    # 5. Generate selected-model scores for the warm-item test users.
    test_dataset = SequenceDataset(
        test_examples,
        max_sequence_length=model.max_sequence_length,
        pad_token=model.pad_token,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=False,
    )

    transformer_scores = []
    targets = []

    with torch.inference_mode():
        for input_ids, batch_targets in test_dataloader:
            batch_scores = model(input_ids)
            transformer_scores.append(batch_scores)
            targets.append(batch_targets)

    transformer_scores = torch.cat(transformer_scores)
    targets = torch.cat(targets)

    # 6. Build popularity scores from training interactions only.
    popularity_scores = build_popularity_scores(
        list(training_sequences.values()),
        num_items=model.num_items,
        pad_token=model.pad_token,
    )

    popularity_scores = popularity_scores.unsqueeze(0).expand(
        len(test_examples),
        -1,
    )

    # 7. Rank both recommenders using identical candidate and history filters.
    max_k = max(K_VALUES)

    transformer_rankings = rank_items(
        transformer_scores,
        candidate_items,
        seen_items,
        k=max_k,
    )

    popularity_rankings = rank_items(
        popularity_scores,
        candidate_items,
        seen_items,
        k=max_k,
    )

    # 8. Calculate macro-averaged ranking metrics.
    print("\nHeld-out warm-item evaluation")
    print("=============================")
    print(f"Total users:                 {len(sequences)}")
    print(f"Warm-item test users:         {len(test_examples)}")
    print(f"Cold-start test targets:      {cold_start_count}")
    print(f"Warm-item candidate catalogue: {candidate_items.numel()}")
    print(f"Checkpoint:                   {CHECKPOINT_PATH}")

    print("\nRanking metrics (macro-averaged)")
    print("--------------------------------")
    print(f"{'Metric':<12}{'No attention':>16}{'Popularity':>16}")

    for k in K_VALUES:
        transformer_recall = recall_at_k(transformer_rankings, targets, k)
        popularity_recall = recall_at_k(popularity_rankings, targets, k)

        transformer_ndcg = ndcg_at_k(transformer_rankings, targets, k)
        popularity_ndcg = ndcg_at_k(popularity_rankings, targets, k)

        print(
            f"{'Recall@' + str(k):<12}"
            f"{transformer_recall:>16.4f}"
            f"{popularity_recall:>16.4f}"
        )
        print(
            f"{'NDCG@' + str(k):<12}{transformer_ndcg:>16.4f}{popularity_ndcg:>16.4f}"
        )


if __name__ == "__main__":
    main()
