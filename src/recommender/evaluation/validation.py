from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader

from recommender.data.dataset import SequenceDataset
from recommender.evaluation.metrics import ndcg_at_k, recall_at_k
from recommender.evaluation.ranking import build_candidate_items, rank_items


def evaluate_ranking_metrics(
    model: torch.nn.Module,
    examples: Sequence[tuple[list[int], int]],
    training_sequences: Sequence[Sequence[int]],
    batch_size: int = 128,
    k_values: Sequence[int] = (5, 10, 20),
) -> dict[str, int | float]:
    """Evaluate warm-item next-item ranking metrics.

    Only items observed in training histories are eligible candidates.
    Previously seen items are excluded from each user's recommendations.
    Targets outside the training catalogue are counted as cold-start targets.
    """
    if not examples:
        raise ValueError("examples must contain at least one user.")

    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if not k_values or any(
        not isinstance(k, int) or isinstance(k, bool) or k <= 0 for k in k_values
    ):
        raise ValueError("k_values must contain positive integers.")

    if len(set(k_values)) != len(k_values):
        raise ValueError("k_values must not contain duplicates.")

    candidate_items = build_candidate_items(
        training_sequences,
        pad_token=model.pad_token,
    )
    candidate_set = set(candidate_items.tolist())

    warm_examples = [
        (history, target) for history, target in examples if target in candidate_set
    ]

    cold_start_count = len(examples) - len(warm_examples)

    if not warm_examples:
        raise ValueError("No warm-item examples are available.")

    max_k = max(k_values)

    dataset = SequenceDataset(
        warm_examples,
        max_sequence_length=model.max_sequence_length,
        pad_token=model.pad_token,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        generator=torch.Generator().manual_seed(0),
    )

    device = next(model.parameters()).device
    all_scores = []
    all_targets = []

    model.eval()

    with torch.inference_mode():
        for input_ids, targets in dataloader:
            scores = model(input_ids.to(device))
            all_scores.append(scores.cpu())
            all_targets.append(targets.cpu())

    scores = torch.cat(all_scores)
    targets = torch.cat(all_targets)
    seen_items = [history for history, _ in warm_examples]

    rankings = rank_items(
        scores,
        candidate_items,
        seen_items,
        k=max_k,
    )

    results: dict[str, int | float] = {
        "total_users": len(examples),
        "warm_item_users": len(warm_examples),
        "cold_start_targets": cold_start_count,
        "candidate_catalogue_size": candidate_items.numel(),
    }

    for k in k_values:
        results[f"recall@{k}"] = recall_at_k(rankings, targets, k)
        results[f"ndcg@{k}"] = ndcg_at_k(rankings, targets, k)

    return results
