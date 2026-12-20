from collections.abc import Sequence

import torch


def build_candidate_items(
    training_sequences: Sequence[Sequence[int]],
    pad_token: int = 0,
) -> torch.Tensor:
    """Build a sorted catalogue of items observed in training histories."""
    if not isinstance(pad_token, int) or isinstance(pad_token, bool):
        raise TypeError("pad_token must be an integer.")

    candidate_items = sorted(
        {
            item
            for sequence in training_sequences
            for item in sequence
            if item != pad_token
        }
    )

    if not candidate_items:
        raise ValueError("Training sequences contain no eligible items.")

    if any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0
        for item in candidate_items
    ):
        raise ValueError("Item IDs must be non-negative integers.")

    return torch.tensor(candidate_items, dtype=torch.long)


def rank_items(
    scores: torch.Tensor,
    candidate_items: torch.Tensor,
    seen_items: Sequence[Sequence[int]],
    k: int,
) -> torch.Tensor:
    """Rank eligible unseen items for each user.

    Args:
        scores: Item scores with shape (batch_size, num_items).
        candidate_items: One-dimensional tensor of eligible item IDs.
        seen_items: Previously observed item IDs for each user.
        k: Number of recommendations to return.

    Returns:
        Tensor of ranked item IDs with shape (batch_size, k).
        Ties are resolved by ascending item ID.
    """
    if scores.ndim != 2:
        raise ValueError("scores must be a 2D tensor.")

    if candidate_items.ndim != 1 or candidate_items.numel() == 0:
        raise ValueError("candidate_items must be a non-empty 1D tensor.")

    if candidate_items.dtype != torch.long:
        raise ValueError("candidate_items must have dtype torch.long.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if len(seen_items) != scores.size(0):
        raise ValueError("seen_items and scores must have matching batch sizes.")

    candidate_items = candidate_items.to(scores.device)

    if candidate_items.min() < 0 or candidate_items.max() >= scores.size(1):
        raise ValueError("Candidate item IDs must be valid score indices.")

    if candidate_items.unique().numel() != candidate_items.numel():
        raise ValueError("candidate_items must not contain duplicates.")

    # Sort IDs so stable score sorting breaks ties by ascending item ID.
    candidate_items = candidate_items.sort().values

    if not torch.isfinite(scores).all():
        raise ValueError("scores must contain only finite values.")

    if any(
        not isinstance(item, int) or isinstance(item, bool) or item < 0
        for history in seen_items
        for item in history
    ):
        raise ValueError("Seen item IDs must be non-negative integers.")

    candidate_scores = scores[:, candidate_items]

    rankings = []

    for user_index, history in enumerate(seen_items):
        eligible_mask = torch.ones(
            candidate_items.numel(),
            dtype=torch.bool,
            device=scores.device,
        )

        seen = set(history)

        if seen:
            seen_tensor = torch.tensor(
                sorted(seen),
                dtype=torch.long,
                device=scores.device,
            )

            eligible_mask &= ~torch.isin(candidate_items, seen_tensor)

        eligible_indices = eligible_mask.nonzero(as_tuple=True)[0]

        if eligible_indices.numel() < k:
            raise ValueError(
                f"User {user_index} has fewer than {k} eligible candidates."
            )

        eligible_scores = candidate_scores[user_index, eligible_indices]

        # Stable sorting preserves ascending candidate ID order for ties.
        order = torch.argsort(
            eligible_scores,
            descending=True,
            stable=True,
        )

        top_indices = eligible_indices[order[:k]]
        rankings.append(candidate_items[top_indices])

    return torch.stack(rankings)
