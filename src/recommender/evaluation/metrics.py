import torch


def _validate_inputs(
    ranked_items: torch.Tensor,
    targets: torch.Tensor,
    k: int,
) -> None:
    """Validate inputs shared by ranking metrics."""
    if ranked_items.ndim != 2:
        raise ValueError("ranked_items must be a 2D tensor.")

    if targets.ndim != 1:
        raise ValueError("targets must be a 1D tensor.")

    if ranked_items.size(0) != targets.size(0):
        raise ValueError("ranked_items and targets must have matching batch sizes.")

    if ranked_items.size(0) == 0:
        raise ValueError("ranked_items must contain at least one user.")

    if ranked_items.size(1) == 0:
        raise ValueError("ranked_items must contain at least one ranked item.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if k > ranked_items.size(1):
        raise ValueError("k cannot exceed the ranking length.")


def recall_at_k(
    ranked_items: torch.Tensor,
    targets: torch.Tensor,
    k: int,
) -> float:
    """Calculate macro-averaged Recall@K for single-target recommendations."""
    _validate_inputs(ranked_items, targets, k)

    hits = ranked_items[:, :k].eq(targets.unsqueeze(1)).any(dim=1)

    return hits.float().mean().item()


def ndcg_at_k(
    ranked_items: torch.Tensor,
    targets: torch.Tensor,
    k: int,
) -> float:
    """Calculate macro-averaged NDCG@K for single-target recommendations."""
    _validate_inputs(ranked_items, targets, k)

    matches = ranked_items[:, :k].eq(targets.unsqueeze(1))
    hits = matches.any(dim=1)
    positions = matches.float().argmax(dim=1) + 1

    discounts = 1.0 / torch.log2(positions.float() + 1.0)

    scores = torch.where(
        hits,
        discounts,
        torch.zeros_like(discounts),
    )

    return scores.mean().item()
