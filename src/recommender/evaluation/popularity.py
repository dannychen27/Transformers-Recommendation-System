"""Popularity-based recommendation baseline."""

import torch


def build_popularity_scores(training_sequences, num_items, pad_token=0):
    """Count item interactions across training sequences.

    Args:
        training_sequences: Iterable of user interaction sequences.
        num_items: Number of item IDs, including the padding index.
        pad_token: Item ID reserved for padding.

    Returns:
        A tensor indexed by item ID containing interaction counts.
    """
    if isinstance(num_items, bool) or not isinstance(num_items, int):
        raise TypeError("num_items must be an integer.")
    if num_items <= 0:
        raise ValueError("num_items must be positive.")

    if isinstance(pad_token, bool) or not isinstance(pad_token, int):
        raise TypeError("pad_token must be an integer.")
    if not 0 <= pad_token < num_items:
        raise ValueError("pad_token must be within the item ID range.")

    try:
        sequences = list(training_sequences)
    except TypeError as exc:
        raise TypeError("training_sequences must be iterable.") from exc

    counts = torch.zeros(num_items, dtype=torch.long)

    for sequence in sequences:
        for item in sequence:
            if isinstance(item, bool) or not isinstance(item, int):
                raise TypeError("Item IDs must be integers.")
            if not 0 <= item < num_items:
                raise ValueError(f"Item ID {item} is outside the valid range.")
            if item != pad_token:
                counts[item] += 1

    return counts
