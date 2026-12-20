import pytest
import torch

from recommender.evaluation.ranking import (
    build_candidate_items,
    rank_items,
)


def test_build_candidate_items_returns_sorted_unique_items():
    sequences = [[3, 1, 2], [2, 4, 3], [0, 5]]

    result = build_candidate_items(sequences)

    assert result.tolist() == [1, 2, 3, 4, 5]


def test_build_candidate_items_rejects_empty_catalogue():
    with pytest.raises(ValueError, match="no eligible items"):
        build_candidate_items([[0], [0]])


def test_rank_items_excludes_seen_items():
    scores = torch.tensor(
        [
            [0.0, 0.9, 0.8, 0.7, 0.6],
            [0.0, 0.9, 0.8, 0.7, 0.6],
        ]
    )
    candidates = torch.tensor([1, 2, 3, 4])

    rankings = rank_items(
        scores,
        candidates,
        seen_items=[[1], [1, 2]],
        k=2,
    )

    assert rankings.tolist() == [[2, 3], [3, 4]]


def test_rank_items_excludes_items_outside_candidate_catalogue():
    scores = torch.tensor([[0.0, 0.5, 0.9, 0.8, 0.7]])
    candidates = torch.tensor([1, 3, 4])

    rankings = rank_items(
        scores,
        candidates,
        seen_items=[[]],
        k=2,
    )

    assert rankings.tolist() == [[3, 4]]


def test_rank_items_breaks_ties_by_ascending_item_id():
    scores = torch.tensor([[0.0, 0.9, 0.9, 0.9, 0.7]])
    candidates = torch.tensor([3, 1, 2])

    rankings = rank_items(
        scores,
        candidates,
        seen_items=[[]],
        k=3,
    )

    assert rankings.tolist() == [[1, 2, 3]]


def test_rank_items_rejects_insufficient_candidates():
    scores = torch.tensor([[0.0, 0.9, 0.8]])
    candidates = torch.tensor([1, 2])

    with pytest.raises(ValueError, match="fewer than 2"):
        rank_items(scores, candidates, seen_items=[[1]], k=2)


def test_rank_items_rejects_invalid_candidate_ids():
    scores = torch.tensor([[0.0, 0.9, 0.8]])
    candidates = torch.tensor([1, 3])

    with pytest.raises(ValueError, match="valid score indices"):
        rank_items(scores, candidates, seen_items=[[]], k=1)


def test_rank_items_rejects_mismatched_batch_sizes():
    scores = torch.tensor([[0.0, 0.9, 0.8]])
    candidates = torch.tensor([1, 2])

    with pytest.raises(ValueError, match="matching batch sizes"):
        rank_items(scores, candidates, seen_items=[], k=1)
