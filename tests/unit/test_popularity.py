"""Tests for popularity-based recommendation scores."""

import pytest
import torch

from recommender.evaluation.popularity import build_popularity_scores


def test_build_popularity_scores_counts_interactions():
    sequences = [
        [1, 2, 2, 3],
        [2, 3, 3],
        [1, 3],
    ]

    scores = build_popularity_scores(sequences, num_items=5)

    assert torch.equal(scores, torch.tensor([0, 2, 3, 4, 0]))


def test_build_popularity_scores_excludes_padding():
    sequences = [
        [0, 1, 0, 2],
        [0, 2, 2],
    ]

    scores = build_popularity_scores(sequences, num_items=4)

    assert scores[0].item() == 0
    assert torch.equal(scores, torch.tensor([0, 1, 3, 0]))


def test_build_popularity_scores_preserves_unseen_items():
    sequences = [
        [1, 2],
        [2, 3],
    ]

    scores = build_popularity_scores(sequences, num_items=6)

    assert scores[4].item() == 0
    assert scores[5].item() == 0


def test_build_popularity_scores_handles_empty_sequences():
    scores = build_popularity_scores([], num_items=4)

    assert torch.equal(scores, torch.zeros(4, dtype=torch.long))


@pytest.mark.parametrize("num_items", [0, -1])
def test_build_popularity_scores_rejects_invalid_num_items(num_items):
    with pytest.raises(ValueError, match="num_items must be positive"):
        build_popularity_scores([], num_items=num_items)


@pytest.mark.parametrize("num_items", [True, 3.5, "4"])
def test_build_popularity_scores_rejects_non_integer_num_items(num_items):
    with pytest.raises(TypeError, match="num_items must be an integer"):
        build_popularity_scores([], num_items=num_items)


@pytest.mark.parametrize("pad_token", [-1, 4])
def test_build_popularity_scores_rejects_out_of_range_padding(pad_token):
    with pytest.raises(ValueError, match="pad_token must be within"):
        build_popularity_scores([], num_items=4, pad_token=pad_token)


def test_build_popularity_scores_rejects_invalid_item_ids():
    with pytest.raises(ValueError, match="outside the valid range"):
        build_popularity_scores([[1, 4]], num_items=4)


def test_build_popularity_scores_rejects_non_integer_item_ids():
    with pytest.raises(TypeError, match="Item IDs must be integers"):
        build_popularity_scores([[1, 2.5]], num_items=4)


def test_build_popularity_scores_rejects_boolean_item_ids():
    with pytest.raises(TypeError, match="Item IDs must be integers"):
        build_popularity_scores([[1, True]], num_items=4)
