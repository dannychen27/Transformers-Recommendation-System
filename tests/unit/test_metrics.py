import math

import pytest
import torch

from recommender.evaluation.metrics import ndcg_at_k, recall_at_k


def test_recall_at_k():
    ranked_items = torch.tensor(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ]
    )
    targets = torch.tensor([20, 60, 100])

    assert recall_at_k(ranked_items, targets, k=2) == pytest.approx(1 / 3)


def test_ndcg_at_k():
    ranked_items = torch.tensor(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90],
        ]
    )
    targets = torch.tensor([20, 60, 100])

    expected = (1 / math.log2(3) + 1 / math.log2(4)) / 3

    assert ndcg_at_k(ranked_items, targets, k=3) == pytest.approx(expected)


def test_metrics_return_zero_when_no_targets_are_recommended():
    ranked_items = torch.tensor([[10, 20], [30, 40]])
    targets = torch.tensor([50, 60])

    assert recall_at_k(ranked_items, targets, k=2) == 0.0
    assert ndcg_at_k(ranked_items, targets, k=2) == 0.0


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_metrics_reject_invalid_k(k):
    ranked_items = torch.tensor([[10, 20]])
    targets = torch.tensor([20])

    with pytest.raises(ValueError, match="positive integer"):
        recall_at_k(ranked_items, targets, k)


def test_metrics_reject_k_larger_than_ranking():
    ranked_items = torch.tensor([[10, 20]])
    targets = torch.tensor([20])

    with pytest.raises(ValueError, match="ranking length"):
        ndcg_at_k(ranked_items, targets, k=3)


def test_metrics_reject_mismatched_batch_sizes():
    ranked_items = torch.tensor([[10, 20], [30, 40]])
    targets = torch.tensor([20])

    with pytest.raises(ValueError, match="batch sizes"):
        recall_at_k(ranked_items, targets, k=2)


def test_metrics_reject_invalid_tensor_dimensions():
    ranked_items = torch.tensor([10, 20])
    targets = torch.tensor([20])

    with pytest.raises(ValueError, match="2D"):
        recall_at_k(ranked_items, targets, k=1)
