import math

import pytest
import torch
from torch import nn

from recommender.evaluation.validation import evaluate_ranking_metrics


class DummyRecommender(nn.Module):
    """Small deterministic model for validation evaluator tests."""

    def __init__(self):
        super().__init__()
        self.max_sequence_length = 4
        self.pad_token = 0
        self.scores = nn.Parameter(
            torch.tensor([0.0, 0.9, 0.8, 0.7, 0.6, 0.5]),
            requires_grad=False,
        )

    def forward(self, input_ids):
        return self.scores.unsqueeze(0).expand(input_ids.size(0), -1)


@pytest.fixture
def model():
    return DummyRecommender()


@pytest.fixture
def training_sequences():
    return [[1, 2, 3, 4, 5], [1, 2, 3]]


def test_evaluate_ranking_metrics_reports_warm_and_cold_targets(
    model,
    training_sequences,
):
    examples = [
        ([1], 2),
        ([1, 2], 3),
        ([1, 2, 3], 99),
    ]

    results = evaluate_ranking_metrics(
        model, examples, training_sequences, k_values=(1, 2)
    )

    assert results["total_users"] == 3
    assert results["warm_item_users"] == 2
    assert results["cold_start_targets"] == 1
    assert results["candidate_catalogue_size"] == 5


def test_evaluate_ranking_metrics_excludes_seen_items(
    model,
    training_sequences,
):
    examples = [
        ([1], 3),
        ([1, 2], 3),
    ]

    results = evaluate_ranking_metrics(
        model, examples, training_sequences, k_values=(1, 2)
    )

    assert results["recall@1"] == pytest.approx(0.5)
    assert results["ndcg@1"] == pytest.approx(0.5)
    assert results["recall@2"] == pytest.approx(1.0)
    assert results["ndcg@2"] == pytest.approx((1 / math.log2(3) + 1) / 2)


def test_evaluate_ranking_metrics_ignores_cold_start_targets(
    model,
    training_sequences,
):
    examples = [
        ([1], 99),
        ([1, 2], 3),
    ]

    results = evaluate_ranking_metrics(
        model, examples, training_sequences, k_values=(1,)
    )

    assert results["warm_item_users"] == 1
    assert results["cold_start_targets"] == 1
    assert results["recall@1"] == pytest.approx(1.0)


def test_evaluate_ranking_metrics_rejects_empty_examples(
    model,
    training_sequences,
):
    with pytest.raises(ValueError, match="at least one user"):
        evaluate_ranking_metrics(model, [], training_sequences)


def test_evaluate_ranking_metrics_rejects_no_warm_examples(
    model,
    training_sequences,
):
    with pytest.raises(ValueError, match="No warm-item examples"):
        evaluate_ranking_metrics(model, [([1, 2], 99)], training_sequences)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_evaluate_ranking_metrics_rejects_non_positive_batch_size(
    model,
    training_sequences,
    batch_size,
):
    with pytest.raises(ValueError, match="batch_size must be positive"):
        evaluate_ranking_metrics(
            model, [([1], 2)], training_sequences, batch_size=batch_size
        )


@pytest.mark.parametrize("batch_size", [1.5, True])
def test_evaluate_ranking_metrics_rejects_non_integer_batch_size(
    model,
    training_sequences,
    batch_size,
):
    with pytest.raises(TypeError, match="batch_size must be an integer"):
        evaluate_ranking_metrics(
            model, [([1], 2)], training_sequences, batch_size=batch_size
        )


@pytest.mark.parametrize(
    "k_values",
    [
        (),
        (0,),
        (-1,),
        (1.5,),
        (True,),
        (1, 1),
    ],
)
def test_evaluate_ranking_metrics_rejects_invalid_k_values(
    model,
    training_sequences,
    k_values,
):
    with pytest.raises(ValueError):
        evaluate_ranking_metrics(
            model, [([1], 2)], training_sequences, k_values=k_values
        )


def test_evaluate_ranking_metrics_rejects_insufficient_eligible_candidates(
    model,
    training_sequences,
):
    with pytest.raises(ValueError, match="fewer than 5"):
        evaluate_ranking_metrics(model, [([1], 2)], training_sequences, k_values=(5,))


def test_evaluate_ranking_metrics_handles_multiple_batches(
    model,
    training_sequences,
):
    examples = [
        ([1], 2),
        ([1, 2], 3),
        ([1, 2, 3], 4),
    ]

    results = evaluate_ranking_metrics(
        model,
        examples,
        training_sequences,
        batch_size=2,
        k_values=(1,),
    )

    assert results["total_users"] == 3
    assert results["warm_item_users"] == 3
    assert results["cold_start_targets"] == 0
    assert results["recall@1"] == pytest.approx(1.0)
