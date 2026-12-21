import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from recommender.data.dataset import SequenceDataset
from recommender.data.preprocessing import (
    build_user_sequences,
    make_test_examples,
    make_training_examples,
    make_validation_examples,
    split_sequence,
)
from recommender.models.transformer import TransformerRecommender
from recommender.training.evaluate import evaluate
from recommender.training.train import train_epoch


def test_training_data_pipeline():
    df = pd.DataFrame(
        {
            "user_id": [1, 2, 1, 2, 1, 2, 1, 2],
            "movie_id": [40, 80, 10, 50, 20, 60, 30, 70],
            "rating": [5, 4, 3, 5, 4, 3, 5, 4],
            "timestamp": [40, 40, 10, 10, 20, 20, 30, 30],
        }
    )

    sequences = build_user_sequences(df)

    assert sequences == {
        1: [10, 20, 30, 40],
        2: [50, 60, 70, 80],
    }

    train_sequences = {
        user_id: split_sequence(sequence)[0] for user_id, sequence in sequences.items()
    }

    examples = [
        example
        for sequence in train_sequences.values()
        for example in make_training_examples(sequence)
    ]

    assert examples == [
        ([10], 20),
        ([50], 60),
    ]

    dataset = SequenceDataset(
        examples,
        max_sequence_length=3,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    input_ids, targets = next(iter(dataloader))

    assert torch.equal(
        input_ids,
        torch.tensor(
            [
                [0, 0, 10],
                [0, 0, 50],
            ]
        ),
    )
    assert torch.equal(targets, torch.tensor([20, 60]))


def test_holdout_data_pipeline():
    sequences = {
        1: [10, 20, 30, 40],
        2: [50, 60, 70, 80],
    }

    validation_examples = make_validation_examples(sequences)
    test_examples = make_test_examples(sequences)

    assert validation_examples == [
        ([10, 20], 30),
        ([50, 60], 70),
    ]
    assert test_examples == [
        ([10, 20, 30], 40),
        ([50, 60, 70], 80),
    ]

    validation_dataset = SequenceDataset(
        validation_examples,
        max_sequence_length=3,
    )
    test_dataset = SequenceDataset(
        test_examples,
        max_sequence_length=3,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=2,
        shuffle=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=2,
        shuffle=False,
    )

    validation_inputs, validation_targets = next(iter(validation_loader))
    test_inputs, test_targets = next(iter(test_loader))

    assert torch.equal(
        validation_inputs,
        torch.tensor(
            [
                [0, 10, 20],
                [0, 50, 60],
            ]
        ),
    )
    assert torch.equal(
        validation_targets,
        torch.tensor([30, 70]),
    )

    assert torch.equal(
        test_inputs,
        torch.tensor(
            [
                [10, 20, 30],
                [50, 60, 70],
            ]
        ),
    )
    assert torch.equal(test_targets, torch.tensor([40, 80]))


def test_model_training_pipeline():
    torch.manual_seed(42)

    examples = [
        ([1], 2),
        ([1, 2], 3),
        ([2, 3], 4),
        ([3, 4], 5),
    ]

    dataset = SequenceDataset(
        examples,
        max_sequence_length=3,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = TransformerRecommender(
        num_items=10,
        max_sequence_length=3,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )
    criterion = nn.CrossEntropyLoss()

    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    training_loss = train_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        criterion=criterion,
    )

    parameters_after = list(model.parameters())

    assert torch.isfinite(torch.tensor(training_loss))
    assert any(
        not torch.equal(before, after)
        for before, after in zip(parameters_before, parameters_after)
    )

    evaluation_loss = evaluate(
        model=model,
        dataloader=dataloader,
        criterion=criterion,
    )

    assert torch.isfinite(torch.tensor(evaluation_loss))


def test_evaluation_preserves_model_parameters():
    torch.manual_seed(42)

    examples = [
        ([1, 2], 3),
        ([2, 3], 4),
    ]
    dataset = SequenceDataset(examples, max_sequence_length=3)
    dataloader = DataLoader(dataset, batch_size=2)

    model = TransformerRecommender(
        num_items=10,
        max_sequence_length=3,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )
    criterion = nn.CrossEntropyLoss()

    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]

    evaluate(model, dataloader, criterion)

    for before, after in zip(parameters_before, model.parameters()):
        assert torch.equal(before, after)


def test_evaluation_does_not_compute_gradients():
    torch.manual_seed(42)

    dataset = SequenceDataset(
        [([1, 2], 3), ([2, 3], 4)],
        max_sequence_length=3,
    )
    dataloader = DataLoader(dataset, batch_size=2)

    model = TransformerRecommender(
        num_items=10,
        max_sequence_length=3,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )
    model.zero_grad(set_to_none=True)

    evaluate(model, dataloader, nn.CrossEntropyLoss())

    assert all(parameter.grad is None for parameter in model.parameters())


def test_evaluation_switches_model_to_eval_mode():
    torch.manual_seed(42)

    dataset = SequenceDataset(
        [([1, 2], 3)],
        max_sequence_length=3,
    )
    dataloader = DataLoader(dataset, batch_size=1)

    model = TransformerRecommender(
        num_items=10,
        max_sequence_length=3,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )
    model.train()

    evaluate(model, dataloader, nn.CrossEntropyLoss())

    assert not model.training


def test_padding_mask_prevents_padded_positions_from_affecting_output():
    torch.manual_seed(42)

    model = TransformerRecommender(
        num_items=10,
        max_sequence_length=5,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )
    model.eval()

    input_ids = torch.tensor([[0, 0, 1, 2, 3]])

    with torch.no_grad():
        original_logits = model(input_ids)

        model.position_embedding.weight[0].add_(100.0)
        model.position_embedding.weight[1].sub_(100.0)

        modified_logits = model(input_ids)

    assert torch.allclose(
        original_logits,
        modified_logits,
        atol=1e-6,
        rtol=1e-6,
    )


def test_train_epoch_weights_uneven_batches_correctly():
    torch.manual_seed(42)

    examples = [
        ([1], 2),
        ([1, 2], 3),
        ([2, 3], 4),
    ]
    dataset = SequenceDataset(examples, max_sequence_length=3)
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    model = TransformerRecommender(
        num_items=10,
        max_sequence_length=3,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )
    criterion = nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)

    all_inputs = torch.stack([dataset[i][0] for i in range(len(dataset))])
    all_targets = torch.stack([dataset[i][1] for i in range(len(dataset))])

    model.eval()
    with torch.no_grad():
        expected_loss = criterion(model(all_inputs), all_targets).mean().item()

    actual_loss = train_epoch(
        model=model,
        dataloader=dataloader,
        optimizer=optimizer,
        criterion=nn.CrossEntropyLoss(),
    )

    torch.testing.assert_close(
        torch.tensor(actual_loss),
        torch.tensor(expected_loss),
        atol=1e-6,
        rtol=0,
    )


def test_end_to_end_recommendation_pipeline():
    torch.manual_seed(42)

    df = pd.DataFrame(
        {
            "user_id": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            "movie_id": [5, 10, 1, 6, 2, 7, 3, 8, 4, 9],
            "rating": [5, 4, 3, 5, 4, 3, 5, 4, 3, 5],
            "timestamp": [50, 50, 10, 10, 20, 20, 30, 30, 40, 40],
        }
    )

    sequences = build_user_sequences(df)

    assert sequences == {
        1: [1, 2, 3, 4, 5],
        2: [6, 7, 8, 9, 10],
    }

    train_sequences = {}
    for user_id, sequence in sequences.items():
        train_sequence, _, _ = split_sequence(sequence)
        train_sequences[user_id] = train_sequence

    training_examples = [
        example
        for sequence in train_sequences.values()
        for example in make_training_examples(sequence)
    ]
    validation_examples = make_validation_examples(sequences)
    test_examples = make_test_examples(sequences)

    assert len(training_examples) == 4
    assert len(validation_examples) == 2
    assert len(test_examples) == 2

    max_sequence_length = 4

    training_loader = DataLoader(
        SequenceDataset(training_examples, max_sequence_length),
        batch_size=2,
        shuffle=False,
    )
    validation_loader = DataLoader(
        SequenceDataset(validation_examples, max_sequence_length),
        batch_size=2,
        shuffle=False,
    )
    test_loader = DataLoader(
        SequenceDataset(test_examples, max_sequence_length),
        batch_size=2,
        shuffle=False,
    )

    model = TransformerRecommender(
        num_items=11,
        max_sequence_length=max_sequence_length,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    training_loss = train_epoch(
        model=model,
        dataloader=training_loader,
        optimizer=optimizer,
        criterion=criterion,
    )
    validation_loss = evaluate(
        model=model,
        dataloader=validation_loader,
        criterion=criterion,
    )
    test_loss = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
    )

    assert torch.isfinite(torch.tensor(training_loss))
    assert torch.isfinite(torch.tensor(validation_loss))
    assert torch.isfinite(torch.tensor(test_loss))


def test_checkpoint_to_ranking_integration(tmp_path):
    """Train, persist, reconstruct, and evaluate a recommender."""
    from recommender.evaluation.validation import evaluate_ranking_metrics
    from recommender.training.checkpoint import (
        load_model_from_checkpoint,
        save_checkpoint,
    )

    torch.manual_seed(42)

    max_sequence_length = 3
    training_sequences = [
        [1, 2, 3, 5],
        [2, 3, 4],
        [6, 7],
    ]
    training_examples = [
        ([1], 2),
        ([1, 2], 3),
        ([1, 2, 3], 5),
        ([2], 3),
        ([2, 3], 4),
        ([6], 7),
    ]
    validation_examples = [
        ([1, 2, 3, 5], 4),
        ([2, 3, 4], 5),
    ]

    training_catalogue = {item for sequence in training_sequences for item in sequence}

    for history, target in validation_examples:
        assert target in training_catalogue
        assert target not in history

    training_loader = DataLoader(
        SequenceDataset(training_examples, max_sequence_length),
        batch_size=2,
        shuffle=False,
    )

    model = TransformerRecommender(
        num_items=8,
        max_sequence_length=max_sequence_length,
        embedding_dim=8,
        num_heads=2,
        num_layers=1,
        dropout=0.0,
        architecture="no_attention",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    training_loss = train_epoch(
        model=model,
        dataloader=training_loader,
        optimizer=optimizer,
        criterion=criterion,
    )
    assert torch.isfinite(torch.tensor(training_loss))

    validation_loader = DataLoader(
        SequenceDataset(validation_examples, max_sequence_length),
        batch_size=2,
        shuffle=False,
    )

    validation_loss = evaluate(
        model=model,
        dataloader=validation_loader,
        criterion=criterion,
    )
    assert torch.isfinite(torch.tensor(validation_loss))

    checkpoint_path = tmp_path / "no_attention.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer=optimizer,
        epoch=1,
        validation_loss=validation_loss,
    )

    restored_model = load_model_from_checkpoint(checkpoint_path)

    results = evaluate_ranking_metrics(
        model=restored_model,
        examples=validation_examples,
        training_sequences=training_sequences,
        batch_size=2,
        k_values=(1, 2),
    )

    assert results["total_users"] == 2
    assert results["warm_item_users"] == 2
    assert results["cold_start_targets"] == 0
    assert results["candidate_catalogue_size"] == 7

    for metric in (
        "recall@1",
        "ndcg@1",
        "recall@2",
        "ndcg@2",
    ):
        assert 0.0 <= results[metric] <= 1.0
