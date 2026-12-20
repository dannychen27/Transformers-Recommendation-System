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
        user_id: split_sequence(sequence)[0]
        for user_id, sequence in sequences.items()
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

    parameters_before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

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
