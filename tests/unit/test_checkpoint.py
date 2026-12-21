import pytest
import torch
from torch import nn

from recommender.models.transformer import TransformerRecommender
from recommender.training.checkpoint import (
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
)


def make_model(**overrides):
    config = {
        "num_items": 20,
        "max_sequence_length": 10,
        "embedding_dim": 16,
        "num_heads": 4,
        "num_layers": 2,
        "dropout": 0.0,
        "pad_token": 0,
    }
    config.update(overrides)
    return TransformerRecommender(**config)


def test_save_and_load_checkpoint_preserves_predictions(tmp_path):
    torch.manual_seed(42)
    model = make_model()
    model.eval()

    input_ids = torch.tensor([[0, 0, 1, 2], [0, 3, 4, 5]])
    expected = model(input_ids)

    checkpoint_path = tmp_path / "nested" / "model.pt"
    save_checkpoint(checkpoint_path, model, epoch=3, validation_loss=0.42)

    restored_model = make_model()
    metadata = load_checkpoint(checkpoint_path, restored_model)

    restored_model.eval()
    actual = restored_model(input_ids)

    torch.testing.assert_close(actual, expected)
    assert metadata == {"epoch": 3, "validation_loss": 0.42}


def test_load_model_from_checkpoint_reconstructs_model(tmp_path):
    model = make_model()
    checkpoint_path = tmp_path / "model.pt"

    save_checkpoint(checkpoint_path, model, epoch=5, validation_loss=0.31)
    restored_model = load_model_from_checkpoint(checkpoint_path)

    assert restored_model.num_items == model.num_items
    assert restored_model.max_sequence_length == model.max_sequence_length
    assert restored_model.embedding_dim == model.embedding_dim
    assert restored_model.num_heads == model.num_heads
    assert restored_model.num_layers == model.num_layers
    assert restored_model.dropout == model.dropout
    assert restored_model.pad_token == model.pad_token
    assert restored_model.architecture == model.architecture
    assert not restored_model.training

    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored_model.state_dict()[key], value)


def test_load_checkpoint_restores_optimizer_state(tmp_path):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    input_ids = torch.tensor([[0, 0, 1, 2], [0, 3, 4, 5]])
    targets = torch.tensor([6, 7])

    optimizer.zero_grad()
    loss = criterion(model(input_ids), targets)
    loss.backward()
    optimizer.step()

    checkpoint_path = tmp_path / "training.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        optimizer=optimizer,
        epoch=4,
        validation_loss=0.25,
    )

    restored_model = make_model()
    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(),
        lr=0.5,
    )

    load_checkpoint(
        checkpoint_path,
        restored_model,
        optimizer=restored_optimizer,
    )

    original_state = optimizer.state_dict()
    restored_state = restored_optimizer.state_dict()

    assert restored_state["param_groups"] == original_state["param_groups"]
    assert restored_state["state"].keys() == original_state["state"].keys()

    for parameter_id, original_values in original_state["state"].items():
        restored_values = restored_state["state"][parameter_id]
        assert restored_values.keys() == original_values.keys()

        for key, original_value in original_values.items():
            restored_value = restored_values[key]
            if isinstance(original_value, torch.Tensor):
                torch.testing.assert_close(restored_value, original_value)
            else:
                assert restored_value == original_value


def test_load_checkpoint_rejects_model_configuration_mismatch(tmp_path):
    checkpoint_path = tmp_path / "model.pt"
    save_checkpoint(checkpoint_path, make_model())

    incompatible_model = make_model(embedding_dim=32)

    with pytest.raises(ValueError, match="configuration does not match"):
        load_checkpoint(checkpoint_path, incompatible_model)


def test_load_checkpoint_requires_optimizer_state_when_optimizer_is_supplied(
    tmp_path,
):
    checkpoint_path = tmp_path / "model.pt"
    save_checkpoint(checkpoint_path, make_model())

    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters())

    with pytest.raises(ValueError, match="does not contain optimizer state"):
        load_checkpoint(checkpoint_path, model, optimizer=optimizer)


def test_load_checkpoint_rejects_invalid_checkpoint_type(tmp_path):
    checkpoint_path = tmp_path / "invalid.pt"
    torch.save(["not", "a", "checkpoint"], checkpoint_path)

    with pytest.raises(TypeError, match="expected a dictionary"):
        load_model_from_checkpoint(checkpoint_path)


@pytest.mark.parametrize(
    "checkpoint",
    [
        {"format_version": 999},
        {"format_version": 1},
    ],
)
def test_load_checkpoint_rejects_invalid_checkpoint_structure(
    tmp_path,
    checkpoint,
):
    checkpoint_path = tmp_path / "invalid.pt"
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError):
        load_model_from_checkpoint(checkpoint_path)


def test_load_checkpoint_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_from_checkpoint(tmp_path / "missing.pt")


@pytest.mark.parametrize(
    "architecture",
    [
        "transformer",
        "no_positional_embeddings",
        "no_attention",
    ],
)
def test_load_model_from_checkpoint_preserves_architecture(
    tmp_path,
    architecture,
):
    model = make_model(architecture=architecture)
    checkpoint_path = tmp_path / f"{architecture}.pt"

    save_checkpoint(checkpoint_path, model)
    restored_model = load_model_from_checkpoint(checkpoint_path)

    assert restored_model.architecture == architecture

    input_ids = torch.tensor([[0, 0, 1, 2], [0, 3, 4, 5]])
    torch.testing.assert_close(
        restored_model(input_ids),
        model.eval()(input_ids),
    )


@pytest.mark.parametrize(
    "architecture",
    [
        "transformer",
        "no_positional_embeddings",
        "no_attention",
    ],
)
def test_load_model_from_legacy_checkpoint_infers_architecture(
    tmp_path,
    architecture,
):
    model = make_model(architecture=architecture)
    checkpoint_path = tmp_path / f"legacy-{architecture}.pt"

    save_checkpoint(checkpoint_path, model)

    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["model_config"].pop("architecture")
    torch.save(checkpoint, checkpoint_path)

    restored_model = load_model_from_checkpoint(checkpoint_path)

    assert restored_model.architecture == architecture

    input_ids = torch.tensor([[0, 0, 1, 2], [0, 3, 4, 5]])
    torch.testing.assert_close(
        restored_model(input_ids),
        model.eval()(input_ids),
    )
