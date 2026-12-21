import pytest
import torch

from recommender.models.transformer import TransformerRecommender

TEST_BATCH_SIZE = 4
TEST_SEQUENCE_LENGTH = 5
TEST_NUM_ITEMS = 20


def create_model() -> TransformerRecommender:
    return TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
    )


def test_output_shape():
    model = create_model()
    input_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3],
            [0, 4, 5, 6, 7],
            [8, 9, 10, 11, 12],
            [0, 0, 13, 14, 15],
        ]
    )

    logits = model(input_ids)

    assert logits.shape == (TEST_BATCH_SIZE, TEST_NUM_ITEMS)


def test_padded_input_produces_valid_output():
    model = create_model()
    input_ids = torch.tensor(
        [
            [0, 0, 0, 1, 2],
            [0, 0, 3, 4, 5],
        ]
    )

    logits = model(input_ids)

    assert torch.isfinite(logits).all()


def test_max_sequence_length():
    model = create_model()
    input_ids = torch.randint(
        1,
        TEST_NUM_ITEMS,
        (TEST_BATCH_SIZE, TEST_SEQUENCE_LENGTH),
    )

    logits = model(input_ids)

    assert logits.shape == (TEST_BATCH_SIZE, TEST_NUM_ITEMS)


def test_sequence_length_exceeds_maximum():
    model = create_model()
    input_ids = torch.randint(
        1,
        TEST_NUM_ITEMS,
        (TEST_BATCH_SIZE, TEST_SEQUENCE_LENGTH + 1),
    )

    with pytest.raises(ValueError):
        model(input_ids)


def test_positional_embeddings_distinguish_item_order():
    model = create_model()
    model.eval()

    first_sequence = torch.tensor([[0, 1, 2, 3, 4]])
    reordered_sequence = torch.tensor([[0, 3, 2, 1, 4]])

    with torch.no_grad():
        first_logits = model(first_sequence)
        reordered_logits = model(reordered_sequence)

    assert not torch.allclose(first_logits, reordered_logits)


def test_padding_positions_are_excluded_from_attention():
    model = create_model()
    model.eval()

    input_ids = torch.tensor([[0, 0, 1, 2, 3]])

    with torch.no_grad():
        original_logits = model(input_ids)

        # Change positional embeddings at the two padded positions.
        model.position_embedding.weight[0:2].fill_(1000.0)

        modified_logits = model(input_ids)

    assert torch.allclose(
        original_logits,
        modified_logits,
        atol=1e-5,
    )


def test_gradients_propagate_through_model():
    model = create_model()
    model.train()

    input_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3],
            [0, 4, 5, 6, 7],
        ]
    )
    targets = torch.tensor([8, 9])

    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(logits, targets)

    loss.backward()

    # Item embeddings (excluding the padding embedding).
    item_gradients = model.item_embedding.weight.grad
    assert item_gradients is not None
    assert torch.count_nonzero(item_gradients[1:]) > 0

    # Positional embeddings.
    position_gradients = model.position_embedding.weight.grad
    assert position_gradients is not None
    assert torch.count_nonzero(position_gradients) > 0

    # Transformer encoder.
    encoder_gradients = [parameter.grad for parameter in model.encoder.parameters()]
    assert all(gradient is not None for gradient in encoder_gradients)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in encoder_gradients)

    # Prediction head.
    assert model.output.weight.grad is not None
    assert torch.count_nonzero(model.output.weight.grad) > 0


@pytest.mark.parametrize(
    "architecture",
    [
        "transformer",
        "no_positional_embeddings",
        "no_attention",
    ],
)
def test_architecture_variants_produce_valid_output(architecture):
    model = TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
        architecture=architecture,
    )
    input_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3],
            [0, 4, 5, 6, 7],
        ]
    )

    logits = model(input_ids)

    assert logits.shape == (2, TEST_NUM_ITEMS)
    assert torch.isfinite(logits).all()


def test_no_positional_embeddings_removes_position_embedding():
    model = TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
        architecture="no_positional_embeddings",
    )

    assert model.position_embedding is None
    assert model.encoder is not None


def test_no_attention_removes_transformer_encoder():
    model = TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
        architecture="no_attention",
    )

    assert model.encoder is None
    assert model.position_embedding is not None


def test_no_attention_excludes_padding_positions_from_pooling():
    model = TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
        architecture="no_attention",
    )
    model.eval()

    input_ids = torch.tensor([[0, 0, 1, 2, 3]])

    with torch.no_grad():
        original_logits = model(input_ids)

        # Positional embeddings at padded positions must not contribute.
        model.position_embedding.weight[0:2].fill_(1000.0)

        modified_logits = model(input_ids)

    assert torch.allclose(
        original_logits,
        modified_logits,
        atol=1e-5,
    )


def test_no_attention_handles_all_padding_input():
    model = TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
        architecture="no_attention",
    )

    input_ids = torch.zeros((2, TEST_SEQUENCE_LENGTH), dtype=torch.long)
    logits = model(input_ids)

    assert logits.shape == (2, TEST_NUM_ITEMS)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize(
    "architecture",
    [
        "no_positional_embeddings",
        "no_attention",
    ],
)
def test_ablation_architectures_propagate_gradients(architecture):
    model = TransformerRecommender(
        num_items=TEST_NUM_ITEMS,
        max_sequence_length=TEST_SEQUENCE_LENGTH,
        architecture=architecture,
    )
    input_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3],
            [0, 4, 5, 6, 7],
        ]
    )
    targets = torch.tensor([8, 9])

    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()

    item_gradients = model.item_embedding.weight.grad
    assert item_gradients is not None
    assert torch.count_nonzero(item_gradients[1:]) > 0

    assert model.output.weight.grad is not None
    assert torch.count_nonzero(model.output.weight.grad) > 0

    if architecture == "no_positional_embeddings":
        assert model.position_embedding is None
        encoder_gradients = [parameter.grad for parameter in model.encoder.parameters()]
        assert all(gradient is not None for gradient in encoder_gradients)
        assert any(torch.count_nonzero(gradient) > 0 for gradient in encoder_gradients)
    else:
        assert model.encoder is None
        assert model.position_embedding.weight.grad is not None
        assert torch.count_nonzero(model.position_embedding.weight.grad) > 0


def test_model_rejects_unsupported_architecture():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        TransformerRecommender(
            num_items=TEST_NUM_ITEMS,
            architecture="unsupported",
        )
