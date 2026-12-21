from pathlib import Path

import torch

from recommender.models.transformer import TransformerRecommender

CHECKPOINT_FORMAT_VERSION = 1


def _get_model_config(model: TransformerRecommender) -> dict:
    """Return the model constructor configuration."""
    return {
        "num_items": model.num_items,
        "max_sequence_length": model.max_sequence_length,
        "embedding_dim": model.embedding_dim,
        "num_heads": model.num_heads,
        "num_layers": model.num_layers,
        "dropout": model.dropout,
        "pad_token": model.pad_token,
        "architecture": model.architecture,
    }


def _read_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Load and validate a checkpoint payload."""
    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Invalid checkpoint: expected a dictionary.")

    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format version.")

    required_keys = {
        "model_config",
        "model_state_dict",
        "optimizer_state_dict",
        "epoch",
        "validation_loss",
    }

    if not required_keys.issubset(checkpoint):
        raise ValueError("Invalid checkpoint: missing required fields.")

    model_config = checkpoint["model_config"]
    state_dict = checkpoint["model_state_dict"]

    if not isinstance(model_config, dict) or not isinstance(state_dict, dict):
        raise TypeError("Invalid checkpoint: malformed model configuration.")

    if "architecture" not in model_config:
        has_position_embedding = "position_embedding.weight" in state_dict
        has_encoder = any(key.startswith("encoder.layers.") for key in state_dict)

        if has_encoder and has_position_embedding:
            architecture = "transformer"
        elif has_encoder:
            architecture = "no_positional_embeddings"
        elif has_position_embedding:
            architecture = "no_attention"
        else:
            raise ValueError("Invalid checkpoint: cannot infer architecture.")

        checkpoint["model_config"] = {
            **model_config,
            "architecture": architecture,
        }

    return checkpoint


def save_checkpoint(
    path: str | Path,
    model: TransformerRecommender,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    validation_loss: float | None = None,
) -> None:
    """Save model configuration, weights, and optional training state."""
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_config": _get_model_config(model),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "epoch": epoch,
        "validation_loss": validation_loss,
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(checkpoint, path)


def load_checkpoint(
    path: str | Path,
    model: TransformerRecommender,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict:
    """Restore model and optional optimizer state.

    Returns checkpoint metadata containing epoch and validation loss.
    """
    checkpoint = _read_checkpoint(path, map_location)

    if checkpoint["model_config"] != _get_model_config(model):
        raise ValueError("Checkpoint model configuration does not match.")

    optimizer_state = checkpoint["optimizer_state_dict"]
    if optimizer is not None and optimizer_state is None:
        raise ValueError("Checkpoint does not contain optimizer state.")

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(optimizer_state)

    return {
        "epoch": checkpoint["epoch"],
        "validation_loss": checkpoint["validation_loss"],
    }


def load_model_from_checkpoint(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> TransformerRecommender:
    """Reconstruct a model and restore its weights from a checkpoint."""
    checkpoint = _read_checkpoint(path, map_location)

    model = TransformerRecommender(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model
