import math
import re
from dataclasses import dataclass

from recommender.config import (
    DROPOUT,
    EMBEDDING_DIM,
    LEARNING_RATE,
    MAX_SEQUENCE_LENGTH,
    NUM_EPOCHS,
    NUM_HEADS,
    NUM_LAYERS,
    RANDOM_SEED,
    TRAIN_BATCH_SIZE,
    TRAIN_LOG_INTERVAL,
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable configuration for one training experiment."""

    name: str = "baseline"
    architecture: str = "transformer"
    seed: int = RANDOM_SEED

    max_sequence_length: int = MAX_SEQUENCE_LENGTH
    embedding_dim: int = EMBEDDING_DIM
    num_heads: int = NUM_HEADS
    num_layers: int = NUM_LAYERS
    dropout: float = DROPOUT

    learning_rate: float = LEARNING_RATE
    batch_size: int = TRAIN_BATCH_SIZE
    num_epochs: int = NUM_EPOCHS
    log_interval: int = TRAIN_LOG_INTERVAL

    selection_metric: str = "validation_loss"

    def __post_init__(self) -> None:
        if self.architecture not in {
            "transformer",
            "no_positional_embeddings",
            "no_attention",
        }:
            raise ValueError("Unsupported architecture.")

        if not isinstance(self.name, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]+", self.name
        ):
            raise ValueError(
                "name must contain only letters, numbers, underscores, and hyphens."
            )

        for field_name in (
            "seed",
            "max_sequence_length",
            "embedding_dim",
            "num_heads",
            "num_layers",
            "batch_size",
            "num_epochs",
            "log_interval",
        ):
            value = getattr(self, field_name)

            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an integer.")

            if value <= 0:
                raise ValueError(f"{field_name} must be positive.")

        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads.")

        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool):
            raise TypeError("dropout must be numeric.")

        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1).")

        if not isinstance(self.learning_rate, (int, float)) or isinstance(
            self.learning_rate, bool
        ):
            raise TypeError("learning_rate must be numeric.")

        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")

        if self.selection_metric != "validation_loss":
            raise ValueError("selection_metric must be 'validation_loss'.")
