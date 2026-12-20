from collections.abc import Sequence

import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    """PyTorch Dataset for padded sequential recommendation examples.

    Each example consists of a variable-length movie history and a target
    movie. Histories are truncated to the most recent interactions and
    left-padded to ``max_sequence_length``.
    """

    def __init__(
        self,
        examples: Sequence[tuple[list[int], int]],
        max_sequence_length: int = 50,
        pad_token: int = 0,
    ) -> None:
        """Initialize the sequential recommendation dataset.

        Args:
            examples: Sequence of ``(history, target)`` training examples.
            max_sequence_length: Fixed length of each model input.
            pad_token: Token ID used for left-padding shorter histories.
        """
        self.examples = examples
        self.max_sequence_length = max_sequence_length
        self.pad_token = pad_token

    def __len__(self) -> int:
        """Return the number of training examples."""
        return len(self.examples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a padded input history and its target movie.

        Args:
            index: Index of the training example.

        Returns:
            A tuple containing:
            - a tensor of padded movie IDs with shape
              ``(max_sequence_length,)``;
            - a scalar tensor containing the target movie ID.
        """
        history, target = self.examples[index]

        # Keep only the most recent interactions if the history is too long.
        history = history[-self.max_sequence_length:]

        # Left-pad so recent interactions stay at the right side.
        padding_length = self.max_sequence_length - len(history)
        padded_history = (
            [self.pad_token] * padding_length
            + history
        )

        input_ids = torch.tensor(padded_history, dtype=torch.long)
        target = torch.tensor(target, dtype=torch.long)

        return input_ids, target
