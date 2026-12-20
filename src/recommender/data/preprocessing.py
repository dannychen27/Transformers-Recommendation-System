from pathlib import Path

import pandas as pd


def load_ratings(path: Path) -> pd.DataFrame:
    """Load MovieLens ratings from a tab-separated file.

    Args:
        path: Path to the raw MovieLens ratings file.

    Returns:
        A DataFrame containing user IDs, movie IDs, ratings, and timestamps.
    """
    return pd.read_csv(
        path,
        sep="\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )

def build_user_sequences(df: pd.DataFrame) -> dict[int, list[int]]:
    """Build chronological movie sequences for each user.

    Interactions are sorted by user ID and timestamp before being grouped
    into per-user movie sequences. When multiple interactions have the same
    timestamp, the stable sort preserves their original order in the input.

    Args:
        df: DataFrame containing user IDs, movie IDs, and timestamps.

    Returns:
        A dictionary mapping each user ID to their chronological sequence
        of movie IDs.
    """
    df = df.sort_values(
        ["user_id", "timestamp"],
        kind="stable",
    )

    return (
        df.groupby("user_id")["movie_id"]
        .apply(list)
        .to_dict()
    )


def split_sequence(
    sequence: list[int],
) -> tuple[list[int], int, int]:
    """Split a user sequence into training, validation, and test data.

    The final two interactions are held out as the validation and test
    targets, respectively. All preceding interactions form the training
    history.

    Args:
        sequence: Chronologically ordered sequence of movie IDs.

    Returns:
        A tuple containing:
        - the training sequence,
        - the validation target,
        - the test target.
    """
    train = sequence[:-2]
    validation = sequence[-2]
    test = sequence[-1]

    return train, validation, test


def make_training_examples(
    sequence: list[int],
    max_sequence_length: int = 50,
) -> list[tuple[list[int], int]]:
    """Generate prefix-to-next-item training examples.

    Each example uses a prefix of the sequence as the input history and the
    next movie as the prediction target. Histories longer than
    ``max_sequence_length`` are truncated to their most recent interactions.

    Args:
        sequence: Chronologically ordered training sequence of movie IDs.
        max_sequence_length: Maximum number of recent interactions retained
            in an input history.

    Returns:
        A list of ``(history, target)`` pairs for next-item prediction.
    """
    examples = []

    for i in range(1, len(sequence)):
        history = sequence[:i]

        # truncate to max_sequence_length most recent entries
        if len(history) > max_sequence_length:
            history = history[-max_sequence_length:]

        target = sequence[i]
        examples.append((history, target))

    return examples


def make_validation_examples(
    sequences: dict[int, list[int]],
) -> list[tuple[list[int], int]]:
    """Create one validation next-item example for each user.

    For each user, the training sequence is used as the input history and
    the held-out validation interaction is used as the target.
    """
    examples = []
    for sequence in sequences.values():
        train_sequence, validation_target, _ = split_sequence(sequence)
        examples.append((train_sequence, validation_target))
    return examples

def make_test_examples(
    sequences: dict[int, list[int]],
) -> list[tuple[list[int], int]]:
    """Create one test next-item example for each user."""
    examples = []

    for sequence in sequences.values():
        history = sequence[:-1]
        target = sequence[-1]
        examples.append((history, target))

    return examples
