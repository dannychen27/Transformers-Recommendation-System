# Technical Notes

## 1. Data Pipeline

### 1.1 Interaction Representation

The project uses the MovieLens 100K dataset, loaded from `data/raw/ml-100k/u.data`.

Each record contains:
- `user_id`: identifier for the user.
- `movie_id`: identifier for the movie.
- `rating`: the user's rating.
- `timestamp`: when the interaction occurred.

The current preprocessing pipeline treats each recorded rating as an interaction. It uses movie IDs and timestamps to construct user histories; numerical rating values are not currently used.

Consequently, the model predicts the next movie in a user's interaction sequence rather than predicting a numerical rating.

### 1.2 Chronological User Sequences

The function `build_user_sequences()` sorts interactions by `user_id` and `timestamp`, using a stable sort, before grouping movie IDs by user.

This produces chronological interaction sequences:

$$
S_u = [i_1, i_2, \ldots, i_n]
$$

Here, each \(i_j\) represents a movie interaction, ordered from earliest to latest.

A stable sort preserves the original input order when multiple interactions have identical timestamps.

### 1.3 Temporal Train/Validation/Test Split

The function `split_sequence()` reserves the final two interactions of each user's sequence for validation and testing.

For example, given:

$$
S_u = [i_1, i_2, i_3, i_4, i_5]
$$

the split is:

| Partition | Contents |
|---|---|
| Training | $[i_1, i_2, i_3]$ |
| Validation target | $i_4$ |
| Test target | $i_5$ |

This preserves chronological ordering and ensures that validation and test targets occur after the training history.

The implementation does not explicitly validate minimum sequence length.

### 1.4 Prefix-Based Training Examples

Training examples are generated from each user's training sequence using `make_training_examples()`.

For a training sequence:

$$
S = [i_1, i_2, i_3, i_4]
$$

the generated examples are:

| Input history | Prediction target |
|---|---|
| $[i_1]$ | $i_2$ |
| $[i_1, i_2]$ | $i_3$ |
| $[i_1, i_2, i_3]$ | $i_4$ |

Each example uses only interactions preceding its target. This creates multiple next-item prediction examples from a single user's training history.

When a history exceeds `MAX_SEQUENCE_LENGTH`, only its most recent interactions are retained.

### 1.5 Padding and Truncation

`SequenceDataset` converts each history into a fixed-length tensor.

The implementation uses:
- **Left padding:** shorter histories are padded at the beginning.
- **Padding token:** movie ID `0` is reserved for padding.
- **Truncation:** longer histories retain their most recent interactions.
- **Tensor type:** inputs and targets use `torch.long`.

For example, with a maximum sequence length of five:

$$
[12, 18, 25] \longrightarrow [0, 0, 12, 18, 25]
$$

Left padding keeps the most recent interaction in the final tensor position, which is important because the Transformer uses that position to produce its next-item prediction.

The configured maximum sequence length is currently five. This is an experimental configuration, not an established optimal history length.
