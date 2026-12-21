# 2. Transformer Architecture

## 2.1 Item Embeddings

Each movie is represented by a learnable embedding vector.

Given an input sequence of movie IDs,

$$
X = [x_1, x_2, \ldots, x_T],
$$

the item embedding layer maps each movie ID to a vector in a $d$-dimensional space:

$$
E_{\text{item}}(X) \in \mathbb{R}^{T \times d}.
$$

The embedding layer uses `padding_idx=0`, reserving item ID $0$ for padding.

## 2.2 Positional Embeddings

Self-attention does not inherently encode the order of interactions. Learned positional embeddings provide the model with information about each item's position in the input sequence.

For each position $t$, the model adds an item embedding and a positional embedding:

$$
h_t^{(0)} = e_t + p_t.
$$

Here, $e_t$ is the item embedding and $p_t$ is the learned positional embedding.

The implementation uses absolute positional embeddings with a maximum sequence length of `MAX_SEQUENCE_LENGTH`.

## 2.3 Transformer Encoder

The combined embeddings are passed through a stack of Transformer encoder layers.

Each layer applies multi-head self-attention and a feed-forward network, with residual connections and normalization handled by PyTorch's `TransformerEncoderLayer`.

The encoder uses `batch_first=True`, so its input and output tensors follow the shape:

$$
(B, T, d),
$$

where $B$ is the batch size, $T$ is the sequence length, and $d$ is the embedding dimension.

## 2.4 Padding Mask

Input sequences are left-padded with item ID $0$ to obtain a fixed sequence length.

The model constructs a padding mask:

$$
M_{b,t} =
\begin{cases}
\text{True}, & x_{b,t} = 0,\\
\text{False}, & \text{otherwise}.
\end{cases}
$$

This mask is passed to the Transformer encoder as `src_key_padding_mask`, preventing padded positions from being used as attention keys.

## 2.5 Next-Item Prediction

The model uses the encoder output at the final sequence position as the representation of the user's interaction history.

Because sequences are left-padded, the final position contains the most recent real interaction, assuming the input history is nonempty.

Let $h_T$ denote this final hidden representation. A linear output layer projects it into a vector of item prediction logits:

$$
z = W h_T + b,
$$

where the output dimension equals the number of items, including the padding token.

The resulting logits are used for next-item prediction with cross-entropy loss.

## 2.6 Why the Encoder Does Not Use a Causal Mask

The current training objective constructs one input example for each prefix of a user's interaction history.

For a sequence

$$
[x_1, x_2, \ldots, x_T],
$$

the model receives a prefix as input and predicts the next item, which is excluded from that input.

Consequently, the final position can attend to every item in the supplied history without accessing the prediction target or any future interaction.

A causal attention mask is therefore unnecessary for this final-position prediction objective.

A causal mask would be needed if the model were instead trained to make next-item predictions at every sequence position in parallel.

## 2.7 Architecture Configurations and Final Model

The following configuration describes the Transformer reference
architecture used in the hyperparameter and architecture experiments.

| Parameter | Value |
|---|---:|
| Maximum sequence length | 5 |
| Embedding dimension | 64 |
| Attention heads | 2 |
| Transformer encoder layers | 1 |
| Dropout | 0.1 |
| Padding token | 0 |
| Output | Next-item prediction logits |

The selected final model is the no-attention architecture, not this
Transformer encoder. It retains item embeddings and positional embeddings,
but replaces the Transformer encoder with masked mean pooling over valid
(non-padding) sequence positions.

The final model uses embedding dimension 64, maximum sequence length 5,
and dropout 0.2. Attention-head and Transformer-layer settings do not
affect this model because it does not contain self-attention.

See [05-experiments-and-design-decisions.md](05-experiments-and-design-decisions.md)
for the experimental results and model-selection rationale.
