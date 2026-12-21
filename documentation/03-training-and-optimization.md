# 3. Training and Optimization

## 3.1 Training Objective

The model is trained as a next-item prediction task.

Given a user's interaction history $X$ and its corresponding next item $y$, the model produces a vector of logits:

$$
z = f_\theta(X),
$$

where $f_\theta$ represents the Transformer recommender parameterized by $\theta$.

The training objective is categorical cross-entropy:

$$
\mathcal{L}(y, z)
=
-\log\left(
\frac{\exp(z_y)}
{\sum_{j=0}^{N-1}\exp(z_j)}
\right),
$$

where $N$ is the number of item classes, including the padding token.

## 3.2 Optimizer

The model uses AdamW to update its trainable parameters.

Current configuration:

| Parameter | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Batch size | 128 |
| Epochs | 3 |

These are initial experimental settings rather than tuned values.

## 3.3 Training Step

Each training step performs the following operations:

1. Set the model to training mode.
2. Clear gradients from the previous optimization step.
3. Compute prediction logits.
4. Calculate cross-entropy loss.
5. Backpropagate the loss.
6. Update model parameters using the optimizer.

The implementation is contained in `src/recommender/training/train.py`.

## 3.4 Training Loop

The training loop iterates over batches supplied by a PyTorch `DataLoader`.

Training examples are shuffled between epochs to reduce dependence on their original ordering.

The epoch loss is calculated as an example-weighted average:

$$
\mathcal{L}_{\text{epoch}}
=
\frac{1}{M}
\sum_{i=1}^{M}\mathcal{L}_i,
$$

where $M$ is the number of training examples.

Weighting by batch size ensures that a smaller final batch contributes proportionally to the epoch loss.

## 3.5 Validation

After each training epoch, the model is evaluated on the validation dataset.

Validation uses:

- `model.eval()` to disable training-specific behavior such as dropout.
- `torch.no_grad()` to avoid gradient computation.
- Cross-entropy loss to measure next-item prediction performance.

The validation dataset contains one prediction example per user, using the user's training history to predict their next interaction.

## 3.6 Best-Model Selection

The training script tracks the lowest validation loss observed during training.

Whenever validation loss improves, the model's state dictionary is cloned and retained in memory.

After training, the model restores the best-performing state before test evaluation.

This prevents the final epoch from automatically being treated as the best model.

## 3.7 Tiny-Batch Overfitting Experiment

The project includes `scripts/overfit_tiny.py`, which repeatedly trains
on a fixed batch of 16 examples.

The model successfully overfit the fixed batch. Recorded loss decreased
from approximately 7.6100 to 0.0068 over 200 optimization steps.

This verifies that the model and optimization pipeline can learn a small
fixed dataset. It is a focused sanity check, not evidence of
generalization performance.

## 3.8 Checkpointing

The project implements persistent model checkpoint saving and loading.

Checkpoints preserve model state and architecture information needed to
reconstruct the corresponding recommender. The loading utilities also
support architecture inference for legacy checkpoints that predate the
stored architecture metadata.

The training and experiment workflows save checkpoints so trained models
can be restored independently of the original training process.

Generated experiment checkpoints are stored under
`experiments/checkpoints/` and excluded from version control.

The selected final evaluation checkpoint is:

`experiments/checkpoints/ablation-no-attention-seed-42.pt`

Checkpoint persistence and reconstruction are covered by unit and
integration tests, including an end-to-end checkpoint-to-ranking test.
