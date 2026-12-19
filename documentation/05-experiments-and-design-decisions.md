# 5. Experiments and Design Decisions

## 5.1 Experimental Configuration

The project currently uses the following initial configuration:

| Parameter | Value |
|---|---:|
| Maximum sequence length | 5 |
| Embedding dimension | 64 |
| Attention heads | 2 |
| Transformer layers | 1 |
| Dropout | 0.1 |
| Learning rate | 0.001 |
| Batch size | 128 |
| Training epochs | 3 |
| Optimizer | AdamW |

These values establish an initial working configuration. They have not yet been systematically optimized.

## 5.2 Sequence Length

The maximum sequence length determines how many recent interactions the model can consider.

Longer histories provide more behavioral context but increase computational requirements.

Shorter histories reduce computational cost but may discard useful information.

The current value of 5 is an initial experimental choice.

Future experiments should compare multiple sequence lengths while keeping other configuration parameters fixed.

## 5.3 Model Capacity

The embedding dimension, number of attention heads, and number of Transformer layers determine the model's representational capacity.

Increasing model capacity may improve the model's ability to capture sequential patterns, but can also increase training cost and overfitting risk.

These parameters should be tuned systematically rather than changed simultaneously without a controlled comparison.

## 5.4 Padding and Positional Information

The dataset uses left-padding so that the most recent interaction occupies the final sequence position.

This makes final-position pooling straightforward.

However, learned absolute positional embeddings mean that an interaction can receive a different positional representation depending on the amount of padding preceding it.

This is a design tradeoff worth investigating against alternative positional representations or padding strategies.

## 5.5 Attention Masking

The current architecture uses a padding mask but does not use a causal attention mask.

This is intentional: each training example contains only the historical prefix, and the model predicts an item excluded from that prefix.

The final position can therefore attend to every supplied historical interaction without observing future interactions.

A causal mask may become necessary if the training objective changes to predict next items at every position in parallel.

## 5.6 Ablation Studies

Ablation experiments should isolate the contribution of individual architectural components.

Potential experiments include:

- Removing positional embeddings.
- Varying the number of Transformer layers.
- Varying the embedding dimension.
- Comparing different maximum sequence lengths.
- Comparing different dropout values.
- Comparing alternative pooling strategies.

Each experiment should modify a controlled part of the architecture while keeping the evaluation protocol consistent.

## 5.7 Experimental Record

For each experiment, record:

| Field | Description |
|---|---|
| Experiment ID | Unique experiment identifier |
| Configuration | Model and training hyperparameters |
| Modification | What changed from the baseline |
| Evaluation metrics | Validation and test results |
| Observation | What the results indicate |
| Conclusion | Whether the modification is worth retaining |

## 5.8 Limitations

The current implementation has several limitations:

- MovieLens ratings are treated as unweighted interactions rather than explicit preference labels.
- The current sequence length is small and has not been tuned.
- The model has not yet been compared against a popularity baseline.
- Ranking metrics and the candidate-item evaluation protocol remain outstanding.
- Persistent model checkpointing has not yet been implemented.
- The effectiveness of the architecture has not yet been established through controlled ablation experiments.

These limitations define the next stages of experimentation and evaluation.
