# 5. Experiments and Design Decisions

## 5.1 Experimental Methodology

The purpose of this phase was to investigate the effect of training hyperparameters and architectural components on sequential recommendation performance.

Experiments used MovieLens 100K and the validation ranking protocol described in [04-evaluation-and-baselines.md](04-evaluation-and-baselines.md).

The methodology followed these principles:

- Change one parameter or architectural component at a time where practical.
- Keep the validation candidate catalogue and ranking protocol consistent.
- Use validation loss for checkpoint selection.
- Record validation ranking metrics at every epoch.
- Use matched random seeds when comparing promising configurations.
- Reserve the held-out test set for final evaluation after model selection.

The experiment runner persists each experiment's configuration, training history, selected checkpoint, and summary metrics. Results are stored in `experiments/results/`; checkpoints are stored in `experiments/checkpoints/`.

The recorded results contain **38 experiment runs**. These include two baseline framework runs, initial parameter sweeps, matched-seed comparisons, and six architecture ablations.

## 5.2 Experimental Configuration

The initial Transformer reference configuration was:

| Parameter | Initial value |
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
| Random seed | 42 |

The selected Transformer-reference configuration after tuning was:

| Parameter | Selected value |
|---|---:|
| Maximum sequence length | 5 |
| Embedding dimension | 64 |
| Attention heads | 2 |
| Transformer layers | 1 |
| Dropout | 0.2 |
| Learning rate | 0.001 |
| Batch size | 128 |
| Training epochs | 3 |
| Optimizer | AdamW |

The final selected architecture was the no-attention variant. Attention-head and Transformer-layer settings remain part of the shared experiment configuration, but are not used by that architecture.

## 5.3 Sequence Length

The initial sweep compared sequence lengths 5, 10, 20, and 50 using seed 42, while holding the other baseline parameters fixed.

The three-seed comparison between lengths 5 and 20 was:

| Metric | Length 5 | Length 20 |
|---|---:|---:|
| Validation loss ↓ | 6.1030 ± 0.0301 | **6.0844 ± 0.0345** |
| Recall@5 ↑ | 0.1076 ± 0.0050 | **0.1083 ± 0.0065** |
| NDCG@5 ↑ | 0.0659 ± 0.0051 | **0.0672 ± 0.0052** |
| Recall@10 ↑ | **0.1783 ± 0.0042** | 0.1713 ± 0.0100 |
| NDCG@10 ↑ | **0.0885 ± 0.0045** | 0.0875 ± 0.0060 |
| Recall@20 ↑ | **0.2806 ± 0.0121** | 0.2686 ± 0.0130 |
| NDCG@20 ↑ | **0.1141 ± 0.0063** | 0.1120 ± 0.0066 |

Values are mean ± sample standard deviation across seeds 42, 21, and 123.

Length 20 achieved lower validation loss, but did not produce a consistent improvement in ranking metrics. Length 5 performed better on Recall@10, NDCG@10, Recall@20, and NDCG@20. Longer sequences also increased training time substantially.

**Decision:** retain maximum sequence length 5.

This experiment illustrates why validation loss alone is not a sufficient model-selection objective when the downstream task is ranking.

## 5.4 Embedding Dimension

The initial sweep compared embedding dimensions 32, 64, and 128.

A matched-seed comparison of dimensions 64 and 128 produced:

| Metric | Dimension 64 | Dimension 128 |
|---|---:|---:|
| Validation loss ↓ | 6.1030 ± 0.0301 | **6.0765 ± 0.0138** |
| Recall@5 ↑ | **0.1076 ± 0.0050** | 0.1022 ± 0.0016 |
| NDCG@5 ↑ | **0.0659 ± 0.0051** | 0.0639 ± 0.0031 |
| Recall@10 ↑ | **0.1783 ± 0.0042** | 0.1741 ± 0.0074 |
| NDCG@10 ↑ | **0.0885 ± 0.0045** | 0.0870 ± 0.0054 |
| Recall@20 ↑ | **0.2806 ± 0.0121** | 0.2781 ± 0.0090 |
| NDCG@20 ↑ | **0.1141 ± 0.0063** | 0.1132 ± 0.0058 |

Values are mean ± sample standard deviation across seeds 42, 21, and 123.

Dimension 128 achieved lower validation loss, but dimension 64 performed better on all six mean ranking metrics.

**Decision:** retain embedding dimension 64.

## 5.5 Attention Heads

The initial sweep compared one, two, and four attention heads.

A matched-seed comparison of one and two heads produced:

| Metric | 1 head | 2 heads |
|---|---:|---:|
| Validation loss ↓ | 6.1035 ± 0.0260 | **6.1030 ± 0.0301** |
| Recall@5 ↑ | **0.1111 ± 0.0082** | 0.1076 ± 0.0050 |
| NDCG@5 ↑ | **0.0683 ± 0.0051** | 0.0659 ± 0.0051 |
| Recall@10 ↑ | 0.1776 ± 0.0037 | **0.1783 ± 0.0043** |
| NDCG@10 ↑ | **0.0896 ± 0.0034** | 0.0885 ± 0.0045 |
| Recall@20 ↑ | 0.2735 ± 0.0126 | **0.2806 ± 0.0121** |
| NDCG@20 ↑ | 0.1137 ± 0.0058 | **0.1141 ± 0.0063** |

Values are mean ± sample standard deviation across seeds 42, 21, and 123.

One head performed better on some top-of-list metrics, while two heads performed better on Recall@10, Recall@20, and NDCG@20. Neither configuration demonstrated a consistent overall advantage.

**Decision:** retain two heads as the Transformer reference configuration. This is a pragmatic choice, not evidence that two heads are statistically superior.

## 5.6 Transformer Layers

The initial layer-count sweep compared one, two, and three Transformer layers using seed 42.

The one-layer model performed best on all six validation ranking metrics. The two-layer model achieved lower validation loss, but worse ranking results across all six metrics. The three-layer model also performed worse than the one-layer model and required substantially more training time.

**Decision:** retain one Transformer layer.

The result further demonstrates that lower validation loss does not necessarily imply better ranking performance.

## 5.7 Dropout

The initial sweep compared dropout values 0.0, 0.1, 0.2, and 0.3.

A matched-seed comparison of dropout 0.1 and 0.2 produced:

| Metric | Dropout 0.1 | Dropout 0.2 |
|---|---:|---:|
| Validation loss ↓ | 6.1030 ± 0.0301 | **6.1011 ± 0.0347** |
| Recall@5 ↑ | 0.1076 ± 0.0050 | **0.1104 ± 0.0011** |
| NDCG@5 ↑ | 0.0659 ± 0.0050 | **0.0703 ± 0.0005** |
| Recall@10 ↑ | 0.1783 ± 0.0071 | **0.1787 ± 0.0071** |
| NDCG@10 ↑ | 0.0885 ± 0.0045 | **0.0921 ± 0.0029** |
| Recall@20 ↑ | **0.2806 ± 0.0121** | 0.2760 ± 0.0138 |
| NDCG@20 ↑ | 0.1141 ± 0.0063 | **0.1166 ± 0.0047** |

Values are mean ± sample standard deviation across seeds 42, 21, and 123.

Dropout 0.2 performed better on five of the six mean ranking metrics. Dropout 0.1 retained a small advantage on Recall@20.

**Decision:** use dropout 0.2 for subsequent experiments.

## 5.8 Learning Rate

The initial sweep compared learning rates 0.0005, 0.001, 0.002, and 0.005, using dropout 0.2.

A matched-seed comparison of learning rates 0.001 and 0.002 produced:

| Metric | Learning rate 0.001 | Learning rate 0.002 |
|---|---:|---:|
| Validation loss ↓ | 6.1011 ± 0.0347 | **6.0669 ± 0.0322** |
| Recall@5 ↑ | **0.1104 ± 0.0011** | 0.1069 ± 0.0089 |
| NDCG@5 ↑ | **0.0703 ± 0.0005** | 0.0674 ± 0.0032 |
| Recall@10 ↑ | 0.1787 ± 0.0071 | **0.1815 ± 0.0108** |
| NDCG@10 ↑ | **0.0921 ± 0.0029** | 0.0914 ± 0.0046 |
| Recall@20 ↑ | 0.2760 ± 0.0138 | **0.2841 ± 0.0135** |
| NDCG@20 ↑ | 0.1166 ± 0.0047 | **0.1171 ± 0.0059** |

Values are mean ± sample standard deviation across seeds 42, 21, and 123.

Learning rate 0.002 achieved lower validation loss and better Recall@10, Recall@20, and NDCG@20. Learning rate 0.001 performed better on Recall@5, NDCG@5, and NDCG@10, with lower variability on Recall@5.

**Decision:** retain learning rate 0.001 because of its stronger and more consistent top-of-list performance.

## 5.9 Architecture Ablations

Three architectures were compared using the same embedding dimension, sequence length, dropout, learning rate, batch size, and training duration.

### Transformer

The reference architecture uses item embeddings, learned positional embeddings, a padding-aware Transformer encoder, and the representation at the final sequence position for next-item prediction.

### No positional embeddings

This variant removes learned positional embeddings while retaining the Transformer encoder.

It is not fully order-invariant: the encoder still operates on an ordered sequence of positions, and the model uses the final sequence position for prediction.

### No attention

This variant retains item and positional embeddings but removes the Transformer encoder.

It applies masked mean pooling over valid sequence positions, excluding padding tokens, to produce the representation used for next-item prediction.

### Three-seed validation comparison

| Metric | Full Transformer | No positional embeddings | No attention |
|---|---:|---:|---:|
| Validation loss ↓ | 6.1011 ± 0.0347 | 6.0990 ± 0.0096 | 6.1933 ± 0.0182 |
| Recall@5 ↑ | 0.1104 ± 0.0011 | 0.1111 ± 0.0059 | **0.1175 ± 0.0107** |
| NDCG@5 ↑ | 0.0703 ± 0.0005 | 0.0700 ± 0.0055 | **0.0758 ± 0.0057** |
| Recall@10 ↑ | 0.1787 ± 0.0071 | 0.1805 ± 0.0067 | **0.1837 ± 0.0032** |
| NDCG@10 ↑ | 0.0921 ± 0.0029 | 0.0923 ± 0.0058 | **0.0972 ± 0.0032** |
| Recall@20 ↑ | 0.2760 ± 0.0138 | **0.2834 ± 0.0059** | 0.2746 ± 0.0113 |
| NDCG@20 ↑ | 0.1166 ± 0.0047 | 0.1180 ± 0.0053 | **0.1201 ± 0.0053** |

Values are mean ± sample standard deviation across seeds 42, 21, and 123.

The no-positional variant performed better than the full Transformer on five of six mean ranking metrics, with a small disadvantage on NDCG@5.

The no-attention variant also performed better on five of six mean ranking metrics, with a disadvantage on Recall@20. Its validation loss was higher, however.

The no-attention experiments were substantially faster: approximately 14–20 seconds per run, compared with approximately 150–160 seconds for the full Transformer reference runs.

These are exploratory comparisons based on three seeds. The results do not establish statistical significance or prove that the simpler architecture is generally superior.

**Decision:** select the no-attention architecture as the final model candidate. It offers competitive validation ranking performance with substantially lower training cost.

## 5.10 Final Held-Out Evaluation

After hyperparameter selection and architecture ablations, the selected no-attention checkpoint was evaluated against the popularity baseline on the held-out test set.

Checkpoint:

```text
experiments/checkpoints/ablation-no-attention-seed-42.pt
```

Evaluation population:
- 943 total users.
- 940 warm-item test users.
- 3 cold-start test targets excluded.
- 1,678 warm-item candidates.
- Full-catalogue ranking with previously observed items excluded.
- Popularity computed from training interactions only.
- Macro-averaged Recall@K and NDCG@K.

| Metric | No attention | Popularity |
|---|---:|---:|
| Recall@5 | 0.0904 | 0.0585 |
| NDCG@5 | 0.0605 | 0.0364 |
| Recall@10 | 0.1468 | 0.0862 |
| NDCG@10 | 0.0785 | 0.0450 |
| Recall@20 | 0.2309 | 0.1266 |
| NDCG@20 | 0.0995 | 0.0552 |

The selected model outperformed popularity across all six reported metrics.

### Comparison with the Earlier Transformer Benchmark

| Metric | Earlier Transformer | Final no-attention model |
|---|---:|---:|
| Recall@5 | 0.0894 | 0.0904 |
| NDCG@5 | 0.0565 | 0.0605 |
| Recall@10 | 0.1574 | 0.1468 |
| NDCG@10 | 0.0781 | 0.0785 |
| Recall@20 | 0.2404 | 0.2309 |
| NDCG@20 | 0.0990 | 0.0995 |

This comparison is descriptive, not a perfectly controlled architecture comparison. The earlier Transformer benchmark used the original dropout 0.1 configuration and a different training run, whereas the selected model used dropout 0.2.

The final model's held-out results should therefore be interpreted as evidence that the selected recommender beats popularity under the evaluation protocol, not as proof that removing attention caused an improvement over the earlier Transformer.

## 5.11 Experimental Tracking and Reproducibility

The experiment framework records:

- Experiment name and architecture.
- Random seed.
- Model and training hyperparameters.
- Per-epoch training and validation loss.
- Per-epoch validation ranking metrics.
- Best checkpoint epoch and validation loss.
- Total experiment duration.
- Checkpoint path.

Each experiment has its own configuration and history files. A cumulative
CSV records experiment-level results.

The baseline framework was run again with the same seed and configuration.
The `baseline-framework-v2` run reproduced the original baseline training
trajectory and validation ranking metrics.

The project also completed clean-environment verification using a fresh
virtual environment. The documented installation workflow was exercised,
and the test suite, Ruff lint checks, formatting checks, and held-out
evaluation completed successfully.

This verifies the documented workflow in the tested clean Python
environment. It does not establish bit-for-bit reproducibility across
different hardware, operating systems, or library versions.

## 5.12 Limitations and Future Work

The experiments have several limitations:

- MovieLens ratings are treated as unweighted interactions rather than
  explicit preference labels.
- The dataset is relatively small and may not represent larger-scale
  recommendation workloads.
- Most parameter sweeps began with a single seed; matched comparisons
  used three seeds.
- Three seeds provide limited evidence about variability and do not
  establish statistical significance.
- The selected no-attention architecture was chosen based on validation
  performance and efficiency, but its final test result comes from one
  selected seed.
- The earlier Transformer and final no-attention test results are not a
  perfectly controlled comparison.
- No user or item metadata, content features, or contextual signals are
  incorporated.

Clean-environment installation and evaluation have been verified, but
the scope of verification is limited to the tested environment and
workflow. Reproducibility across different hardware and software
environments remains an open question.

Potential future work includes:

- Repeating final-model evaluation across multiple seeds.
- Evaluating on a larger recommendation dataset.
- Exploring richer interaction signals and item metadata.
- Comparing additional pooling and sequence-aggregation strategies.
- Investigating cold-start recommendation and recommendation diversity.

## 5.13 Summary of Design Decisions

| Component | Decision | Reason |
|---|---|---|
| Maximum sequence length | 5 | Better overall ranking balance and lower cost than longer histories |
| Embedding dimension | 64 | Better mean ranking metrics than dimension 128 |
| Attention heads | 2 | Balanced reference configuration; no decisive overall winner |
| Transformer layers | 1 | Best ranking metrics among tested layer counts |
| Dropout | 0.2 | Better on five of six mean ranking metrics than 0.1 |
| Learning rate | 0.001 | Stronger top-of-list metrics and lower Recall@5 variability |
| Final architecture | No attention | Competitive ranking performance and much lower training cost |
| Checkpoint selection | Validation loss | Consistent checkpoint-selection rule used by the experiment framework |
| Final evaluation | Held-out warm-item ranking | Keeps test data separate from hyperparameter selection |
