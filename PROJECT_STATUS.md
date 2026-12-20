## Project Checklist

### Setup
- [x] Set up Python project structure
- [x] Configure PyTorch and project dependencies
- [x] Add editable package installation
- [x] Add Git ignore rules

### Data preprocessing
- [x] Load MovieLens 100K interaction data
- [x] Build chronological user interaction sequences
- [x] Create temporal train/validation/test splits
- [x] Generate prefix-based next-item training examples
- [x] Add padded and truncated PyTorch Dataset
- [x] Add DataLoader batching
- [x] Add unit tests for preprocessing and dataset behavior

### Transformer model
- [x] Implement item embeddings
- [x] Implement positional embeddings
- [x] Implement padding-aware Transformer encoder
- [x] Produce next-item prediction logits
- [x] Add model unit tests
- [x] Strengthen model behavior tests
- [x] Determine causal masking requirements for the prediction objective

### Training
- [x] Implement individual training step
- [x] Implement training loop
- [x] Add validation
- [x] Add best-model selection using validation loss
- [x] Track training/validation loss
- [x] Add tiny-batch overfitting experiment
- [x] Verify successful overfitting
- [x] Add persistent model checkpoint saving/loading

### Evaluation
- [x] Implement popularity baseline
- [x] Implement Recall@K
- [x] Implement NDCG@K
- [x] Define candidate-item construction and ranking evaluation protocol
- [x] Evaluate on held-out test data
- [x] Compare Transformer against popularity baseline

### Experiments
- [ ] Tune maximum sequence length
- [ ] Tune embedding dimension
- [ ] Tune number of attention heads and Transformer layers
- [ ] Evaluate dropout configurations
- [ ] Run ablation experiments

### Final Results and Reproducibility
- [ ] Document final architecture and design decisions
- [ ] Record final experimental configurations
- [ ] Document evaluation results
- [ ] Verify reproducibility from a clean environment
- [ ] Finalize README and project documentation

## Current Benchmark

**Dataset:** MovieLens 100K

**Evaluation protocol:**
- 943 total users
- 940 warm-item test users
- 3 cold-start test targets excluded from warm-item evaluation
- 1,678 warm-item candidates
- Full-catalog ranking with previously observed items excluded
- Popularity scores calculated from raw training interactions
- Macro-averaged Recall@K and NDCG@K

| Metric | Transformer | Popularity |
|---|---:|---:|
| Recall@5 | 0.0894 | 0.0585 |
| NDCG@5 | 0.0565 | 0.0364 |
| Recall@10 | 0.1574 | 0.0862 |
| NDCG@10 | 0.0781 | 0.0450 |
| Recall@20 | 0.2404 | 0.1266 |
| NDCG@20 | 0.0990 | 0.0552 |

The Transformer outperforms the popularity baseline across all six reported ranking metrics.

**Validation status:**
- 70 tests passing
- Ruff lint checks passing
- Ruff formatting checks passing
- Held-out evaluation successfully reproduced

## Current Phase

**Phase 5: Hyperparameter Tuning and Ablation Studies**

Next priorities:
1. Establish controlled validation-based experiments.
2. Tune maximum sequence length and embedding dimension.
3. Evaluate attention heads, Transformer layers, and dropout.
4. Run ablation experiments and document their results.

The existing held-out test benchmark should remain untouched during hyperparameter selection.
