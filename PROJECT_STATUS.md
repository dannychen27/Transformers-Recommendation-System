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
- [ ] Add positional embeddings
- [ ] Add padding-aware Transformer encoder
- [ ] Produce next-item prediction logits
- [ ] Add model unit tests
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
- [ ] Implement popularity baseline
- [ ] Implement Recall@K
- [ ] Implement NDCG@K
- [ ] Compare Transformer against baseline
- [ ] Evaluate on held-out test set using ranking metrics

### Experiments
- [ ] Tune sequence length
- [ ] Tune Transformer architecture
- [ ] Run ablation experiments
- [ ] Document final results
