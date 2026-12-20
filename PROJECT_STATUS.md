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
- [ ] Implement popularity baseline
- [ ] Implement Recall@K
- [ ] Implement NDCG@K
- [ ] Define candidate-item construction and ranking evaluation protocol
- [ ] Evaluate on held-out test data
- [ ] Compare Transformer against popularity baseline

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
