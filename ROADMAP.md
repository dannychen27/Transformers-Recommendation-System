# Project Roadmap

## Phase 1: Data Pipeline and Preprocessing
- [x] Load MovieLens 100K interaction data
- [x] Build chronological user interaction sequences
- [x] Create temporal train/validation/test splits
- [x] Generate prefix-based next-item training examples
- [x] Implement padded and truncated PyTorch Dataset
- [x] Add DataLoader batching
- [x] Test preprocessing and dataset behavior

**Completion criteria:**
- Temporal splits preserve chronological ordering.
- Training examples exclude their prediction targets.
- Padding and truncation behave correctly.

## Phase 2: Transformer Architecture
- [x] Implement item embeddings
- [x] Implement positional embeddings
- [x] Implement padding-aware Transformer encoder
- [x] Produce next-item prediction logits
- [x] Add basic model unit tests
- [x] Strengthen model behavior tests

**Completion criteria:**
- Input/output tensor shapes are correct.
- Padding is handled correctly.
- Positional information contributes to representations.
- Gradients propagate through the model.
- Next-item predictions use only the supplied interaction history.

## Phase 3: Training and Optimization
- [x] Implement individual training step
- [x] Implement training loop
- [x] Add validation
- [x] Implement best-model selection using validation loss
- [x] Track training and validation loss
- [x] Create tiny-batch overfitting experiment
- [x] Verify successful overfitting
- [x] Implement persistent checkpoint saving/loading

**Completion criteria:**
- Training loss decreases on a small fixed dataset.
- Validation is performed independently of training.
- Best model can be saved and restored.

## Phase 4: Evaluation and Baselines
- [ ] Implement popularity baseline
- [ ] Implement Recall@K
- [ ] Implement NDCG@K
- [ ] Define candidate-item construction and ranking evaluation protocol
- [ ] Evaluate on held-out test data
- [ ] Compare Transformer against popularity baseline

**Completion criteria:**
- Evaluation uses held-out interactions.
- Ranking metrics are calculated correctly.
- Model and baseline use the same evaluation protocol.

## Phase 5: Hyperparameter Tuning and Ablation Studies
- [ ] Tune maximum sequence length
- [ ] Tune embedding dimension
- [ ] Tune number of attention heads and Transformer layers
- [ ] Evaluate dropout configurations
- [ ] Run ablation experiments

**Completion criteria:**
- Experiments use documented configurations.
- Changes are compared against a consistent baseline.
- Results and conclusions are recorded.

## Phase 6: Final Results and Reproducibility
- [ ] Document final architecture and design decisions
- [ ] Record final experimental configurations
- [ ] Document evaluation results
- [ ] Verify reproducibility from a clean environment
- [ ] Finalize README and project documentation

**Completion criteria:**
- A developer can reproduce the training and evaluation workflow.
- Final results are documented with their configurations.
- Project limitations and future improvements are identified.
