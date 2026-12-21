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

## Phase 2: Model Architectures
- [x] Implement item embeddings
- [x] Implement positional embeddings
- [x] Implement padding-aware Transformer encoder
- [x] Produce next-item prediction logits
- [x] Add model unit tests
- [x] Strengthen model behavior tests
- [x] Implement no-positional-embedding architecture ablation
- [x] Implement no-attention masked-mean-pooling ablation

**Completion criteria:**
- Input/output tensor shapes are correct.
- Padding is handled correctly.
- Positional information is tested.
- Gradients propagate through the models.
- Next-item predictions use only the supplied interaction history.

## Phase 3: Training and Optimization
- [x] Implement training and validation loops
- [x] Implement best-model selection using validation loss
- [x] Track training and validation loss
- [x] Create tiny-batch overfitting experiment
- [x] Verify successful overfitting
- [x] Implement persistent checkpoint saving/loading
- [x] Persist model architecture in checkpoints
- [x] Support legacy checkpoint architecture inference

**Completion criteria:**
- Training loss decreases on a small fixed dataset.
- Validation is performed independently of training.
- Best model can be saved and restored.

## Phase 4: Evaluation and Baselines
- [x] Implement popularity baseline
- [x] Implement Recall@K and NDCG@K
- [x] Define candidate-item construction and ranking evaluation protocol
- [x] Implement full-catalogue validation ranking
- [x] Evaluate on held-out test data
- [x] Compare recommender against popularity baseline

**Completion criteria:**
- Evaluation uses held-out interactions.
- Ranking metrics are calculated correctly.
- Model and baseline use the same evaluation protocol.

## Phase 5: Hyperparameter Tuning and Ablation Studies
- [x] Establish controlled experiment configurations
- [x] Implement experiment runner and result persistence
- [x] Tune maximum sequence length
- [x] Tune embedding dimension
- [x] Tune attention-head configurations
- [x] Tune Transformer layer counts
- [x] Evaluate dropout configurations
- [x] Evaluate learning-rate configurations
- [x] Run architecture ablation experiments
- [x] Compare selected configurations across multiple seeds
- [x] Select a final model candidate using validation results

**Completion criteria:**
- Experiments use documented configurations.
- Changes are compared against a consistent evaluation protocol.
- Results and conclusions are recorded.

## Phase 6: Final Results and Reproducibility
- [x] Document final architecture and design decisions
- [x] Record final experimental configurations
- [x] Document held-out evaluation results
- [x] Verify reproducibility from a clean environment
- [x] Finalize README and project documentation

**Completion criteria:**
- A developer can reproduce the training and evaluation workflow.
- Final results are documented with their configurations.
- Project limitations and future improvements are identified.

The clean-environment installation, test suite, lint, formatting, and held-out evaluation checks passed in a fresh virtual environment.
