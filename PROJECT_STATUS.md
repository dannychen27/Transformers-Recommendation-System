# Project Status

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

### Model architectures
- [x] Implement item embeddings
- [x] Implement positional embeddings
- [x] Implement padding-aware Transformer encoder
- [x] Implement no-positional-embedding ablation
- [x] Implement no-attention masked-mean-pooling ablation
- [x] Produce next-item prediction logits
- [x] Add model unit tests
- [x] Determine causal masking requirements for the prediction objective

### Training and checkpointing
- [x] Implement training and validation loops
- [x] Add best-model selection using validation loss
- [x] Track training and validation loss
- [x] Add tiny-batch overfitting experiment
- [x] Verify successful overfitting
- [x] Add persistent model checkpoint saving/loading
- [x] Persist architecture information in checkpoints
- [x] Support legacy checkpoint architecture inference

### Evaluation
- [x] Implement popularity baseline
- [x] Implement Recall@K and NDCG@K
- [x] Define candidate-item construction and ranking evaluation protocol
- [x] Implement full-catalogue validation ranking evaluation
- [x] Evaluate on held-out test data
- [x] Compare recommender against popularity baseline

### Experiments
- [x] Establish reproducible experiment configurations
- [x] Implement experiment runner and result persistence
- [x] Tune maximum sequence length
- [x] Tune embedding dimension
- [x] Evaluate attention-head configurations
- [x] Evaluate Transformer layer counts
- [x] Evaluate dropout configurations
- [x] Evaluate learning-rate configurations
- [x] Run architecture ablation experiments
- [x] Compare promising configurations across multiple seeds
- [x] Select final model candidate using validation results

### Documentation and reproducibility
- [x] Document final architecture and design decisions
- [x] Record experimental configurations and results
- [x] Document held-out evaluation results
- [x] Update README and project documentation
- [x] Verify reproducibility from a clean environment

## Final Held-Out Benchmark

**Dataset:** MovieLens 100K

**Selected checkpoint:** `experiments/checkpoints/ablation-no-attention-seed-42.pt`

**Selected architecture:** Item embeddings + positional embeddings + masked mean pooling. This model does not contain a Transformer encoder or self-attention.

**Evaluation protocol:**
- 943 total users
- 940 warm-item test users
- 3 cold-start test targets excluded
- 1,678 warm-item candidates
- Full-catalog ranking with previously observed items excluded
- Popularity scores calculated from training interactions
- Macro-averaged Recall@K and NDCG@K

| Metric | No attention | Popularity |
|---|---:|---:|
| Recall@5 | 0.0904 | 0.0585 |
| NDCG@5 | 0.0605 | 0.0364 |
| Recall@10 | 0.1468 | 0.0862 |
| NDCG@10 | 0.0785 | 0.0450 |
| Recall@20 | 0.2309 | 0.1266 |
| NDCG@20 | 0.0995 | 0.0552 |

The selected recommender outperformed popularity across all six reported ranking metrics.

The earlier Transformer benchmark is documented separately in [the experiment report](documentation/05-experiments-and-design-decisions.md). Its comparison with the final model is descriptive rather than a controlled architecture comparison.

## Validation and Code Quality

Latest recorded checks:
- 147 tests passing
- Ruff lint checks passing
- Ruff formatting checks passing
- Final held-out evaluation completed

The experiment records contain 38 runs, including baseline, hyperparameter, matched-seed, and architecture-ablation experiments.

## Phase 7 Progress: Final Project Completion and Portfolio Readiness

### Completed

- [x] Review and merge the Phase 5 implementation into `main`
- [x] Verify the repository state after merging
- [x] Document the recommendation pipeline and final evaluation results
- [x] Add the architecture diagram to the README
- [x] Verify README installation, training, evaluation, and testing instructions
- [x] Review end-to-end workflows covering data loading, training,
      checkpoint persistence, checkpoint loading, and evaluation
- [x] Identify and address meaningful integration-test gaps and failure cases
- [x] Add project metadata and declare runtime dependencies
- [x] Make generated artifact ignore rules self-contained
- [x] Review repository organization and generated-file handling
- [x] Verify the complete test suite and code-quality checks

### Remaining

- [x] Confirm GitHub Actions checks pass for the latest pushed commits
- [ ] Write 2–3 resume bullets describing the project
- [ ] Prepare an explanation of architectural choices and model-selection results
- [ ] Prepare to discuss experimental methodology, evaluation limitations,
      and reproducibility in technical interviews
- [ ] Add the project to relevant portfolio and job-application materials

### Engineering Completion

The core recommendation system, experiment framework, final held-out
evaluation, checkpoint persistence, integration tests, package metadata,
and repository hygiene work are complete.

The latest recorded local verification includes 147 passing tests,
successful Ruff lint and formatting checks, successful editable package
installation, and a clean `pip check`.

The remaining engineering verification item is to confirm that GitHub
Actions has passed for the latest pushed commits. Career-facing
preparation remains part of Phase 7.

## Current Phase

**Phase 7: Final Project Completion and Portfolio Readiness**

The core implementation and engineering verification work are complete.
The project has documented architecture decisions, experimental results,
and held-out evaluation. Integration coverage, package metadata, and
repository hygiene have also been addressed.

The remaining work focuses on confirming CI for the latest commits and
preparing the project for resume, portfolio, and technical-interview use.

Phases 8–10 are optional extensions, not prerequisites for completing
the current project scope.
