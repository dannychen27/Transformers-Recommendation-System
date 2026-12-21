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

## Phase 7: Final Project Completion and Portfolio Readiness

**Priority:** High

The core recommendation system, experimental framework, and clean-environment reproducibility checks are complete. This phase focuses on final verification and preparing the repository for portfolio presentation.

### 7.1 Pull Request and Integration Verification

- [x] Review the completed Phase 5 pull request.
- [x] Confirm CI checks passed for the completed Phase 5 pull request.
- [ ] Confirm GitHub Actions checks pass for the latest pushed commits.
- [x] Merge the pull request into `main`.
- [x] Review end-to-end workflows covering data loading, training, checkpoint persistence, checkpoint loading, and evaluation.
- [x] Identify and address meaningful integration-test gaps and failure cases.
- [x] Verify the final repository state after merging.

### 7.2 Portfolio Presentation

- [x] Add a clear architecture diagram.
- [x] Document the recommendation pipeline.
- [x] Present experimental methodology and architectural design decisions.
- [x] Clearly present final evaluation results against the popularity baseline.
- [x] Verify README setup, training, and evaluation instructions.
- [x] Review repository organization, project metadata, dependencies, and generated-file handling.
- [ ] Complete a final public-facing repository review.

### 7.3 Job Application Preparation

- [ ] Write 2–3 resume bullets describing the project and its technical contributions.
- [ ] Prepare an explanation of architectural choices and model-selection results.
- [ ] Prepare to discuss experimental methodology, evaluation limitations, and reproducibility in technical interviews.
- [ ] Add the completed project to relevant portfolio and job-application materials.

### 7.4 Project Completion Criteria

- [x] The Phase 5 work is merged into `main`.
- [x] Important end-to-end workflows have been reviewed.
- [x] Documentation accurately reflects the final implementation.
- [ ] The repository has passed a final public-facing portfolio review.

Once these criteria are satisfied, consider the current project scope complete. Additional features should be treated as optional extensions rather than prerequisites.

---

## Phase 8: Comparative Recommendation Model Architectures

**Priority:** Optional — Future Research

Expand the existing architecture ablation study into a broader comparison of neural architectures for sequential recommendation.

The current project compares architectural components within the Transformer family and selects a lightweight mean-pooling model. Future experiments can investigate entirely different model families.

### 8.1 Candidate Architectures

- [ ] **MLP:** Establish a feedforward neural-network baseline using user-history representations.
- [ ] **CNN (Caser):** Investigate local sequential patterns using convolutional layers.
- [ ] **GRU (GRU4Rec):** Explore recurrent sequence modelling for next-item recommendation.
- [ ] **LSTM:** Compare recurrent architectures for modelling sequential dependencies.
- [ ] **Transformer (SASRec):** Compare against an established self-attention-based sequential recommendation architecture.
- [ ] **VAE (Mult-VAE):** Explore latent-variable collaborative filtering as a complementary recommendation approach.
- [x] **Masked mean pooling:** Retain the existing selected architecture as a lightweight reference baseline.

### 8.2 Comparative Evaluation

Where architectures support a comparable evaluation protocol:

- [ ] Use consistent dataset splits and candidate-item catalogues.
- [ ] Use consistent Recall@K and NDCG@K evaluation.
- [ ] Compare promising configurations across multiple random seeds.
- [ ] Compare training and inference time.
- [ ] Compare model parameter counts and computational complexity.
- [ ] Document architectural tradeoffs and experimental limitations.

**Important:** Mult-VAE is primarily a collaborative-filtering approach rather than a sequential next-item architecture. Its evaluation protocol may need to be treated separately.

### 8.3 Research Objective

Investigate whether different neural architecture families offer meaningful improvements in recommendation quality, computational efficiency, or generalization.

The goal is not necessarily to find the most complex architecture, but to identify the best tradeoff between recommendation performance and computational cost.

---

## Phase 9: Model Deployment and Recommendation Demo

**Priority:** Optional — Future Product Extension

Explore turning the trained recommendation model into an interactive application.

- [ ] Build an inference API using FastAPI.
- [ ] Implement model loading and recommendation inference independently of the training pipeline.
- [ ] Create a recommendation demo that accepts a user ID and returns ranked item recommendations.
- [ ] Build a lightweight web interface for exploring recommendations.
- [ ] Document inference requirements and deployment instructions.

---

## Phase 10: Further Research Directions

**Priority:** Optional — Long-Term Exploration

Potential directions for expanding the recommendation system:

- [ ] Investigate cold-start recommendation strategies for new users and items.
- [ ] Explore hybrid recommendation systems combining collaborative filtering and sequential modelling.
- [ ] Evaluate on additional datasets beyond MovieLens 100K.
- [ ] Incorporate richer interaction signals, item metadata, or content features.
- [ ] Investigate recommendation diversity and catalogue coverage alongside ranking accuracy.
- [ ] Explore more sophisticated sequence aggregation and representation-learning approaches.

These extensions are independent research opportunities and are not required for the completion of the current project.
