# Transformers Recommendation System

A PyTorch sequential recommendation project using MovieLens 100K. The project investigates Transformer-based next-item recommendation, compares architectural alternatives, and evaluates the selected recommender against a popularity baseline.

The experiments produced an interesting result: a simpler neural recommender using item embeddings, positional embeddings, and masked mean pooling achieved competitive validation ranking performance, with recorded training runs taking approximately 14–20 seconds compared with 150–160 seconds for the full Transformer reference model.

## Project Overview

Given a user's chronological interaction history, the model ranks candidate movies according to their likelihood of being the user's next interaction.

The project includes:
- Chronological interaction preprocessing and temporal train/validation/test splits.
- A Transformer-based sequential recommender.
- Alternative architectures for controlled ablation studies.
- Reproducible experiment configurations and checkpoint persistence.
- Full-catalogue Recall@K and NDCG@K evaluation.
- A popularity baseline for comparison.

## Architectures

| Architecture | Components |
|---|---|
| Transformer | Item embeddings, positional embeddings, Transformer encoder |
| No positional embeddings | Item embeddings, Transformer encoder |
| No attention | Item embeddings, positional embeddings, masked mean pooling |

The final selected model is the **no-attention recommender**. It retains learned item and positional embeddings but replaces the Transformer encoder with masked mean pooling over non-padding positions. It is therefore not a Transformer encoder, despite sharing embedding components with the Transformer implementation.

### Recommendation Architecture

The following diagram shows the selected model's inference path. The Transformer encoder is an alternative architecture evaluated during experimentation, not a component of the final selected model.

```mermaid
flowchart TD
    A["User's chronological interaction history"] --> B["Item IDs"]
    B --> C["Item embeddings"]
    C --> D["Combine with positional embeddings"]
    D --> E["Masked mean pooling"]
    E --> F["User-history representation"]
    F --> G["Candidate movie scoring"]
    G --> H["Exclude previously observed movies"]
    H --> I["Rank candidate movies"]
    I --> J["Top-K recommendations"]

    subgraph Experiments["Alternative architectures evaluated separately"]
        T["Transformer encoder"]
        N["Transformer without positional embeddings"]
    end
```

## Dataset

This project uses the [MovieLens 100K dataset](https://grouplens.org/datasets/movielens/100k/).

Download `ml-100k.zip` from GroupLens and extract it to:

```text
data/raw/ml-100k/
```

The dataset is excluded from version control.

## Data Pipeline

```text
MovieLens u.data
    ↓
Load ratings
    ↓
Chronological user sequences
    ↓
Temporal train / validation / test split
    ↓
Prefix → next-item training examples
    ↓
Padding / truncation
    ↓
PyTorch Dataset
    ↓
DataLoader
```

## Setup

Create and activate a virtual environment, install the pinned dependencies, and install the project in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m pip install -e .
```

Place the extracted MovieLens dataset at `data/raw/ml-100k/`.

## Training and Experiments

Train using the project's training script:

```bash
python3 scripts/train.py
```

Run the configured experiment suite:

```bash
python3 scripts/run_experiments.py
```

The experiment runner records configurations, training histories, validation ranking metrics, and checkpoints. Experiment outputs are stored under `experiments/` and are excluded from version control.

The training and evaluation scripts use distinct checkpoints:

- `scripts/train.py` trains the baseline and saves
  `experiments/checkpoints/baseline.pt`.
- `scripts/evaluate_validation.py` evaluates that baseline checkpoint.
- `scripts/run_experiments.py` creates individual experiment checkpoints.
- `scripts/evaluate.py` evaluates the selected
  `ablation-no-attention-seed-42.pt` experiment checkpoint against the
  popularity baseline on the held-out test set.

Run `scripts/run_experiments.py` before `scripts/evaluate.py` to ensure the
selected experiment checkpoint exists.

## Evaluation

Run validation ranking evaluation:

```bash
python3 scripts/evaluate_validation.py
```

Run the final held-out test evaluation:

```bash
python3 scripts/evaluate.py
```

The final evaluation compares the selected recommender against a popularity baseline using the same warm-item candidate catalogue and history exclusions.

## Final Held-Out Results

The selected no-attention model was evaluated on 940 warm-item test users, using 1,678 warm-item candidates. Three cold-start test targets were excluded.

| Metric | No attention | Popularity |
|---|---:|---:|
| Recall@5 | 0.0904 | 0.0585 |
| NDCG@5 | 0.0605 | 0.0364 |
| Recall@10 | 0.1468 | 0.0862 |
| NDCG@10 | 0.0785 | 0.0450 |
| Recall@20 | 0.2309 | 0.1266 |
| NDCG@20 | 0.0995 | 0.0552 |

The selected model outperformed the popularity baseline across all six ranking metrics.

See [PROJECT_STATUS.md](PROJECT_STATUS.md) for current project status and [the experiment report](documentation/05-experiments-and-design-decisions.md) for tuning methodology, ablation results, and design decisions.

## Documentation

- [Data pipeline](documentation/01-data-pipeline.md)
- [Transformer architecture](documentation/02-transformer-architecture.md)
- [Training and optimization](documentation/03-training-and-optimization.md)
- [Evaluation and baselines](documentation/04-evaluation-and-baselines.md)
- [Experiments and design decisions](documentation/05-experiments-and-design-decisions.md)
- [Project status](PROJECT_STATUS.md)
- [Project roadmap](ROADMAP.md)

## Testing and Code Quality

```bash
python3 -m pytest
python3 -m ruff check .
python3 -m ruff format --check .
```

The latest recorded test suite contains 147 passing tests.
