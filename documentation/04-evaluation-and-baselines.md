# 4. Evaluation and Baselines

## 4.1 Evaluation Objective

The project evaluates whether the Transformer can recommend the next item in a user's interaction sequence.

Unlike training loss, ranking metrics measure whether the actual next item appears near the top of the model's ranked recommendations.

## 4.2 Temporal Evaluation Protocol

The dataset is divided chronologically for each user.

Given a user's interaction sequence:

$$
S_u = [i_1, i_2, \ldots, i_n],
$$

the final two interactions are reserved for validation and testing.

| Split | Input history | Prediction target |
|---|---|---|
| Training | Prefixes of the training sequence | Next interaction |
| Validation | Training sequence | Penultimate interaction |
| Test | Training sequence + validation interaction | Final interaction |

The test protocol therefore allows the model to observe the validation interaction before predicting the final interaction.

## 4.3 Recall@K

Recall@K measures whether the relevant next item appears among the top $K$ recommendations.

For a single-target evaluation example:

$$
\operatorname{Recall@K}
=
\begin{cases}
1, & \text{if the target is in the top } K,\\
0, & \text{otherwise}.
\end{cases}
$$

Across $M$ evaluation examples:

$$
\operatorname{Recall@K}
=
\frac{1}{M}
\sum_{u=1}^{M}
\operatorname{Recall@K}_u.
$$

Higher values indicate that the model more frequently retrieves the relevant next item.

## 4.4 NDCG@K

Normalized Discounted Cumulative Gain accounts for the position of the relevant item in the recommendation ranking.

For a single relevant target:

$$
\operatorname{DCG@K}
=
\begin{cases}
\frac{1}{\log_2(r+1)}, & r \leq K,\\
0, & r > K,
\end{cases}
$$

where $r$ is the one-indexed rank of the target.

With a single relevant item, the ideal DCG is 1, so:

$$
\operatorname{NDCG@K}
=
\operatorname{DCG@K}.
$$

Higher values reward recommendations that place the relevant item closer to the top.

## 4.5 Popularity Baseline

A popularity-based recommender provides a simple non-personalized baseline.

It ranks items according to their frequency in the training interactions.

The baseline helps determine whether the Transformer learns useful sequential patterns beyond recommending frequently occurring items.

Popularity counts must be calculated using training data only to avoid leaking validation or test information.

## 4.6 Candidate-Item Evaluation

The candidate-item construction and ranking protocol must be defined before comparing models.

The evaluation should specify:

- Which items are eligible for recommendation.
- Whether previously interacted items are excluded.
- Whether the target is ranked against all eligible items or a sampled subset.
- How padding token ID 0 is excluded from recommendations.

The Transformer and popularity baseline must use the same candidate set and evaluation protocol.

## 4.7 Current Evaluation Status

The current training script evaluates cross-entropy loss on validation and test examples.

Recall@K, NDCG@K, the popularity baseline, and the final ranking evaluation protocol have not yet been implemented.
