"""Ranking metrics with binary relevance for one query.

`ranked_labels` holds the labels of the candidates in ranked order. `num_relevant` counts all known relevant
passages of the query, including those that retrieval missed, so a miss lowers the score of every system.
"""

import math
from collections.abc import Sequence


def mrr_at_k(ranked_labels: Sequence[int], k: int = 10) -> float:
    for rank, label in enumerate(ranked_labels[:k], start=1):
        if label:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_labels: Sequence[int], num_relevant: int, k: int = 10) -> float:
    if num_relevant == 0:
        return 0.0
    dcg = sum(label / math.log2(rank + 1) for rank, label in enumerate(ranked_labels[:k], start=1))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(num_relevant, k) + 1))
    return dcg / ideal
