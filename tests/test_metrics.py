import math

import pytest

from reranker.evaluate import evaluate
from reranker.metrics import mrr_at_k, ndcg_at_k


def test_mrr():
    assert mrr_at_k([0, 0, 1, 1]) == pytest.approx(1 / 3)
    assert mrr_at_k([0] * 10 + [1]) == 0.0


def test_ndcg_hand_computed():
    # Relevant at ranks 2 and 4: DCG = 1/log2(3) + 1/log2(5). Ideal: 1/log2(2) + 1/log2(3).
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k([0, 1, 0, 1], num_relevant=2) == pytest.approx(expected)
    assert ndcg_at_k([1, 1, 0], num_relevant=2) == pytest.approx(1.0)
    assert ndcg_at_k([0] * 10 + [1], num_relevant=1) == 0.0


def test_ndcg_counts_relevant_passages_that_retrieval_missed():
    assert ndcg_at_k([1, 0], num_relevant=2) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_evaluate_reorders_by_score():
    class LengthScorer:
        def score(self, query, passages):
            return [float(len(passage)) for passage in passages]

    row = {"qid": "1", "query": "q", "passages": ["a", "bb", "ccc"], "labels": [0, 0, 1], "num_relevant": 1}
    missed = {**row, "labels": [0, 0, 0]}
    assert evaluate([row, missed], None)["mrr@10"] == pytest.approx((1 / 3 + 0) / 2)
    assert evaluate([row, missed], LengthScorer())["mrr@10"] == pytest.approx((1 + 0) / 2)
