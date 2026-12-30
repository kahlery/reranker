import math

import pytest
import torch

from reranker.losses import LOSSES, listwise_softmax_loss, pairwise_logistic_loss


def test_pairwise_matches_hand_computed_value():
    # Margins 2-0=2 and 2-1=1.
    expected = (math.log(1 + math.exp(-2)) + math.log(1 + math.exp(-1))) / 2
    assert pairwise_logistic_loss(torch.tensor([[2.0, 0.0, 1.0]])).item() == pytest.approx(expected)


def test_listwise_matches_hand_computed_value():
    expected = -math.log(math.exp(2) / (math.exp(2) + math.exp(0) + math.exp(1)))
    assert listwise_softmax_loss(torch.tensor([[2.0, 0.0, 1.0]])).item() == pytest.approx(expected)


def test_values_for_equal_scores():
    scores = torch.zeros(3, 8)
    assert pairwise_logistic_loss(scores).item() == pytest.approx(math.log(2))
    assert listwise_softmax_loss(scores).item() == pytest.approx(math.log(8))


@pytest.mark.parametrize("loss", LOSSES.values(), ids=LOSSES.keys())
def test_gradient_raises_positive_and_extreme_scores_stay_finite(loss):
    scores = torch.tensor([[-200.0, 200.0, 0.0]], requires_grad=True)
    value = loss(scores)
    value.backward()
    assert torch.isfinite(value) and torch.isfinite(scores.grad).all()
    assert scores.grad[0, 0] < 0 < scores.grad[0, 1]
