"""Ranking losses. Scores have shape (queries, 1 + negatives); column 0 is the relevant passage."""

import torch
from torch import Tensor


def pairwise_logistic_loss(scores: Tensor) -> Tensor:
    """RankNet: -log sigmoid(s_pos - s_neg), averaged over all (positive, negative) pairs."""
    margin = scores[:, :1] - scores[:, 1:]
    # log(1 + exp(-margin)), written with logaddexp so that large negative margins do not overflow.
    return torch.logaddexp(torch.zeros_like(margin), -margin).mean()


def listwise_softmax_loss(scores: Tensor) -> Tensor:
    """ListNet top-1 with one relevant passage: -log softmax(scores)[pos], averaged over queries."""
    return (torch.logsumexp(scores, dim=1) - scores[:, 0]).mean()


LOSSES = {"pairwise": pairwise_logistic_loss, "listwise": listwise_softmax_loss}
