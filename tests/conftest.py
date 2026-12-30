import json

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from reranker.config import Config

WORDS = ["how", "tall", "is", "the", "tower", "river", "long", "red", "blue", "fox", "old", "city"]


@pytest.fixture(scope="session")
def tiny_base(tmp_path_factory):
    """A randomly initialised two-layer BERT with a small vocabulary, so that tests need no download."""
    path = tmp_path_factory.mktemp("tiny-bert")
    vocab = path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    BertTokenizerFast(str(vocab)).save_pretrained(path)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=5 + len(WORDS),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    BertModel(config).save_pretrained(path)
    return str(path)


@pytest.fixture
def tiny_data(tmp_path):
    """Seven training queries, which is not divisible by the batch size, and two validation queries."""

    def passage(i: int) -> str:
        return " ".join(WORDS[(i * j + j) % len(WORDS)] for j in range(1, 3 + i % 5))

    train = [
        {
            "qid": str(i),
            "query": passage(i),
            "positives": [passage(i + 1)],
            "negatives": [passage(i + j) for j in range(2, 7)],
        }
        for i in range(7)
    ]
    val = [
        {
            "qid": str(100 + i),
            "query": passage(i),
            "num_relevant": 1,
            "passages": [passage(j) for j in range(4)],
            "labels": [0, 1, 0, 0],
        }
        for i in range(2)
    ]
    for name, rows in (("train", train), ("val", val)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return tmp_path


@pytest.fixture
def tiny_config(tiny_base):
    return Config(
        base_model=tiny_base,
        base_revision=None,
        max_length=16,
        negatives_per_query=5,
        num_negatives=2,
        batch_queries=2,
        grad_accum_steps=2,
        epochs=4,
        lr=1e-2,
        num_workers=0,
        log_every=1,
        eval_every=2,
        save_every=2,
    )
