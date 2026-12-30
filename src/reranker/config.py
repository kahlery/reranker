from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    # Model
    base_model: str = "microsoft/MiniLM-L12-H384-uncased"
    base_revision: str | None = "44acabbec0ef496f6dbc93adadea57f376b7c0ec"
    dropout: float = 0.1
    max_length: int = 256

    # Data preparation
    train_queries: int = 100_000
    negatives_per_query: int = 20  # stored per query; each epoch samples `num_negatives` of them
    val_queries: int = 200
    test_queries: int = 2000
    num_candidates: int = 100  # BM25 depth that is reranked in evaluation

    # Training
    loss: str = "listwise"  # or "pairwise"
    num_negatives: int = 7
    batch_queries: int = 16  # queries per process and micro-batch, each with 1 + num_negatives passages
    grad_accum_steps: int = 2
    epochs: float = 1.0
    lr: float = 3e-5
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    max_grad_norm: float = 1.0
    fp16: bool = True  # only has an effect on CUDA
    seed: int = 42
    num_workers: int = 2

    # Bookkeeping, in optimizer steps
    log_every: int = 50
    eval_every: int = 500
    save_every: int = 500
    eval_batch_size: int = 128

    def __post_init__(self):
        if self.num_negatives > self.negatives_per_query:
            raise ValueError("num_negatives cannot exceed negatives_per_query")


def load_config(path: str | Path) -> Config:
    values = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(values) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return Config(**values)
