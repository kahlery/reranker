import json
import random
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def check_no_query_overlap(train_qids: set[str], eval_rows: list[dict]) -> None:
    overlap = train_qids & {row["qid"] for row in eval_rows}
    if overlap:
        raise ValueError(f"{len(overlap)} evaluation queries are also training queries")


class TrainDataset(Dataset):
    """One item is a query with one relevant passage followed by sampled hard negatives.

    Only line offsets are held in memory. An item is addressed by (epoch, index), and its sample depends on
    nothing else but the seed, so resuming needs no state from the data loader workers.
    """

    def __init__(self, path: str | Path, num_negatives: int, seed: int):
        self.path = path
        self.num_negatives = num_negatives
        self.seed = seed
        self.offsets, self.qids = [], set()
        offset = 0
        with open(path, "rb") as file:
            for line in file:
                self.offsets.append(offset)
                self.qids.add(json.loads(line)["qid"])
                offset += len(line)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, key: tuple[int, int]) -> tuple[str, list[str]]:
        epoch, index = key
        with open(self.path, "rb") as file:
            file.seek(self.offsets[index])
            row = json.loads(file.readline())
        rng = random.Random(f"{self.seed}-{epoch}-{index}")
        return row["query"], [rng.choice(row["positives"]), *rng.sample(row["negatives"], self.num_negatives)]


class ResumableBatchSampler(Sampler[list[tuple[int, int]]]):
    """Endless batches of (epoch, index) keys, reshuffled every epoch and split between processes.

    `start_batch` is the number of batches this process has already consumed since the start of training.
    """

    def __init__(self, size: int, batch_size: int, seed: int, rank: int = 0, world_size: int = 1, start_batch: int = 0):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.rank, self.world_size, self.start_batch = rank, world_size, start_batch
        self.batches_per_epoch = size // (batch_size * world_size)
        if self.batches_per_epoch == 0:
            raise ValueError("the training set is smaller than one global batch")

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        epoch, batch = divmod(self.start_batch, self.batches_per_epoch)
        while True:
            generator = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(self.size, generator=generator).tolist()[self.rank :: self.world_size]
            for i in range(batch, self.batches_per_epoch):
                yield [(epoch, index) for index in order[i * self.batch_size : (i + 1) * self.batch_size]]
            epoch, batch = epoch + 1, 0


class PairCollator:
    """Flattens queries into (query, passage) pairs and pads them to the longest pair in the batch."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, items: list[tuple[str, list[str]]]) -> dict[str, Tensor]:
        encoded = self.tokenizer(
            [query for query, passages in items for _ in passages],
            [passage for _, passages in items for passage in passages],
            truncation="only_second",
            max_length=self.max_length,
        )
        longest = max(map(len, encoded["input_ids"]))
        padding = {"input_ids": self.tokenizer.pad_token_id}  # 0 for attention_mask and token_type_ids
        return {
            name: torch.tensor([row + [padding.get(name, 0)] * (longest - len(row)) for row in rows])
            for name, rows in encoded.items()
        }
