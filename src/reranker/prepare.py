"""Streams MS MARCO passage ranking and writes the configured subset as train/val/test JSONL files.

Nothing but the subset is stored. The same config always gives the same files.
"""

import argparse
import gzip
import json
import random
import tarfile
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

from .bm25 import bm25_rank, tokenize
from .config import Config, load_config

MSMARCO = "https://msmarco.z22.web.core.windows.net/msmarcoranking"
# Ranked BM25 (Elasticsearch) negatives for the MS MARCO training queries, in shuffled query order.
BM25_NEGATIVES = (
    "https://huggingface.co/datasets/sentence-transformers/msmarco-hard-negatives/resolve/"
    "ace74302cd819935566dc3bca9b0727ec0c46178/nearest_neighbors/bm25.jsonl.gz"
)


def with_retries[T](function: Callable[[], T], attempts: int = 3) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return function()
        except (OSError, EOFError, tarfile.ReadError) as error:
            if attempt == attempts:
                raise
            print(f"download failed ({error!r}), retrying", flush=True)
    raise AssertionError("unreachable")


def stream_tar(url: str) -> Iterator[tuple[str, Iterator[str]]]:
    """Yields (member name, lines) from a remote .tar.gz without storing it."""
    with (
        urllib.request.urlopen(url, timeout=60) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if (file := archive.extractfile(member)) is not None:
                yield member.name, (line.decode("utf-8") for line in file)


def read_queries() -> dict[str, dict[str, str]]:
    splits = {}
    for name, lines in stream_tar(f"{MSMARCO}/queries.tar.gz"):
        if name.endswith(".tsv"):
            split = name.split(".")[1]  # queries.train.tsv, queries.dev.tsv, queries.eval.tsv
            splits[split] = dict(line.rstrip("\r\n").split("\t", 1) for line in lines)
    return splits


def read_dev_qrels() -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with urllib.request.urlopen(f"{MSMARCO}/qrels.dev.small.tsv", timeout=60) as response:
        for line in response.read().decode().splitlines():
            qid, _, pid, _ = line.split("\t")
            qrels.setdefault(qid, set()).add(pid)
    return qrels


def read_dev_candidates(qids: set[str]) -> dict[str, dict[str, str]]:
    """The official BM25 top 1000 for the given dev queries. The file is shuffled and has no scores."""
    candidates: dict[str, dict[str, str]] = {qid: {} for qid in qids}
    for _, lines in stream_tar(f"{MSMARCO}/top1000.dev.tar.gz"):
        for line in lines:
            qid, pid, _, text = line.rstrip("\r\n").split("\t", 3)
            if qid in candidates:
                candidates[qid][pid] = text
    return candidates


def read_train_ids(queries: dict[str, str], excluded_texts: set[str], cfg: Config) -> list[dict]:
    """Picks training queries and samples their hard negatives, as passage ids."""
    rows = []
    with urllib.request.urlopen(BM25_NEGATIVES, timeout=60) as response, gzip.open(response, "rt") as lines:
        for line in lines:
            row = json.loads(line)
            qid = str(row["qid"])
            if qid not in queries or normalise(queries[qid]) in excluded_texts:
                continue
            positives = [str(p["pid"]) for p in row["pos"]]
            negatives = [str(n["pid"]) for n in row["neg"]["bm25"] if str(n["pid"]) not in positives]
            if not positives or len(negatives) < cfg.negatives_per_query:
                continue
            negatives = random.Random(f"{cfg.seed}-{qid}").sample(negatives, cfg.negatives_per_query)
            rows.append({"qid": qid, "query": queries[qid], "positives": positives, "negatives": negatives})
            if len(rows) == cfg.train_queries:
                break
    return rows


def read_passages(pids: set[str]) -> dict[str, str]:
    passages = {}
    for _, lines in stream_tar(f"{MSMARCO}/collection.tar.gz"):
        for line in lines:
            pid, text = line.rstrip("\r\n").split("\t", 1)
            if pid in pids:
                passages[pid] = text
    return passages


def normalise(query: str) -> str:
    return " ".join(tokenize(query))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def prepare(cfg: Config, data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    queries = with_retries(read_queries)
    qrels = with_retries(read_dev_qrels)

    # Validation and test are disjoint samples of the official small dev set.
    dev_qids = sorted(qrels, key=int)
    random.Random(cfg.seed).shuffle(dev_qids)
    splits = {
        "val": dev_qids[: cfg.val_queries],
        "test": dev_qids[cfg.val_queries : cfg.val_queries + cfg.test_queries],
    }
    eval_queries = {qid: queries["dev"][qid] for qids in splits.values() for qid in qids}

    print(f"reading BM25 candidates for {len(eval_queries)} dev queries", flush=True)
    candidates = with_retries(lambda: read_dev_candidates(set(eval_queries)))
    ranking = bm25_rank(eval_queries, candidates)
    manifest = {"eval": {}}
    for split, qids in splits.items():
        rows = []
        for qid in qids:
            top = ranking[qid][: cfg.num_candidates]
            rows.append(
                {
                    "qid": qid,
                    "query": eval_queries[qid],
                    "num_relevant": len(qrels[qid]),
                    "passages": [candidates[qid][pid] for pid in top],
                    "labels": [int(pid in qrels[qid]) for pid in top],
                }
            )
        write_jsonl(data_dir / f"{split}.jsonl", rows)
        manifest["eval"][split] = {
            "queries": len(rows),
            "queries_with_relevant_candidate": sum(any(row["labels"]) for row in rows),
        }
    del candidates

    # Leakage guard: the official splits have separate ids, but the same question can occur in both. All dev
    # queries are excluded by text, not only the sampled ones, so the training set does not depend on the sample.
    dev_texts = {normalise(text) for text in queries["dev"].values()}
    print("selecting training queries", flush=True)
    rows = with_retries(lambda: read_train_ids(queries["train"], dev_texts, cfg))
    if len(rows) < cfg.train_queries:
        raise RuntimeError(f"only {len(rows)} training queries available, {cfg.train_queries} requested")

    print("reading passages", flush=True)
    needed = {pid for row in rows for pid in row["positives"] + row["negatives"]}
    passages = with_retries(lambda: read_passages(needed))
    for row in rows:
        row["positives"] = [passages[pid] for pid in row["positives"]]
        row["negatives"] = [passages[pid] for pid in row["negatives"]]
    write_jsonl(data_dir / "train.jsonl", rows)

    manifest["train_queries"] = len(rows)
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(load_config(args.config), args.data_dir)


if __name__ == "__main__":
    main()
