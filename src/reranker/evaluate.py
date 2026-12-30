"""Compares BM25 order, a published reranker and our model on identical candidates."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .data import read_jsonl
from .metrics import mrr_at_k, ndcg_at_k
from .model import HFCrossEncoder, Scorer

PUBLISHED = "cross-encoder/ms-marco-MiniLM-L6-v2"
PUBLISHED_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def evaluate(rows: list[dict], scorer: Scorer | None) -> dict[str, float]:
    """Reranks the candidates of each query. Without a scorer, the stored BM25 order is measured."""
    ndcg, mrr, latency_ms = [], [], []
    if scorer:
        scorer.score(rows[0]["query"], rows[0]["passages"])  # warm-up, not timed
    for row in rows:
        labels = row["labels"]
        if scorer:
            start = time.perf_counter()
            scores = scorer.score(row["query"], row["passages"])
            latency_ms.append(1000 * (time.perf_counter() - start))
            if not all(map(math.isfinite, scores)):
                raise ValueError(f"non-finite scores for query {row['qid']}")
            labels = [labels[i] for i in sorted(range(len(labels)), key=lambda i: -scores[i])]
        ndcg.append(ndcg_at_k(labels, row["num_relevant"]))
        mrr.append(mrr_at_k(labels))
    result = {"ndcg@10": sum(ndcg) / len(rows), "mrr@10": sum(mrr) / len(rows)}
    if latency_ms:
        latency_ms.sort()
        result["latency_ms_p50"] = latency_ms[len(latency_ms) // 2]
        result["latency_ms_p95"] = latency_ms[int(len(latency_ms) * 0.95)]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="directory written by training, e.g. runs/smoke/best")
    parser.add_argument("--data", required=True, help="test.jsonl")
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    rows = read_jsonl(args.data)
    device = pick_device()
    ours = Scorer.from_pretrained(args.model, device, batch_size=args.batch_size)
    published = Scorer(
        HFCrossEncoder(PUBLISHED, PUBLISHED_REVISION).to(device),
        AutoTokenizer.from_pretrained(PUBLISHED, revision=PUBLISHED_REVISION),
        ours.max_length,
        args.batch_size,
    )
    report = {
        "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "queries": len(rows),
        "candidates_per_query": max(len(row["passages"]) for row in rows),
        "queries_with_relevant_candidate": sum(any(row["labels"]) for row in rows),
        "systems": {
            "bm25": evaluate(rows, None),
            PUBLISHED: evaluate(rows, published),
            "ours": evaluate(rows, ours),
        },
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
