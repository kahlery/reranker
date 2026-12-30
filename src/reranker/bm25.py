import math
import re
from collections import Counter

TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def bm25_rank(
    queries: dict[str, str], candidates: dict[str, dict[str, str]], k1: float = 0.82, b: float = 0.68
) -> dict[str, list[str]]:
    """Orders each query's candidate passages by BM25. Returns query id -> passage ids, best first.

    Document frequencies and the average length come from the union of all candidates, not the full collection.
    k1 and b are the values Anserini tuned for MS MARCO passages.
    """
    query_terms = {qid: set(tokenize(text)) for qid, text in queries.items()}
    vocabulary = set().union(*query_terms.values())
    doc_freq: Counter[str] = Counter()
    stats: dict[str, tuple[Counter[str], int]] = {}
    for passages in candidates.values():
        for pid, text in passages.items():
            if pid not in stats:
                tokens = tokenize(text)
                counts = Counter(t for t in tokens if t in vocabulary)
                stats[pid] = (counts, len(tokens))
                doc_freq.update(counts.keys())
    average_length = sum(length for _, length in stats.values()) / max(len(stats), 1)

    def idf(term: str) -> float:
        return math.log(1 + (len(stats) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))

    def score(terms: set[str], pid: str) -> float:
        counts, length = stats[pid]
        norm = k1 * (1 - b + b * length / average_length)
        return sum(idf(t) * counts[t] * (k1 + 1) / (counts[t] + norm) for t in terms if t in counts)

    ranking = {}
    for qid, passages in candidates.items():
        scores = {pid: score(query_terms[qid], pid) for pid in passages}
        ranking[qid] = sorted(scores, key=lambda pid: (-scores[pid], int(pid)))
    return ranking
