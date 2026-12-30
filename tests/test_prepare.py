import gzip
import io
import json

import pytest

from reranker import prepare as prep
from reranker.config import Config


@pytest.fixture
def fake_sources(monkeypatch):
    """Two dev queries. Training query 3 repeats a dev question with other punctuation and must be dropped."""
    queries = {
        "train": {"3": "How tall is the tower?", "4": "red fox", "5": "old city"},
        "dev": {"1": "how tall is the tower", "2": "blue river"},
    }

    negatives = {"bm25": [{"pid": "10"}, {"pid": "11"}, {"pid": "12"}]}
    lines = [json.dumps({"qid": qid, "pos": [{"pid": "10"}], "neg": negatives}) for qid in ("1", "3", "4", "5")]
    archive = gzip.compress("\n".join(lines).encode())

    monkeypatch.setattr(prep, "read_queries", lambda: queries)
    monkeypatch.setattr(prep, "read_dev_qrels", lambda: {"1": {"10"}, "2": {"99"}})
    monkeypatch.setattr(prep, "read_dev_candidates", lambda qids: {q: {"10": "tall tower", "11": "fox"} for q in qids})
    monkeypatch.setattr(prep.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(archive))
    monkeypatch.setattr(prep, "read_passages", lambda pids: {pid: f"passage {pid}" for pid in pids})


def test_splits_are_disjoint_and_nothing_is_injected(fake_sources, tmp_path):
    cfg = Config(train_queries=2, negatives_per_query=2, num_negatives=2, val_queries=1, test_queries=1)
    prep.prepare(cfg, tmp_path)
    rows = {
        name: [json.loads(line) for line in (tmp_path / f"{name}.jsonl").read_text().splitlines()]
        for name in ("train", "val", "test")
    }
    assert [row["qid"] for row in rows["train"]] == ["4", "5"]
    assert sorted(rows["train"][0]["negatives"]) == [
        "passage 11",
        "passage 12",
    ]  # never the relevant passage 10
    evaluation = {row["qid"]: row for row in rows["val"] + rows["test"]}
    assert set(evaluation) == {"1", "2"}
    # Passage 99 is relevant for query 2 but was not retrieved, so it must not appear among the candidates.
    assert evaluation["2"]["labels"] == [0, 0] and evaluation["2"]["num_relevant"] == 1
