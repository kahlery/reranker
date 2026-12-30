import pytest
from transformers import AutoTokenizer

from reranker.bm25 import bm25_rank
from reranker.data import PairCollator, ResumableBatchSampler, TrainDataset, check_no_query_overlap


def test_collator_pads_to_longest_pair_and_truncates_passage(tiny_base):
    tokenizer = AutoTokenizer.from_pretrained(tiny_base)
    collate = PairCollator(tokenizer, max_length=9)
    batch = collate([("how tall", ["tower", "the old red tower is tall how long"]), ("river", ["blue", "fox"])])
    # [CLS] how tall [SEP] tower [SEP] has 6 tokens; the second pair is cut to 9; the last two have 5.
    assert batch["input_ids"].shape == (4, 9)
    assert batch["attention_mask"].sum(1).tolist() == [6, 9, 5, 5]
    assert tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True) == "how tall tower"
    assert tokenizer.decode(batch["input_ids"][1], skip_special_tokens=True) == "how tall the old red tower"
    assert batch["token_type_ids"][0].tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0]
    assert (batch["input_ids"][batch["attention_mask"] == 0] == tokenizer.pad_token_id).all()
    assert collate([("river", ["blue", "fox"])])["input_ids"].shape == (2, 5)


def test_dataset_items_depend_only_on_seed_epoch_and_index(tiny_data):
    dataset = TrainDataset(tiny_data / "train.jsonl", num_negatives=2, seed=1)
    assert dataset[(0, 3)] == TrainDataset(tiny_data / "train.jsonl", num_negatives=2, seed=1)[(0, 3)]
    assert len({tuple(dataset[(epoch, 3)][1]) for epoch in range(10)}) > 1
    assert len(dataset[(0, 3)][1]) == 3


def take(sampler, n):
    iterator = iter(sampler)
    return [next(iterator) for _ in range(n)]


def test_sampler_resumes_across_epochs():
    full = take(ResumableBatchSampler(11, 2, seed=0), 12)
    for start in (3, 5, 7):
        assert take(ResumableBatchSampler(11, 2, seed=0, start_batch=start), 12 - start) == full[start:]


def test_sampler_gives_processes_disjoint_items():
    parts = [take(ResumableBatchSampler(12, 2, seed=0, rank=rank, world_size=2), 3) for rank in range(2)]
    seen = [index for part in parts for batch in part for _, index in batch]
    assert sorted(seen) == list(range(12))


def test_query_overlap_is_rejected():
    check_no_query_overlap({"1"}, [{"qid": "2"}])
    with pytest.raises(ValueError):
        check_no_query_overlap({"1", "2"}, [{"qid": "2"}])


def test_bm25_order_and_tie_break():
    ranking = bm25_rank(
        {"q": "red fox"}, {"q": {"3": "blue river", "2": "blue city", "7": "red tower", "9": "red fox"}}
    )
    assert ranking["q"] == ["9", "7", "2", "3"]
