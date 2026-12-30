# reranker

An English passage reranker: a cross-encoder fine-tuned from a general language model on MS MARCO, with the whole
training stack written in plain PyTorch. There is no `Trainer`, Lightning, Accelerate or sentence-transformers here.
`transformers` supplies only the pretrained encoder and its tokenizer.

A search engine finds candidates quickly but orders them roughly. The reranker reads the query together with each
candidate and reorders them:

```mermaid
flowchart LR
    query --> bm25[BM25 top 100] --> pairs["(query, passage) pairs"] --> encoder[MiniLM encoder]
    encoder --> head[scoring head on CLS] --> order[sort by score]
```

## What is written by hand

| Part | File |
| --- | --- |
| Scoring head, model export, scoring API | [`model.py`](src/reranker/model.py) |
| Pairwise (RankNet) and listwise (ListNet top-1 softmax) losses | [`losses.py`](src/reranker/losses.py) |
| Dataset with hard-negative sampling, resumable distributed batch sampler, dynamic padding | [`data.py`](src/reranker/data.py) |
| Loop: FP16 with loss scaling, gradient accumulation and clipping, warmup, DDP, time limit | [`train.py`](src/reranker/train.py) |
| Atomic checkpoints with model, optimizer, scheduler, scaler and random states | [`checkpoint.py`](src/reranker/checkpoint.py) |
| nDCG@10, MRR@10, latency and the comparison | [`metrics.py`](src/reranker/metrics.py), [`evaluate.py`](src/reranker/evaluate.py) |
| Streaming data preparation and BM25 | [`prepare.py`](src/reranker/prepare.py), [`bm25.py`](src/reranker/bm25.py) |

Some decisions:

- **Resuming is exact.** An item is addressed by (epoch, index) and its negatives depend only on that and the seed, so
  the data position is a single number. A test interrupts training after every step and compares the final checkpoint
  with an uninterrupted run bit by bit on the CPU, with one process and with two.
- **The base model has never been trained for ranking.** It is
  [`microsoft/MiniLM-L12-H384-uncased`](https://huggingface.co/microsoft/MiniLM-L12-H384-uncased) (MIT, 33M parameters),
  a distilled general language model.
- **FP16, not BF16**, because the T4 has no native BF16. The loss itself is computed in FP32.

## Results

Three systems rerank the same candidates: the BM25 order itself, the published
[`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and this model.

### Full run

6,250 optimizer steps (1.6M pairs, two epochs over 100,000 queries, `configs/full.yaml`) on two Kaggle T4 GPUs in FP16.
Training took 60 minutes, including validation. 2,000 test queries, 100 candidates each at most:

| System | nDCG@10 | MRR@10 | Latency per query, p50 / p95 |
| --- | ---: | ---: | ---: |
| BM25 order | 0.221 | 0.176 | not measured |
| Published MiniLM-L6 reranker | 0.390 | 0.346 | 80 / 104 ms |
| This model | 0.331 | 0.283 | 130 / 179 ms |

- The model is clearly better than BM25 and worse than the published reranker, which is also faster: it has 6 layers,
  this one 12.
- BM25 finds a relevant passage for 1,243 of the 2,000 queries, so no reranker can score above 0.622 MRR@10 here.
- The exported checkpoint is from step 2,500, with nDCG@10 of 0.393 on 200 validation queries. From step 1,500 on, the
  validation score moved between 0.352 and 0.393 without a clear trend, so more steps on the same data would probably
  not help much.
- Training speed was 470 to 557 pairs per second on both GPUs together.

### Smoke run

This run only checks that everything works. **It is far too short to give a useful model, and the result is worse than
BM25.** Training took 200 optimizer steps (12,800 pairs from 1,600 queries, `configs/smoke.yaml`) on an Apple M1 with
16 GB, including one stop by the time limit and a resume. 200 test queries, 100 candidates each at most:

| System | nDCG@10 | MRR@10 | Latency per query, p50 / p95 |
| --- | ---: | ---: | ---: |
| BM25 order | 0.248 | 0.205 | not measured |
| Published MiniLM-L6 reranker | 0.431 | 0.376 | 316 / 423 ms |
| This model, smoke run | 0.169 | 0.129 | 672 / 918 ms |

- BM25 finds a relevant passage for 141 of the 200 queries, so no reranker can score above 0.705 MRR@10 here.
- The listwise loss fell from 2.07 (chance is ln 8 = 2.08) to 1.23. nDCG@10 on 50 validation queries was 0.221 at step
  100 and 0.178 at step 200; with so few queries this difference may be noise.
- Training speed was 19 to 27 pairs per second on MPS in FP32. Other programs were running, so treat speed and latency
  as rough values. This model has 12 layers and the published one 6.

### How candidates are formed

The queries are a random sample of the official `dev.small` set. For each one, the official BM25 top 1000 is scored
again with our BM25, because the published file is shuffled and has no scores, and the best 100 are kept.
**The relevant passage is never injected.** If it is not among the 100, every system scores 0 for that query. Results are
therefore lower than in evaluations that always add the relevant passage, and the two must not be compared.

Validation and test queries are disjoint. The best checkpoint is chosen on validation only. Training queries come from
the official training split, and any whose text equals a dev query after lowercasing and removing punctuation is dropped.

## Usage

Needs [uv](https://docs.astral.sh/uv/). Preparing data streams about 2.2 GB and stores only the subset.

```bash
uv sync
uv run python -m reranker.prepare --config configs/smoke.yaml --data-dir data/smoke
uv run python -m reranker.train --config configs/smoke.yaml --data-dir data/smoke --output-dir runs/smoke
uv run python -m reranker.evaluate --model runs/smoke/best --data data/smoke/test.jsonl
```

`--max-minutes 5` saves and exits after five minutes, and `--resume runs/smoke/last.pt` continues. The device is chosen
in the order CUDA, MPS, CPU. For several GPUs, start training with `torchrun --nproc_per_node=2 -m reranker.train ...`.
All settings are explained in [`config.py`](src/reranker/config.py).

```python
from reranker.model import Scorer

scorer = Scorer.from_pretrained("runs/smoke/best", device="mps")
scores = scorer.score("how tall is the eiffel tower", ["The tower is 330 m tall.", "Paris is in France."])
```

### On Kaggle

The source code is bundled into a single private script kernel, so this repository does not have to be public.
The account must be phone-verified, otherwise kernels get neither a GPU nor internet access.

```bash
export KAGGLE_USERNAME=...    # your username
export KAGGLE_API_TOKEN=...   # from https://www.kaggle.com/settings/api, or run: uvx kaggle@2.2.6 auth login
kaggle/run.sh push --config smoke.yaml   # a short first test
kaggle/run.sh push                       # the full run
kaggle/run.sh status
kaggle/run.sh output                     # downloads checkpoints, logs and eval.json to kaggle/output
kaggle/run.sh push --resume              # continues from the output of the previous version
```

Training stops cleanly 8 hours after the start of the session, before Kaggle would end it.

## Limitations

- English only, and trained on short web passages. Pairs are cut at 256 tokens.
- MS MARCO marks about one passage per query as relevant. Other good passages count as wrong in training and evaluation.
- Training negatives come from the BM25 top 50, while evaluation uses the top 100 of another BM25 implementation. The two
  distributions are similar but not equal.
- BM25 statistics come from the pooled candidates of the sampled queries, not from the 8.8M-passage collection, so the
  baseline is close to a BM25 search engine but not identical.
- The published model was trained on far more data and with a different recipe. The comparison is not a controlled one.
- Exact resume needs the same configuration, number of processes, hardware and library versions. On GPUs, some operations
  are not deterministic, so there it continues correctly but not bit by bit.

## Data and licences

The [MS MARCO](https://microsoft.github.io/msmarco/) data is "intended for non-commercial research purposes only" and
comes "without extending any license or other intellectual property rights". No data is included in this repository. A
model trained with this code should be treated the same way: for research and demonstration, not for commercial use.

- Queries, passages, relevance labels and BM25 candidates: the official MS MARCO passage ranking files.
- BM25 hard negatives for training (passage ids mined with Elasticsearch):
  [`sentence-transformers/msmarco-hard-negatives`](https://huggingface.co/datasets/sentence-transformers/msmarco-hard-negatives),
  which states no licence of its own.

## Development

```bash
uv run pytest          # offline, on the CPU
uv run ruff check . && uv run ruff format --check .
```
