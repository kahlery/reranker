from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer


class ScoringHead(nn.Module):
    """Maps the [CLS] state of a (query, passage) pair to one relevance score."""

    def __init__(self, hidden_size: int, dropout: float):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, 1)
        for layer in (self.dense, self.out):
            nn.init.normal_(layer.weight, std=0.02)
            nn.init.zeros_(layer.bias)

    def forward(self, cls: Tensor) -> Tensor:
        x = torch.tanh(self.dense(self.dropout(cls)))
        return self.out(self.dropout(x)).squeeze(-1)


class Reranker(nn.Module):
    """Cross-encoder: query and passage go through the encoder together, so every token sees both texts."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.head = ScoringHead(encoder.config.hidden_size, dropout)

    @classmethod
    def from_base(cls, name: str, revision: str | None = None, dropout: float = 0.1) -> Reranker:
        encoder = AutoModel.from_pretrained(name, revision=revision, add_pooling_layer=False, dtype=torch.float32)
        return cls(encoder, dropout)

    def forward(self, **inputs: Tensor) -> Tensor:
        return self.head(self.encoder(**inputs).last_hidden_state[:, 0])

    def save(self, directory: str | Path, tokenizer, max_length: int) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(directory)
        tokenizer.save_pretrained(directory)
        state = {name: tensor.detach().cpu().contiguous() for name, tensor in self.state_dict().items()}
        save_file(state, directory / "reranker.safetensors")
        (directory / "reranker.json").write_text(json.dumps({"max_length": max_length}))

    @classmethod
    def load(cls, directory: str | Path) -> Reranker:
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(directory), add_pooling_layer=False)
        model = cls(encoder)
        model.load_state_dict(load_file(Path(directory) / "reranker.safetensors"))
        return model


class HFCrossEncoder(nn.Module):
    """Gives a published one-label sequence classifier the same interface as `Reranker`."""

    def __init__(self, name: str, revision: str | None = None):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision, dtype=torch.float32)

    def forward(self, **inputs: Tensor) -> Tensor:
        return self.model(**inputs).logits.squeeze(-1)


class Scorer:
    """Scores passages for a query. This is the interface for applications and for evaluation."""

    def __init__(self, model: nn.Module, tokenizer, max_length: int = 256, batch_size: int = 128, fp16: bool = True):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = next(model.parameters()).device
        self.fp16 = fp16 and self.device.type == "cuda"

    @classmethod
    def from_pretrained(cls, directory: str | Path, device: str | torch.device = "cpu", **kwargs) -> Scorer:
        settings = json.loads((Path(directory) / "reranker.json").read_text())
        model = Reranker.load(directory).to(device)
        return cls(model, AutoTokenizer.from_pretrained(directory), **settings, **kwargs)

    @torch.inference_mode()
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Returns one score per passage, in input order. Higher is more relevant; scores are not probabilities."""
        was_training = self.model.training
        self.model.eval()
        # Batching passages of similar length keeps padding low.
        order = sorted(range(len(passages)), key=lambda i: len(passages[i]))
        scores = [0.0] * len(passages)
        for start in range(0, len(order), self.batch_size):
            chunk = order[start : start + self.batch_size]
            inputs = self.tokenizer(
                [query] * len(chunk),
                [passages[i] for i in chunk],
                truncation="only_second",
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
                batch_scores = self.model(**inputs)
            for i, score in zip(chunk, batch_scores.float().tolist(), strict=True):
                scores[i] = score
        self.model.train(was_training)
        return scores
