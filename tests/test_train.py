import subprocess
import sys
from dataclasses import asdict, replace

import torch
import yaml
from transformers import AutoTokenizer

from reranker.checkpoint import load_checkpoint
from reranker.model import Scorer
from reranker.train import train, warmup_linear_decay

CPU = torch.device("cpu")


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_same(x, y)
    else:
        assert a == b


def without_mps(checkpoint):
    """Drops the state of the MPS generator, which these CPU runs do not use."""
    for state in checkpoint["rng"]:
        state.pop("mps", None)
    return checkpoint


def test_interrupted_and_resumed_run_equals_uninterrupted_run(tiny_config, tiny_data, tmp_path):
    full = train(tiny_config, tiny_data, tmp_path / "full", device=CPU)
    assert full["status"] == "finished" and full["step"] == 6

    # A time limit of zero stops after every step, also in the middle of an epoch.
    result, stops = train(tiny_config, tiny_data, tmp_path / "parts", max_minutes=0, device=CPU), 1
    last = tmp_path / "parts" / "last.pt"
    while result["status"] == "stopped_by_time_limit":
        result = train(tiny_config, tiny_data, tmp_path / "parts", resume=last, max_minutes=0, device=CPU)
        stops += 1
    assert stops == 6 and result == full

    a, b = load_checkpoint(tmp_path / "full" / "last.pt"), load_checkpoint(last)
    assert_same(without_mps(a), without_mps(b))


def test_two_processes_train_and_resume_exactly(tiny_config, tiny_data, tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(asdict(replace(tiny_config, batch_queries=1))))

    def torchrun(output, *extra):
        command = [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2"]
        command += ["--master_addr=127.0.0.1", "--master_port=29531"]
        command += ["-m", "reranker.train", "--config", config, "--data-dir", tiny_data, "--output-dir", output]
        subprocess.run([str(part) for part in [*command, *extra]], check=True, timeout=120)
        return load_checkpoint(output / "last.pt")

    full = torchrun(tmp_path / "full")
    stopped = torchrun(tmp_path / "parts", "--max-minutes", 0)
    resumed = torchrun(tmp_path / "parts", "--resume", tmp_path / "parts" / "last.pt")
    assert (full["step"], stopped["step"], len(full["rng"])) == (6, 1, 2)
    assert_same(without_mps(full), without_mps(resumed))


def test_training_changes_the_model_and_export_can_be_loaded(tiny_config, tiny_data, tmp_path):
    train(tiny_config, tiny_data, tmp_path, device=CPU)
    scorer = Scorer.from_pretrained(tmp_path / "best", batch_size=2)
    passages = ["the old tower", "fox", "red river city"]
    scores = scorer.score("how tall", passages)
    assert scorer.max_length == tiny_config.max_length
    assert len(set(scores)) == 3
    # Input order must be kept although batches are sorted by length.
    alone = [scorer.score("how tall", [passage])[0] for passage in passages]
    torch.testing.assert_close(torch.tensor(scores), torch.tensor(alone), atol=1e-5, rtol=0)
    assert AutoTokenizer.from_pretrained(tmp_path / "best").tokenize("Tower") == ["tower"]


def test_schedule_warms_up_and_reaches_zero():
    factors = [warmup_linear_decay(step, 4, 10) for step in range(11)]
    assert factors[:5] == [0.2, 0.4, 0.6, 0.8, 1.0]
    assert factors[4:] == sorted(factors[4:], reverse=True) and factors[10] == 0.0
