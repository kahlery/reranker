"""Runs on Kaggle: unpacks the bundled code, prepares the data, trains on all GPUs and evaluates.

Script kernels consist of a single file, so kaggle/build.py puts the source code into BUNDLE.
"""

import base64
import io
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

START = time.monotonic()
BUNDLE = "@BUNDLE@"
CONFIG = "@CONFIG@"
# Training stops cleanly when this much of the session has passed, which leaves time for the final evaluation.
TRAINING_DEADLINE_MINUTES = float("@DEADLINE_MINUTES@")

WORK = Path(os.environ.get("RERANKER_WORK", "/kaggle/temp/reranker"))  # not kept after the session
OUTPUT = Path(os.environ.get("RERANKER_OUTPUT", "/kaggle/working"))  # downloaded with `kaggle kernels output`
INPUT = Path("/kaggle/input")


def run(*command: object) -> None:
    print("+", *command, flush=True)
    subprocess.run([str(part) for part in command], check=True, cwd=WORK)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall(WORK)
    os.environ["PYTHONPATH"] = str(WORK / "src")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch

    gpus = torch.cuda.device_count()
    print(f"python {sys.version.split()[0]}, torch {torch.__version__}, {gpus} GPUs", flush=True)
    config, data = WORK / "configs" / CONFIG, WORK / "data"
    run(sys.executable, "-m", "reranker.prepare", "--config", config, "--data-dir", data)

    launcher = [sys.executable]
    if gpus > 1:
        launcher += ["-m", "torch.distributed.run", "--master_addr=127.0.0.1", f"--nproc_per_node={gpus}"]
    command = [*launcher, "-m", "reranker.train", "--config", config, "--data-dir", data, "--output-dir", OUTPUT]
    # The output of an earlier session is mounted here when the kernel was pushed with --resume.
    if checkpoints := sorted(INPUT.rglob("last.pt")):
        command += ["--resume", checkpoints[-1]]
        if not (OUTPUT / "best").exists() and (previous_best := checkpoints[-1].parent / "best").exists():
            run("cp", "-r", previous_best, OUTPUT / "best")
    minutes_left = TRAINING_DEADLINE_MINUTES - (time.monotonic() - START) / 60
    run(*command, "--max-minutes", round(minutes_left, 1))

    if (OUTPUT / "best").exists():
        test = [sys.executable, "-m", "reranker.evaluate", "--model", OUTPUT / "best", "--data", data / "test.jsonl"]
        run(*test, "--out", OUTPUT / "eval.json")


if __name__ == "__main__":
    main()
