"""The training loop. Run it directly for one device, or with torchrun for one process per GPU."""

import argparse
import json
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .checkpoint import get_rng_state, load_checkpoint, save_checkpoint, set_rng_state
from .config import Config, load_config
from .data import PairCollator, ResumableBatchSampler, TrainDataset, check_no_query_overlap, read_jsonl
from .evaluate import evaluate, pick_device
from .losses import LOSSES
from .model import Reranker, Scorer


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW without weight decay on biases and LayerNorm weights, which are the one-dimensional parameters."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)


def warmup_linear_decay(step: int, warmup_steps: int, total_steps: int) -> float:
    """Learning rate factor: rises linearly to 1, then falls linearly to 0 at the last step."""
    if step < warmup_steps:
        return (step + 1) / (warmup_steps + 1)
    return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))


def train(
    cfg: Config,
    data_dir: Path,
    output_dir: Path,
    resume: Path | None = None,
    max_minutes: float | None = None,
    device: torch.device | None = None,
) -> dict:
    started = time.monotonic()
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = device or pick_device()
    if world_size > 1:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    is_main = rank == 0
    output_dir.mkdir(parents=True, exist_ok=True)

    def log(**record) -> None:
        if is_main:
            print(json.dumps(record), flush=True)
            with open(output_dir / "log.jsonl", "a") as file:
                file.write(json.dumps(record) + "\n")

    # All processes build the same initial model; the per-process seed below then gives them different dropout.
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, revision=cfg.base_revision)
    model = Reranker.from_base(cfg.base_model, cfg.base_revision, cfg.dropout).to(device).train()
    torch.manual_seed(cfg.seed + rank)

    dataset = TrainDataset(data_dir / "train.jsonl", cfg.num_negatives, cfg.seed)
    val_rows = read_jsonl(data_dir / "val.jsonl")
    check_no_query_overlap(dataset.qids, val_rows)

    sampler = ResumableBatchSampler(len(dataset), cfg.batch_queries, cfg.seed, rank, world_size)
    total_steps = max(1, int(cfg.epochs * sampler.batches_per_epoch) // cfg.grad_accum_steps)
    warmup_steps = int(cfg.warmup_fraction * total_steps)

    # T4 GPUs have no native bf16, so mixed precision means fp16 with loss scaling. Elsewhere we train in fp32.
    use_fp16 = cfg.fp16 and device.type == "cuda"
    loss_fn = LOSSES[cfg.loss]
    optimizer = build_optimizer(model, cfg.lr, cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: warmup_linear_decay(step, warmup_steps, total_steps)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)

    step, best_ndcg, checkpoint = 0, -1.0, None
    if resume:
        checkpoint = load_checkpoint(resume)
        if checkpoint["config"] != asdict(cfg) or len(checkpoint["rng"]) != world_size:
            raise ValueError("exact resume needs the same config and number of processes as the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        step, best_ndcg = checkpoint["step"], checkpoint["best_ndcg"]
        sampler.start_batch = step * cfg.grad_accum_steps

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=PairCollator(tokenizer, cfg.max_length),
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    batches = iter(loader)
    if checkpoint:
        # Last, because building the model and the loader iterator draws random numbers.
        set_rng_state(checkpoint["rng"][rank])

    ddp_model = model
    if world_size > 1:
        ddp_model = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)

    def save() -> None:
        rng_states = [get_rng_state()]
        if world_size > 1:
            rng_states = [None] * world_size
            dist.all_gather_object(rng_states, get_rng_state())
        if is_main:
            state = {
                "config": asdict(cfg),
                "step": step,
                "best_ndcg": best_ndcg,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": rng_states,
            }
            save_checkpoint(output_dir / "last.pt", state)

    def out_of_time() -> bool:
        """Processes must stop at the same step, otherwise the others would wait forever in a collective call."""
        late = max_minutes is not None and time.monotonic() - started > 60 * max_minutes
        if world_size > 1:
            flag = torch.tensor(float(late), device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            late = flag.item() > 0
        return late

    log(
        event="start",
        device=str(device),
        processes=world_size,
        step=step,
        total_steps=total_steps,
        fp16=use_fp16,
    )
    pairs_per_step = cfg.batch_queries * (1 + cfg.num_negatives) * cfg.grad_accum_steps * world_size
    window_loss, window_steps, window_start = torch.zeros((), device=device), 0, time.perf_counter()
    stopped = False

    while step < total_steps and not stopped:
        for micro_step in range(cfg.grad_accum_steps):
            inputs = {name: tensor.to(device, non_blocking=True) for name, tensor in next(batches).items()}
            # DDP only needs to synchronise gradients in the last backward pass before the optimizer step.
            is_last = micro_step == cfg.grad_accum_steps - 1
            with nullcontext() if is_last or world_size == 1 else ddp_model.no_sync():
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                    scores = ddp_model(**inputs)
                # The loss is computed in fp32: exponentials overflow easily in fp16.
                loss = loss_fn(scores.float().view(cfg.batch_queries, -1)) / cfg.grad_accum_steps
                scaler.scale(loss).backward()
            window_loss += loss.detach()

        scaler.unscale_(optimizer)  # clipping must see the true gradient norm
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() >= scale_before:  # a lower scale means that this step overflowed and was skipped
            scheduler.step()
        step += 1
        window_steps += 1

        if step % cfg.log_every == 0 or step == total_steps:
            mean_loss = window_loss.item() / window_steps  # .item() waits for the device, so the timing is real
            log(
                step=step,
                loss=round(mean_loss, 4),
                lr=scheduler.get_last_lr()[0],
                grad_norm=round(grad_norm.item(), 3),
                pairs_per_second=round(pairs_per_step * window_steps / (time.perf_counter() - window_start), 1),
            )
            window_loss, window_steps, window_start = torch.zeros((), device=device), 0, time.perf_counter()

        pause = time.perf_counter()
        if step % cfg.eval_every == 0 or step == total_steps:
            if is_main:
                scorer = Scorer(model, tokenizer, cfg.max_length, cfg.eval_batch_size, cfg.fp16)
                metrics = evaluate(val_rows, scorer)
                log(event="eval", step=step, **{name: round(value, 4) for name, value in metrics.items()})
                if metrics["ndcg@10"] > best_ndcg:
                    best_ndcg = metrics["ndcg@10"]
                    model.save(output_dir / "best", tokenizer, cfg.max_length)
            if world_size > 1:
                dist.barrier()
        stopped = out_of_time() and step < total_steps
        if step % cfg.save_every == 0 or step == total_steps or stopped:
            save()
        window_start += time.perf_counter() - pause  # evaluation and saving do not count as training time

    status = "stopped_by_time_limit" if stopped else "finished"
    log(event=status, step=step, total_steps=total_steps, minutes=round((time.monotonic() - started) / 60, 2))
    if world_size > 1:
        dist.destroy_process_group()
    return {"status": status, "step": step, "best_ndcg": best_ndcg}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from, e.g. runs/smoke/last.pt")
    parser.add_argument("--max-minutes", type=float, help="save and exit cleanly after this time")
    args = parser.parse_args()
    train(load_config(args.config), args.data_dir, args.output_dir, args.resume, args.max_minutes)


if __name__ == "__main__":
    main()
