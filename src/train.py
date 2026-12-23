"""Training loop for CUDA / Apple MPS / CPU, single process or DDP / FSDP.

Highlights
* real gradient accumulation (``train.grad_accum_steps``), shared by every strategy via
  ``engine.train_step`` (so the equivalences in tests/test_engine.py cover them all)
* bf16 autocast on CUDA and MPS (GradScaler only for fp16 on CUDA)
* cosine LR with linear warmup; weight decay on matrices only
* deterministic: ``--seed`` fixes init, data order and dropout; validation uses a fixed set of
  windows, so losses are comparable between runs and between world sizes
* exact resume for single/DDP-rank0 (``--resume``): weights, optimizer, step and RNG state
* every run writes ``summary.json`` (config, environment, loss, bits/char, tokens/s, MFU, memory)

``python src/train.py ...`` runs single-process; ``torchrun ... dgpt_dist/ddp_train.py`` and
``dgpt_dist/fsdp_train.py`` call the same ``train()`` with ``strategy="ddp" | "fsdp"``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (os.path.join(ROOT, "monitoring"), ROOT):
    if _p not in sys.path:
        sys.path.append(_p)

from checkpoint_utils import load_checkpoint, save_checkpoint  # noqa: E402
from dataset import load_dataset  # noqa: E402
from engine import amp_supported, evaluate, make_grad_scaler, resolve_amp_dtype, train_step  # noqa: E402
from envinfo import collect_environment, file_sha256, sync  # noqa: E402
from metrics_logger import MetricsLogger  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from parallel import (  # noqa: E402
    StateHolder,
    enable_activation_checkpointing,
    fsdp_full_state_dict,
    init_distributed,
    shutdown,
    wrap_ddp,
    wrap_fsdp,
)

DEFAULT_CONFIG = {
    "model": {
        "block_size": 256,
        "n_layer": 6,
        "n_head": 6,
        "n_embd": 384,
        "dropout": 0.1,
        "norm": "layernorm",
        "flash": True,
        "tie_weights": False,
    },
    "train": {
        "batch_size": 32,
        "learning_rate": 3e-4,
        "min_lr": 3e-5,
        "warmup_steps": 100,
        "max_steps": 5000,
        "grad_clip": 1.0,
        "weight_decay": 0.1,
        "eval_interval": 250,
        "eval_batches": 20,
        "log_interval": 50,
        "amp": True,
        "amp_dtype": "bfloat16",
        "grad_accum_steps": 1,
    },
}

# Published dense tensor-core peaks (TFLOPS, bf16/fp16) used only to report MFU.
PEAK_TFLOPS = {"A100": 312.0, "H100": 989.0, "T4": 65.0, "L4": 121.0}


def load_config(path: str | None) -> dict:
    """DEFAULT_CONFIG overlaid with the YAML file; unknown sections (e.g. ``checkpoint``) are kept."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        for section, values in user.items():
            if isinstance(values, dict):
                cfg.setdefault(section, {}).update(values)
            else:
                cfg[section] = values
    return cfg


def get_lr(step: int, warmup_steps: int, max_steps: int, lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr - min_lr)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def peak_tflops_for(env: dict, override: float | None) -> float | None:
    if override:
        return override
    name = env.get("gpu_name", "")
    for key, val in PEAK_TFLOPS.items():
        if key in name:
            return val
    return None


def train(
    cfg: dict,
    data_path: str,
    out_dir: str,
    device: str | None = None,
    seed: int = 1337,
    resume: str | None = None,
    compile_model: bool = False,
    peak_tflops: float | None = None,
    quiet: bool = False,
    strategy: str = "single",
    activation_checkpointing: bool = False,
    stop_step: int | None = None,
    teardown: bool = True,
) -> dict:
    """Run training and return the summary dict (also written to ``out_dir/summary.json``).

    ``stop_step`` ends the run early while keeping the full LR schedule of ``max_steps``
    (used to test resume). In distributed runs every rank must call this function.
    ``teardown=False`` leaves the process group alive for a launcher that destroys it itself
    (``parallel.worker_scope``); the default tears it down here.
    """
    ctx = init_distributed(strategy, device)
    clean = False
    try:
        result = _train(cfg, data_path, out_dir, ctx, seed, resume, compile_model, peak_tflops,
                        quiet or not ctx.is_main, activation_checkpointing, stop_step)
        clean = True
        return result
    finally:
        if teardown:
            shutdown(ctx, clean)


def _train(cfg, data_path, out_dir, ctx, seed, resume, compile_model, peak_tflops, quiet,
           activation_checkpointing, stop_step) -> dict:
    device = ctx.device
    tcfg = cfg["train"]
    say = (lambda *a, **k: None) if quiet else print
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)  # identical init on every rank
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    train_ds, val_ds, tokenizer = load_dataset(data_path, cfg["model"]["block_size"])
    model_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **cfg["model"])
    raw = GPT(model_cfg).to(device)

    dev_type = device.split(":")[0]
    amp_dtype, amp_note = resolve_amp_dtype(dev_type, getattr(torch, tcfg["amp_dtype"]), ctx.strategy)
    amp = bool(tcfg["amp"]) and amp_dtype is not None and amp_supported(dev_type, amp_dtype)
    if amp_note and tcfg["amp"]:
        say(f"precision: {amp_note}")
    amp_dtype = amp_dtype or torch.bfloat16  # placeholder; unused when amp is off
    B, T, accum = tcfg["batch_size"], model_cfg.block_size, tcfg["grad_accum_steps"]
    tokens_per_step = B * T * accum * ctx.world  # global

    start = 0
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    scratch_opt = raw.configure_optimizer(tcfg["learning_rate"], tcfg["weight_decay"])
    if resume:  # load into the unwrapped model before sharding / wrapping
        start = load_checkpoint(resume, raw, scratch_opt if ctx.strategy != "fsdp" else None,
                                map_location=device) + 1
        say(f"resumed from {resume} at step {start}")

    if ctx.strategy == "fsdp":
        if activation_checkpointing:
            enable_activation_checkpointing(raw)
        model = wrap_fsdp(raw, ctx, bf16=amp and device.startswith("cuda") and amp_dtype == torch.bfloat16)
        optimizer = raw.configure_optimizer(tcfg["learning_rate"], tcfg["weight_decay"])
    elif ctx.strategy == "ddp":
        model = wrap_ddp(raw, ctx)
        optimizer = scratch_opt
    else:
        model = torch.compile(raw) if compile_model else raw
        optimizer = scratch_opt
    scaler = make_grad_scaler(device.split(":")[0], amp, amp_dtype)
    eval_model = model if ctx.strategy == "fsdp" else raw  # FSDP forward is a collective

    if ctx.world > 1:  # different data/dropout stream per rank (init already matched)
        torch.manual_seed(seed + 1_000_003 * ctx.rank + start)
    if ctx.is_main:
        tokenizer.save(os.path.join(out_dir, "tokenizer.json"))

    env = collect_environment(device)
    flops_per_token = raw.estimate_flops_per_token()
    say(
        f"model params: {raw.num_params():,} | vocab: {tokenizer.vocab_size} | device: {device} "
        f"| strategy: {ctx.strategy} x{ctx.world} | tokens/step: {tokens_per_step:,} "
        f"| norm={model_cfg.norm} flash={model_cfg.flash}"
    )

    logger = MetricsLogger(os.path.join(out_dir, "logs"), run_name="train", config=cfg) if ctx.is_main else None
    max_steps = tcfg["max_steps"]
    end_step = min(max_steps, stop_step) if stop_step else max_steps
    warm_end = start + min(3, max(0, end_step - start - 1))  # steps excluded from throughput
    t0 = time.perf_counter()
    t_meas = None
    tok_meas = 0
    excluded = 0.0
    best_val, final_val, last_loss = float("inf"), None, float("nan")
    history = []

    def checkpoint(step: int) -> None:
        extra = {"best_val_loss": best_val, "strategy": ctx.strategy, "world_size": ctx.world}
        if ctx.strategy == "fsdp":
            state = fsdp_full_state_dict(model)  # collective
            if ctx.is_main:
                save_checkpoint(ckpt_path, StateHolder(state), None, step, model_cfg, extra)
        elif ctx.is_main:
            save_checkpoint(ckpt_path, raw, optimizer, step, model_cfg, extra)

    for step in range(start, end_step):
        lr = get_lr(step, tcfg["warmup_steps"], max_steps, tcfg["learning_rate"], tcfg["min_lr"])
        for group in optimizer.param_groups:
            group["lr"] = lr

        micro = [train_ds.batch(torch.randint(len(train_ds), (B,))) for _ in range(accum)]
        loss, gnorm = train_step(
            model, optimizer, micro, tcfg["grad_clip"], device, amp=amp, amp_dtype=amp_dtype, scaler=scaler
        )

        if step == warm_end:
            sync(device)
            t_meas, tok_meas, excluded = time.perf_counter(), 0, 0.0
        elif t_meas is not None:
            tok_meas += tokens_per_step

        last = step == end_step - 1
        if logger and (step % tcfg["log_interval"] == 0 or last):
            logger.log(step, train_loss=loss.item(), lr=lr, grad_norm=float(gnorm))
        if step % tcfg["eval_interval"] == 0 or last:
            te = time.perf_counter()
            last_loss = loss.item()
            val = evaluate(eval_model, val_ds, device, B, tcfg["eval_batches"], amp, amp_dtype,
                           ctx.rank, ctx.world)
            final_val, best_val = val, min(best_val, val)
            history.append({"step": step, "train_loss": last_loss, "val_loss": val})
            say(
                f"step {step:6d} | train_loss {last_loss:.4f} | val_loss {val:.4f} "
                f"| lr {lr:.2e} | {time.perf_counter() - t0:.1f}s"
            )
            if logger:
                logger.log(step, train_loss=last_loss, val_loss=val, lr=lr)
            checkpoint(step)
            excluded += time.perf_counter() - te

    sync(device)
    wall = time.perf_counter() - t0
    steady = (time.perf_counter() - t_meas - excluded) if t_meas is not None else None
    tps = tok_meas / steady if steady and steady > 0 and tok_meas else None
    peak = peak_tflops_for(env, peak_tflops)
    mfu = (tps * flops_per_token / (peak * 1e12 * ctx.world)) if (tps and peak) else None
    if logger:
        logger.close()

    summary = {
        "config": cfg,
        "seed": seed,
        "strategy": ctx.strategy,
        "world_size": ctx.world,
        "environment": env,
        "corpus": {"path": os.path.basename(data_path), "sha256": file_sha256(data_path),
                   "bytes": os.path.getsize(data_path), "vocab_size": tokenizer.vocab_size},
        "params": raw.num_params(),
        "tokens_per_step": tokens_per_step,
        "amp_dtype_used": str(amp_dtype).replace("torch.", "") if amp else None,
        "precision_note": amp_note,
        "steps": end_step - start,
        "wall_seconds": wall,
        "tokens_per_sec": tps,
        "mfu": mfu,
        "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device.startswith("cuda") else None,
        "final_train_loss": last_loss,
        "final_val_loss": final_val,
        "best_val_loss": None if best_val == float("inf") else best_val,
        "val_perplexity": math.exp(final_val) if final_val is not None else None,
        "val_bits_per_char": final_val / math.log(2) if final_val is not None else None,
        "history": history,
        "checkpoint": ckpt_path,
    }
    if ctx.is_main:
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        say(
            f"done in {wall:.1f}s | val_loss {final_val:.4f} | bits/char {summary['val_bits_per_char']:.3f}"
            + (f" | {tps:,.0f} tok/s" if tps else "")
            + f" | checkpoint {ckpt_path}"
        )
    return summary


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, help="Path to a plain text corpus")
    parser.add_argument("--config", default=None, help="Path to a YAML config (see configs/)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override config max_steps")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", default=None, help="checkpoint to resume from")
    parser.add_argument("--peak-tflops", type=float, default=None, help="device peak, for MFU")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a config value, e.g. --set model.norm=rmsnorm")


def config_from_args(args) -> dict:
    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    for item in args.set:
        key, _, raw_val = item.partition("=")
        section, _, name = key.partition(".")
        cfg[section][name] = yaml.safe_load(raw_val)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the GPT on a text file (single process)")
    add_common_args(parser)
    parser.add_argument("--compile", action="store_true", help="torch.compile the model")
    args = parser.parse_args()
    train(config_from_args(args), args.data, args.out_dir, args.device, args.seed, args.resume,
          args.compile, args.peak_tflops)


if __name__ == "__main__":
    main()
