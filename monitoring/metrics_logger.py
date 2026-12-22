"""JSONL metrics logging (with optional Weights & Biases) and a step timer."""

import json
import os
import time

import torch


class MetricsLogger:
    def __init__(self, log_dir, run_name=None, use_wandb=False, config=None):
        os.makedirs(log_dir, exist_ok=True)
        name = run_name or time.strftime("run_%Y%m%d_%H%M%S")
        self.jsonl_path = os.path.join(log_dir, name + ".jsonl")
        self.fh = open(self.jsonl_path, "a", encoding="utf-8")
        self.wandb = None
        if use_wandb:
            try:
                import wandb

                self.wandb = wandb
                wandb.init(project="distributed-gpt", name=run_name, config=config or {})
            except ImportError:
                pass

    @staticmethod
    def gpu_memory_mb():
        if not torch.cuda.is_available():
            return {"gpu_mem_allocated_mb": 0.0, "gpu_mem_reserved_mb": 0.0}
        return {
            "gpu_mem_allocated_mb": torch.cuda.memory_allocated() / 2**20,
            "gpu_mem_reserved_mb": torch.cuda.memory_reserved() / 2**20,
            "gpu_mem_peak_mb": torch.cuda.max_memory_allocated() / 2**20,
        }

    def log(self, step, **metrics):
        rec = {"step": step, "timestamp": time.time(), **metrics}
        self.fh.write(json.dumps(rec) + "\n")
        self.fh.flush()
        if self.wandb:
            self.wandb.log(rec, step=step)

    def close(self):
        self.fh.close()
        if self.wandb:
            self.wandb.finish()


class StepTimer:
    def __init__(self):
        self.t = time.time()

    def tick(self, tokens_per_step):
        now = time.time()
        dt = now - self.t
        self.t = now
        return {"step_time_ms": dt * 1000, "tokens_per_sec": tokens_per_step / dt if dt else 0}
