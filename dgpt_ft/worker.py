"""One rank of a fault-tolerant DDP training job (gloo/CPU or nccl/GPU), launched by ``Supervisor``.

The training data is a pure function of ``(seed, step, rank)``, dropout is off, and the checkpoint
holds weights + optimizer, so a run restarted from a checkpoint replays exactly the steps the failed
run would have taken: its loss curve is the uninterrupted curve.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta

import torch

from .faults import Fault, active_faults, fire

PHASES = {"begin": 0, "forward_done": 1, "backward_start": 2, "step_done": 3, "done": 4}


@dataclass
class FTConfig:
    world: int = 2
    steps: int = 40
    ckpt_every: int = 10
    seed: int = 0
    batch: int = 8
    lr: float = 3e-3
    vocab: int = 32
    n_layer: int = 2
    n_head: int = 2
    n_embd: int = 64
    block_size: int = 32
    corpus_tokens: int = 20_000
    threads: int = 2
    collective_timeout_s: float = 30.0  # backstop: a collective that waits this long raises
    straggler_threshold: float = 1.5
    straggler_consecutive: int = 3
    straggler_min_excess_s: float = 0.004
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "FTConfig":
        return FTConfig(**d)


# ----------------------------------------------------------------------------- data (pure functions)
def make_corpus(vocab: int, n_tokens: int, seed: int) -> torch.Tensor:
    """A learnable stream: every token is followed by one of three fixed successors."""
    g = torch.Generator().manual_seed(seed)
    successors = torch.randint(0, vocab, (vocab, 3), generator=g)
    choice = torch.randint(0, 3, (n_tokens,), generator=g)
    out = torch.empty(n_tokens, dtype=torch.long)
    out[0] = 0
    for i in range(1, n_tokens):  # sequential by nature
        out[i] = successors[out[i - 1], choice[i]]
    return out


def batch_for(corpus: torch.Tensor, step: int, rank: int, seed: int, batch: int, block: int):
    """The batch rank ``rank`` trains on at ``step``: same arguments, same tensors, in any process."""
    g = torch.Generator().manual_seed((seed * 1_000_003 + step) * 1009 + rank)
    start = torch.randint(0, len(corpus) - block - 1, (batch,), generator=g)
    idx = start[:, None] + torch.arange(block + 1)[None, :]
    seq = corpus[idx]
    return seq[:, :-1], seq[:, 1:]


# ----------------------------------------------------------------------------- liveness
class Heartbeat:
    """Each rank publishes (attempt, step, phase, time) atomically; the supervisor reads them."""

    def __init__(self, run_dir: str, rank: int, attempt: int):
        self.dir = os.path.join(run_dir, "hb")
        os.makedirs(self.dir, exist_ok=True)
        self.path, self.rank, self.attempt = os.path.join(self.dir, f"rank{rank}.json"), rank, attempt

    def beat(self, step: int, phase: str) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"attempt": self.attempt, "step": step, "phase": phase, "t": time.time()}, f)
        os.replace(tmp, self.path)


def read_heartbeats(run_dir: str, world: int, attempt: int) -> dict:
    """{rank: beat} for beats written by ``attempt`` (older attempts' files are ignored)."""
    out = {}
    for r in range(world):
        try:
            with open(os.path.join(run_dir, "hb", f"rank{r}.json"), encoding="utf-8") as f:
                b = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        if b.get("attempt") == attempt:
            out[r] = b
    return out


def diagnose_hang(beats: dict, world: int) -> list[int]:
    """Ranks that made the least progress: when everyone blocks in a collective, they are the ones that never arrived.

    A rank that has not reported at all counts as having made none. Returns [] when all ranks are at the
    same point (a hang inside the collective itself: the culprit cannot be told apart from the heartbeats).
    """
    progress = {r: ((beats[r]["step"], PHASES.get(beats[r]["phase"], 0)) if r in beats else (-1, -1)) for r in range(world)}
    lowest = min(progress.values())
    if lowest == max(progress.values()):
        return []
    return sorted(r for r, p in progress.items() if p == lowest)


def _append(path: str, obj: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()


# ----------------------------------------------------------------------------- the worker
def worker_main(rank: int, cfg_dict: dict, port: int, run_dir: str, attempt: int, fault_dicts: list) -> None:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from envinfo import sync
    from model import GPT, GPTConfig
    from parallel import finish_worker

    from . import ckpt
    from .straggler import StragglerDetector

    cfg = FTConfig.from_dict(cfg_dict)
    faults = [Fault.from_dict(d) for d in fault_dicts]
    world = cfg.world
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    use_cuda = torch.cuda.is_available() and torch.cuda.device_count() >= world
    if use_cuda:
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(cfg.threads)
    device = f"cuda:{rank}" if use_cuda else "cpu"
    hb = Heartbeat(run_dir, rank, attempt)
    hb.beat(-1, "begin")
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=world,
                            timeout=timedelta(seconds=cfg.collective_timeout_s))

    model_cfg = GPTConfig(vocab_size=cfg.vocab, block_size=cfg.block_size, n_layer=cfg.n_layer, n_head=cfg.n_head,
                          n_embd=cfg.n_embd, dropout=0.0)
    torch.manual_seed(cfg.seed)
    raw = GPT(model_cfg).to(device)
    # Not syncing buffers each forward: otherwise every forward starts with a collective, so a fast rank's forward time
    # would include waiting for the slow one and the straggler would be invisible. The model's buffers are
    # constant (identical on every rank), so there is nothing to broadcast.
    import inspect

    no_sync_buffers = ({"forward_sync_buffers": False}
                       if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters else {"broadcast_buffers": False})
    model = DDP(raw, device_ids=[rank] if use_cuda else None, **no_sync_buffers)
    opt = torch.optim.AdamW(raw.parameters(), lr=cfg.lr)
    corpus = make_corpus(cfg.vocab, cfg.corpus_tokens, cfg.seed)
    start = ckpt.restore(run_dir, raw, opt)
    if rank == 0:
        _append(os.path.join(run_dir, "events.jsonl"),
                {"t": time.time(), "attempt": attempt, "event": "start", "resume_step": start})
    detector = StragglerDetector(world, cfg.straggler_threshold, cfg.straggler_consecutive,
                                 cfg.straggler_min_excess_s) if world > 1 else None

    for step in range(start, cfg.steps):
        hb.beat(step, "begin")
        for f in active_faults(faults, rank, step, attempt, "begin"):
            fire(f, run_dir, attempt)
        x, y = (t.to(device) for t in batch_for(corpus, step, rank, cfg.seed, cfg.batch, cfg.block_size))

        t0 = time.perf_counter()
        for f in active_faults(faults, rank, step, attempt, "forward"):
            fire(f, run_dir, attempt)  # a slow rank is slow inside the timed region
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        sync(device)  # on a GPU the forward is only queued until here
        t_fwd = time.perf_counter() - t0
        hb.beat(step, "forward_done")
        for f in active_faults(faults, rank, step, attempt, "after_forward"):
            fire(f, run_dir, attempt)

        hb.beat(step, "backward_start")
        loss.backward()  # the gradient all-reduce happens here: it waits for every rank
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        mean_loss = loss.detach().clone()
        dist.all_reduce(mean_loss)
        mean_loss /= world
        fwd_times = [torch.zeros(1, device=device) for _ in range(world)]
        dist.all_gather(fwd_times, torch.tensor([t_fwd], device=device))
        hb.beat(step, "step_done")

        if rank == 0:
            times = [float(t) for t in fwd_times]
            _append(os.path.join(run_dir, "losses.jsonl"),
                    {"t": time.time(), "attempt": attempt, "step": step, "loss": float(mean_loss), "fwd_s": times})
            for ev in detector.update(step, times) if detector else []:
                _append(os.path.join(run_dir, "events.jsonl"),
                        {"t": time.time(), "attempt": attempt, "event": ev.kind, **ev.to_dict()})
            if (step + 1) % cfg.ckpt_every == 0 or step == cfg.steps - 1:
                def die_mid_save(step=step):
                    for f in active_faults(faults, rank, step, attempt, "checkpoint"):
                        fire(f, run_dir, attempt)
                ts = time.perf_counter()
                ckpt.save_atomic(run_dir, step, raw, opt, model_cfg, between_files=die_mid_save)
                _append(os.path.join(run_dir, "events.jsonl"),
                        {"t": time.time(), "attempt": attempt, "event": "checkpoint", "step": step,
                         "seconds": time.perf_counter() - ts})

    hb.beat(cfg.steps, "done")
    dist.barrier()
    finish_worker(0)  # results are on disk; skip interpreter/process-group teardown
