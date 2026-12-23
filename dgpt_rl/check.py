"""Does a data-parallel policy-gradient update equal a single-process one? (the RL analogue of verify_equivalence)"""

from __future__ import annotations

import json
import os
import random
import socket
import tempfile

import torch

from parallel import spawn_workers, worker_scope

from .policy import Sample, advantages, learner_update
from .task import EOS, TaskSpec
from .worker import build_model


class _Cfg:
    block_size, n_layer, n_head, n_embd = 32, 2, 2, 32


def make_samples(n_groups: int = 8, group: int = 4, seed: int = 0, model=None) -> list[Sample]:
    """Random on-policy-ish samples: completions drawn from ``model`` itself, so behavior log-probs are exact."""
    rng = random.Random(seed)
    spec = TaskSpec("add", 3)
    out = []
    g = torch.Generator().manual_seed(seed)
    for _ in range(n_groups):
        p = spec.sample(rng)
        rewards, comps, lps = [], [], []
        for _ in range(group):
            ids = list(p.prompt)
            lp_list = []
            with torch.no_grad():
                for _ in range(6):
                    logits, _ = model(torch.tensor([ids]))
                    probs = torch.softmax(logits[0, -1].float(), -1)
                    tok = int(torch.multinomial(probs, 1, generator=g))
                    lp_list.append(float(torch.log(probs[tok])))
                    ids.append(tok)
                    if tok == EOS:
                        break
            comps.append(ids[len(p.prompt):])
            lps.append(lp_list)
            rewards.append(1.0 if comps[-1][:1] == [p.answer[0]] else 0.0)  # a cheap, varied reward
        for r, a, c, lp in zip(rewards, advantages(rewards), comps, lps):
            out.append(Sample(p.prompt + c, len(p.prompt), lp, a, r))
    return out


def _worker(rank, world, port, samples, out_path, micro_batch, done_dir):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world))
    with worker_scope(rank, world, done_dir):
        dist.init_process_group("gloo", rank=rank, world_size=world)
        torch.manual_seed(0)
        raw = build_model(_Cfg)
        model = DDP(raw)
        opt = torch.optim.SGD(raw.parameters(), lr=0.1)
        ordered = sorted(samples, key=lambda s: -len(s.ids))
        learner_update(model, opt, ordered[rank::world], micro_batch=micro_batch, world=world,
                       total_tokens=sum(s.completion_len for s in samples))
        if rank == 0:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({k: v.flatten().tolist() for k, v in raw.state_dict().items()}, f)


def check_ddp_equivalence(world: int = 2, micro_batch: int = 3) -> dict:
    """One SGD step on the same samples: ``world`` DDP ranks (each its shard) vs one process. Returns the max parameter gap."""
    torch.manual_seed(0)
    ref_model = build_model(_Cfg)
    samples = make_samples(model=ref_model)
    samples = samples[: len(samples) - len(samples) % world]
    opt = torch.optim.SGD(ref_model.parameters(), lr=0.1)
    learner_update(ref_model, opt, samples, micro_batch=1000)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "p.json")
        spawn_workers(_worker, (world, port, samples, out, micro_batch), nprocs=world)
        got = json.load(open(out, encoding="utf-8"))
    gap = max(float((torch.tensor(got[k]) - v.flatten()).abs().max()) for k, v in ref_model.state_dict().items())
    torch.manual_seed(0)
    start = build_model(_Cfg).state_dict()
    moved = max(float((v - start[k]).abs().max()) for k, v in ref_model.state_dict().items())  # the step did something
    return {"world": world, "max_abs_param_diff": gap, "passed": gap < 1e-5 and moved > 1e-4, "samples": len(samples),
            "max_abs_param_change": moved}
