"""Policy-gradient learning: loss, batching, supervised warm start, greedy evaluation.

Loss (per completion token, PPO-style clipping with a group baseline):

    ratio_t = exp(logp_now - logp_behavior)            1.0 when the samples are on-policy
    loss    = - sum_t min(ratio_t * A, clip(ratio_t, 1-eps, 1+eps) * A) / total_completion_tokens

``A`` is the sample's reward minus the mean reward of the samples drawn for the same prompt. The
denominator is the *global* number of completion tokens, so the loss is a plain sum over samples:
splitting the batch into micro-batches or across data-parallel ranks gives the same gradient.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .task import PAD, TaskSpec, sft_batch


@dataclass
class Sample:
    ids: list[int]  # prompt + completion
    plen: int  # prompt length
    old_logprobs: list[float]  # behavior policy's log-prob of each completion token
    advantage: float
    reward: float
    version: int = 0  # weights version that generated it

    @property
    def completion_len(self) -> int:
        return len(self.ids) - self.plen


def make_microbatches(samples: list[Sample], size: int, length_aware: bool, rng: random.Random | None = None):
    """Chunks of at most ``size`` samples. Length-aware = sort by length first, so each chunk pads little."""
    order = sorted(samples, key=lambda s: len(s.ids)) if length_aware else list(samples)
    if not length_aware:
        (rng or random.Random(0)).shuffle(order)
    return [order[i : i + size] for i in range(0, len(order), size)]


def collate(samples: list[Sample]):
    """Right-padded ids (B, L) and, for the L-1 next-token positions, the completion mask / old log-probs / advantages."""
    width = max(len(s.ids) for s in samples)
    ids = torch.full((len(samples), width), PAD, dtype=torch.long)
    mask = torch.zeros(len(samples), width - 1)
    old = torch.zeros(len(samples), width - 1)
    adv = torch.zeros(len(samples), 1)
    for i, s in enumerate(samples):
        ids[i, : len(s.ids)] = torch.tensor(s.ids)
        mask[i, s.plen - 1 : len(s.ids) - 1] = 1.0  # position j predicts token j+1
        old[i, s.plen - 1 : len(s.ids) - 1] = torch.tensor(s.old_logprobs)
        adv[i, 0] = s.advantage
    return ids, mask, old, adv


def rl_loss(model, batch, denominator: float, clip: float = 0.2):
    ids, mask, old, adv = batch
    logits, _ = model(ids[:, :-1])
    logp = torch.log_softmax(logits.float(), dim=-1).gather(2, ids[:, 1:, None])[:, :, 0]
    ratio = torch.exp(logp - old)
    surrogate = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - clip, 1 + clip) * adv)
    loss = -(surrogate * mask).sum() / denominator
    with torch.no_grad():
        n = mask.sum().clamp_min(1)
        stats = {"ratio_mean": float((ratio * mask).sum() / n),
                 "clipped": float((((ratio > 1 + clip) | (ratio < 1 - clip)).float() * mask).sum() / n),
                 "processed_positions": int(mask.numel())}
    return loss, stats


def learner_update(model, optimizer, samples: list[Sample], *, micro_batch: int = 64, length_aware: bool = True,
                   clip: float = 0.2, grad_clip: float = 1.0, world: int = 1, total_tokens: int | None = None,
                   rng: random.Random | None = None) -> dict:
    """One optimizer step on ``samples`` (this rank's share). ``model`` may be wrapped in DDP.

    All ranks must pass the same number of micro-batches (equal-sized shards) because DDP reduces on
    the last one. DDP *averages* gradients over ranks, so each rank divides by ``total_tokens / world``
    where ``total_tokens`` is the number of completion tokens in the whole batch (all ranks' shards);
    the average of the ranks' sums is then the single-process gradient. Leave it ``None`` only when
    ``world == 1``.
    """
    if total_tokens is None:
        if world != 1:
            raise ValueError("pass total_tokens (the whole batch's completion tokens) when world > 1")
        total_tokens = sum(s.completion_len for s in samples)
    denominator = max(1.0, total_tokens / world)
    chunks = make_microbatches(samples, micro_batch, length_aware, rng)
    optimizer.zero_grad(set_to_none=True)
    loss_sum, positions, useful, clipped, ratio = 0.0, 0, 0, 0.0, 0.0
    for i, chunk in enumerate(chunks):
        batch = collate(chunk)
        sync = model.no_sync() if (i < len(chunks) - 1 and hasattr(model, "no_sync")) else _null()
        with sync:
            loss, st = rl_loss(model, batch, denominator)
            loss.backward()
        loss_sum += float(loss.detach())
        positions += st["processed_positions"]
        useful += sum(len(s.ids) - 1 for s in chunk)
        clipped += st["clipped"] * len(chunk)
        ratio += st["ratio_mean"] * len(chunk)
    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {"loss": loss_sum * world, "grad_norm": float(gnorm), "micro_batches": len(chunks),
            "processed_positions": positions, "useful_positions": useful,
            "padding_fraction": 1 - useful / max(1, positions),
            "clipped_fraction": clipped / max(1, len(samples)), "ratio_mean": ratio / max(1, len(samples))}


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def advantages(rewards: list[float]) -> list[float]:
    """Reward minus the group mean (the baseline that does not need a value network)."""
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def sft_pretrain(model, steps: int, batch: int = 128, lr: float = 3e-3, spec: TaskSpec | None = None, seed: int = 0) -> float:
    """Supervised warm start on correct sums; returns the final loss. RL then improves a model that is partly right."""
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    loss = float("nan")
    for _ in range(steps):
        ids, mask = sft_batch(rng, batch, spec or TaskSpec(), model.config.block_size)
        logits, _ = model(ids[:, :-1])
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="none")
        m = mask[:, 1:].reshape(-1)
        loss_t = (nll * m).sum() / m.sum()
        opt.zero_grad()
        loss_t.backward()
        opt.step()
        loss = loss_t.item()
    return loss
