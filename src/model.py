"""Decoder-only GPT used by every phase of the engine.

Features (all switchable from the YAML config, all covered by tests):

* ``flash``        - fused ``F.scaled_dot_product_attention`` instead of the explicit
                     softmax(QK^T)V path. Both paths are checked for numerical equivalence.
* ``norm``         - ``"layernorm"`` or ``"rmsnorm"``. RMSNorm routes through the custom CUDA
                     kernel (fp32, CUDA) and falls back to PyTorch everywhere else.
* ``tie_weights``  - share the token-embedding and output-head matrices.
* KV-cache decoding - ``GPT.generate(..., use_cache=True)`` reuses per-layer key/value
                     tensors; it is token-for-token identical to the uncached path (tested).
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from dgpt_kernels import ops as kernel_ops
except ImportError:  # scripts run as `python src/x.py` do not have the repo root on sys.path
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from dgpt_kernels import ops as kernel_ops

KVCache = list  # list[tuple[Tensor, Tensor]], one (k, v) pair per layer, each (B, H, T, head_dim)


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = True
    norm: str = "layernorm"  # "layernorm" | "rmsnorm"
    flash: bool = True  # fused scaled-dot-product attention
    tie_weights: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return kernel_ops.rmsnorm(x, self.weight, self.eps)


def make_norm(config: GPTConfig) -> nn.Module:
    if config.norm == "layernorm":
        return nn.LayerNorm(config.n_embd)
    if config.norm == "rmsnorm":
        return RMSNorm(config.n_embd)
    raise ValueError(f"unknown norm {config.norm!r}; expected 'layernorm' or 'rmsnorm'")


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.flash = config.flash
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Non-persistent boolean causal mask (True = may attend); not stored in checkpoints.
        mask = torch.tril(torch.ones(config.block_size, config.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        """Returns ``y`` (and the updated ``(k, v)`` if ``use_cache``)."""
        B, T, C = x.shape
        head_dim = C // self.n_head
        q, k, v = self.qkv_proj(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        present = (k, v) if use_cache else None
        total = k.size(2)  # number of keys = cached + new

        # query i (new-token index) sits at absolute position total - T + i
        attn_mask = self.mask[total - T : total, :total]  # (T, total), bool
        drop_p = self.dropout if self.training else 0.0
        if self.flash:
            if past is None:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
            elif T == 1:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)  # sees everything
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
            att = att.masked_fill(~attn_mask, float("-inf"))
            att = self.attn_dropout(F.softmax(att, dim=-1))
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.out_proj(y))
        return (y, present) if use_cache else y


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln2 = make_norm(config)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))

    def forward_cached(self, x: torch.Tensor, past):
        a, present = self.attn(self.ln1(x), past=past, use_cache=True)
        x = x + a
        return x + self.mlp(self.ln2(x)), present


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = make_norm(config)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        if config.tie_weights:
            self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Unique parameters (a tied matrix is counted once)."""
        return sum(p.numel() for p in self.parameters())

    def estimate_flops_per_token(self) -> float:
        """Training FLOPs/token ~ 6N + 12*L*d*T (PaLM appendix B; N excludes position emb)."""
        c = self.config
        n = self.num_params() - self.pos_emb.weight.numel()
        return 6.0 * n + 12.0 * c.n_layer * c.n_embd * c.block_size

    def configure_optimizer(
        self, learning_rate: float, weight_decay: float, betas=(0.9, 0.95)
    ) -> torch.optim.Optimizer:
        """AdamW with weight decay on matrices only (not biases / norm gains / 1-D params)."""
        decay = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block_size {self.config.block_size}"
        )
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        return logits, loss

    def forward_cached(self, idx: torch.Tensor, past: KVCache | None = None):
        """Incremental forward: ``idx`` holds only the *new* tokens. Returns (logits, new_past)."""
        B, T = idx.shape
        past_len = 0 if past is None else past[0][0].size(2)
        assert past_len + T <= self.config.block_size, "context exceeds block_size"
        pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        presents = []
        for i, block in enumerate(self.blocks):
            x, present = block.forward_cached(x, None if past is None else past[i])
            presents.append(present)
        return self.head(self.ln_f(x)), presents

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive sampling. ``temperature=0`` is greedy decoding.

        With ``use_cache`` the key/value tensors are reused while the context fits in
        ``block_size``; once it would overflow, the window is re-encoded each step (positions
        are absolute), which is exactly what the uncached path does.
        """
        was_training = self.training
        self.eval()
        past: KVCache | None = None
        bs = self.config.block_size
        for _ in range(max_new_tokens):
            if not use_cache:
                logits, _ = self(idx[:, -bs:])
            elif past is not None and idx.size(1) <= bs:
                logits, past = self.forward_cached(idx[:, -1:], past)
            else:
                logits, past = self.forward_cached(idx[:, -bs:], None)
            logits = logits[:, -1, :]
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        self.train(was_training)
        return idx


if __name__ == "__main__":
    cfg = GPTConfig(vocab_size=65, block_size=32, n_layer=2, n_head=2, n_embd=64)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (4, cfg.block_size))
    logits, loss = model(x, y)
    print(f"params={model.num_params():,} logits={tuple(logits.shape)} loss={loss.item():.3f}")
