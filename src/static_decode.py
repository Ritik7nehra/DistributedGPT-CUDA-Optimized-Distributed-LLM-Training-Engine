"""Greedy decoding with a preallocated KV cache and one CUDA graph per decode step.

Why this exists. The dynamic KV-cache path in ``GPT.generate`` allocates new tensors every step
(``torch.cat`` grows the cache) and issues a few hundred small kernels from Python. On a small
model that host work, not the GPU, sets the step time: the recorded Tesla T4 run needs ~3 ms per
token whether the model has 0.8M or 10.8M parameters, while the bandwidth floor
(``src/roofline.py``) is 0.01-0.2 ms.

The fix has two parts, both of which fix the *shapes* a step sees:

  1. a static cache  - K/V live in buffers of a fixed length and a step writes its slot with
     ``index_copy_`` at a device-side position, so no step allocates;
  2. a CUDA graph    - with fixed shapes and addresses the whole step (embedding, every layer,
     head, argmax, token and position update) is recorded once and replayed with a single launch.

The price: attention runs over the whole buffer with a mask, so each step reads ``max_len``
cached positions, not the current length. ``benchmarks/run_all.py --suites decode_overhead``
measures whether the launch savings outweigh that.

Scope: greedy only (sampling needs graph-safe RNG), one decoder per batch size, and
``prompt + new tokens`` must fit in ``max_len`` (no sliding window).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class StaticDecoder:
    def __init__(self, model, batch: int, max_len: int | None = None, use_graph: bool | None = None):
        cfg = model.config
        self.model = model.eval()
        self.batch = batch
        self.max_len = max_len or cfg.block_size
        if self.max_len > cfg.block_size:
            raise ValueError(f"max_len {self.max_len} exceeds block_size {cfg.block_size}")
        p = next(model.parameters())
        dev, dt = p.device, p.dtype
        head_dim = cfg.n_embd // cfg.n_head
        shape = (cfg.n_layer, batch, cfg.n_head, self.max_len, head_dim)
        self.k = torch.zeros(shape, device=dev, dtype=dt)
        self.v = torch.zeros(shape, device=dev, dtype=dt)
        self.tokens = torch.zeros(batch, self.max_len, device=dev, dtype=torch.long)
        self.pos = torch.zeros(1, device=dev, dtype=torch.long)  # position of the token fed next
        self.slots = torch.arange(self.max_len, device=dev)
        self.graph = None
        if use_graph is None:
            use_graph = dev.type == "cuda"
        if use_graph:
            if dev.type != "cuda":
                raise ValueError("CUDA graphs need a CUDA device")
            self._capture()

    # ------------------------------------------------------------------ one decode step
    @torch.no_grad()
    def _step(self) -> None:
        """Feed ``tokens[:, pos]``; write its K/V at ``pos``; store the argmax at ``pos + 1``.

        Everything is a device tensor op with static shapes, so the step is graph-capturable.
        """
        m = self.model
        tok = self.tokens.index_select(1, self.pos)  # (B, 1)
        x = m.tok_emb(tok) + m.pos_emb(self.pos)  # (B, 1, C)
        mask = (self.slots <= self.pos).view(1, 1, 1, -1)  # True = may attend
        for i, block in enumerate(m.blocks):
            x = x + self._attention(block.attn, i, block.ln1(x), mask)
            x = x + block.mlp(block.ln2(x))
        logits = m.head(m.ln_f(x))[:, -1]
        self.tokens.index_copy_(1, self.pos + 1, logits.argmax(dim=-1, keepdim=True))
        self.pos.add_(1)

    def _attention(self, attn, layer: int, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, _, C = h.shape
        H = attn.n_head
        q, k, v = attn.qkv_proj(h).split(C, dim=2)
        q, k, v = (t.view(B, 1, H, C // H).transpose(1, 2) for t in (q, k, v))  # (B, H, 1, hd)
        self.k[layer].index_copy_(2, self.pos, k)
        self.v[layer].index_copy_(2, self.pos, v)
        y = F.scaled_dot_product_attention(q, self.k[layer], self.v[layer], attn_mask=mask)
        return attn.out_proj(y.transpose(1, 2).reshape(B, 1, C))

    # ------------------------------------------------------------------ CUDA graph
    def _capture(self) -> None:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up library kernels/workspaces outside the capture
            for _ in range(3):
                self._step()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._step()

    # ------------------------------------------------------------------ public API
    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Greedy continuation of ``prompt`` (B, P); returns (B, P + max_new_tokens)."""
        B, P = prompt.shape
        if B != self.batch:
            raise ValueError(f"decoder was built for batch {self.batch}, got {B}")
        if P + max_new_tokens > self.max_len:
            raise ValueError(f"prompt {P} + {max_new_tokens} new tokens exceeds max_len {self.max_len}")
        if max_new_tokens == 0:
            return prompt.clone()
        self.k.zero_()  # stale entries are masked, but keep them finite and deterministic
        self.v.zero_()
        self.tokens.zero_()
        logits, past = self.model.forward_cached(prompt)  # prefill is one big dynamic pass
        for i, (k, v) in enumerate(past):
            self.k[i, :, :, :P] = k
            self.v[i, :, :, :P] = v
        self.tokens[:, :P] = prompt
        self.tokens[:, P] = logits[:, -1].argmax(dim=-1)
        self.pos.fill_(P)
        for _ in range(max_new_tokens - 1):
            if self.graph is not None:
                self.graph.replay()
            else:
                self._step()
        return self.tokens[:, : P + max_new_tokens].clone()
