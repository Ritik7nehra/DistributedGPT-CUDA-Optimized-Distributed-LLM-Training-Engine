"""Paged KV cache: fixed-size blocks, per-sequence block tables, ref-counted prefix sharing.

Why paging. A contiguous cache must reserve ``max_len`` slots per request up front, so a request
that ends up using 40 of 256 slots wastes 84% of its reservation and the server runs out of
memory long before it runs out of work. Paging hands out small blocks on demand: the waste is
bounded by one partly filled block per sequence. A contiguous cache is simply the special case
``block_size == max_len`` (one block per sequence), which is how the benchmark compares the two.

Layout. K and V live in two pools of shape ``(layers, num_blocks * block_size, heads, head_dim)``
so a *slot* is one row of the pool: ``slot = block_id * block_size + offset``. A block table maps a
sequence's logical blocks to physical blocks. Reads gather rows by slot index, writes scatter them.

Prefix caching. A *full* block is identified by the chain ``hash(parent_hash, its tokens)``, so
two requests that start with the same tokens find the same blocks and share them (reference
counted) instead of recomputing and storing the prefix twice. A shared block is immutable, which is
why only full blocks are shared: a sequence only ever appends into its own partial last block.
A freed block that is still indexed becomes *evictable* (kept for future hits, reclaimed LRU-first
when the free list runs dry).
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field

import torch


@dataclass
class _Seq:
    blocks: list[int] = field(default_factory=list)
    length: int = 0  # tokens whose K/V are stored
    registered: int = 0  # leading full blocks already offered to the prefix index
    parent_hash: int = 0  # chain hash of the last registered block


class PagedKVCache:
    def __init__(self, n_layer: int, n_head: int, head_dim: int, num_blocks: int, block_size: int,
                 device="cpu", dtype=torch.float32, enable_prefix_cache: bool = True):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks, self.block_size = num_blocks, block_size
        self.enable_prefix_cache = enable_prefix_cache
        shape = (n_layer, num_blocks * block_size, n_head, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.device = torch.device(device)
        self._free: deque[int] = deque(range(num_blocks))
        self._ref = [0] * num_blocks
        self._index: dict[int, int] = {}  # chain hash -> block id
        self._hash: list[int | None] = [None] * num_blocks  # chain hash of an indexed block
        self._parent: list[int] = [0] * num_blocks
        self._tokens: list[tuple[int, ...] | None] = [None] * num_blocks
        self._evictable: OrderedDict[int, None] = OrderedDict()  # ref == 0 and indexed, LRU first
        self.seqs: dict[int, _Seq] = {}
        # prefix-cache accounting (tokens), reset by the caller between experiments if wanted
        self.prompt_tokens_seen = 0
        self.prompt_tokens_cached = 0

    # ------------------------------------------------------------------ block accounting
    @property
    def num_available(self) -> int:
        """Blocks that can be handed out right now (free + evictable)."""
        return len(self._free) + len(self._evictable)

    def _take_block(self) -> int | None:
        if self._free:
            b = self._free.popleft()
        elif self._evictable:
            b, _ = self._evictable.popitem(last=False)  # least recently used
            self._unindex(b)
        else:
            return None
        self._ref[b] = 1
        return b

    def _unindex(self, b: int) -> None:
        h = self._hash[b]
        if h is not None and self._index.get(h) == b:
            del self._index[h]
        self._hash[b] = None
        self._tokens[b] = None

    def _retain(self, b: int) -> None:
        if self._ref[b] == 0:
            self._evictable.pop(b, None)
        self._ref[b] += 1

    def _release(self, b: int) -> None:
        assert self._ref[b] > 0, "double free"
        self._ref[b] -= 1
        if self._ref[b] == 0:
            h = self._hash[b]
            if self.enable_prefix_cache and h is not None and self._index.get(h) == b:
                self._evictable[b] = None  # keep the content for future prefix hits
            else:
                self._unindex(b)
                self._free.append(b)

    # ------------------------------------------------------------------ prefix lookup
    def _chain(self, parent: int, block_tokens: tuple[int, ...]) -> int:
        return hash((parent, block_tokens))

    def match_prefix(self, tokens: list[int]) -> list[int]:
        """Physical blocks holding the longest cached full-block prefix of ``tokens``.

        At least one token is always left uncached: its logits are needed to sample the next token.
        """
        if not self.enable_prefix_cache:
            return []
        bs, out, parent = self.block_size, [], 0
        for i in range((len(tokens) - 1) // bs):
            chunk = tuple(tokens[i * bs : (i + 1) * bs])
            key = self._chain(parent, chunk)
            b = self._index.get(key)
            if b is None or self._tokens[b] != chunk or self._parent[b] != parent:
                break  # (a hash collision is rejected by comparing the actual tokens)
            out.append(b)
            parent = key
        return out

    def blocks_for(self, n_tokens: int) -> int:
        return -(-n_tokens // self.block_size)

    def can_allocate(self, tokens: list[int], reserve: int = 0) -> bool:
        matched = self.match_prefix(tokens)
        revived = sum(1 for b in matched if self._ref[b] == 0)  # evictable blocks a hit takes back
        need = self.blocks_for(len(tokens)) - len(matched)
        return need <= self.num_available - revived - reserve

    # ------------------------------------------------------------------ sequence lifecycle
    def allocate(self, seq_id: int, tokens: list[int], reserve: int = 0) -> int | None:
        """Reserve blocks for ``tokens`` (the prompt, or prompt + output when resuming).

        Returns the number of leading tokens already cached (a multiple of ``block_size``) or None
        if the blocks are not available, in which case nothing has changed.
        """
        assert seq_id not in self.seqs, f"sequence {seq_id} already allocated"
        if not self.can_allocate(tokens, reserve):
            return None
        matched = self.match_prefix(tokens)
        for b in matched:
            self._retain(b)
        seq = _Seq(blocks=list(matched), length=0, registered=len(matched))
        if matched:
            seq.parent_hash = self._hash[matched[-1]]
        for _ in range(self.blocks_for(len(tokens)) - len(matched)):
            seq.blocks.append(self._take_block())
        cached = len(matched) * self.block_size
        seq.length = cached
        self.seqs[seq_id] = seq
        self.prompt_tokens_seen += len(tokens)
        self.prompt_tokens_cached += cached
        return cached

    def append_slot(self, seq_id: int) -> bool:
        """Make room for one more token; False if a new block is needed and none is available."""
        seq = self.seqs[seq_id]
        if seq.length < len(seq.blocks) * self.block_size:
            return True
        b = self._take_block()
        if b is None:
            return False
        seq.blocks.append(b)
        return True

    def free(self, seq_id: int) -> None:
        seq = self.seqs.pop(seq_id)
        for b in seq.blocks:
            self._release(b)

    def length(self, seq_id: int) -> int:
        return self.seqs[seq_id].length

    def set_length(self, seq_id: int, n: int) -> None:
        seq = self.seqs[seq_id]
        assert n <= len(seq.blocks) * self.block_size
        seq.length = n

    def slot(self, seq_id: int, pos: int) -> int:
        seq = self.seqs[seq_id]
        return seq.blocks[pos // self.block_size] * self.block_size + pos % self.block_size

    def slots(self, seq_id: int, start: int, stop: int) -> torch.Tensor:
        seq = self.seqs[seq_id]
        pos = torch.arange(start, stop)
        blocks = torch.tensor(seq.blocks, dtype=torch.long)
        return (blocks[pos // self.block_size] * self.block_size + pos % self.block_size).to(self.device)

    def register(self, seq_id: int, tokens: list[int]) -> None:
        """Offer this sequence's newly *full* blocks to the prefix index.

        ``tokens`` is the sequence's full token list; only the first ``length`` are stored.
        """
        if not self.enable_prefix_cache:
            return
        seq, bs = self.seqs[seq_id], self.block_size
        for i in range(seq.registered, seq.length // bs):
            chunk = tuple(tokens[i * bs : (i + 1) * bs])
            key = self._chain(seq.parent_hash, chunk)
            b = seq.blocks[i]
            if key not in self._index:  # first block with this content wins; a twin stays private
                self._index[key] = b
                self._hash[b], self._parent[b], self._tokens[b] = key, seq.parent_hash, chunk
            seq.parent_hash = key
            seq.registered = i + 1

    # ------------------------------------------------------------------ K/V access
    def write(self, layer: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        """Scatter ``k``/``v`` of shape (T, heads, head_dim) into ``slots`` (T,)."""
        self.k[layer].index_copy_(0, slots, k)
        self.v[layer].index_copy_(0, slots, v)

    def gather_prefix(self, seq_id: int, n: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """First ``n`` cached positions per layer as ``(1, heads, n, head_dim)`` (for ``forward_cached``)."""
        idx = self.slots(seq_id, 0, n)
        return [(self.k[i][idx].transpose(0, 1).unsqueeze(0), self.v[i][idx].transpose(0, 1).unsqueeze(0))
                for i in range(self.k.size(0))]

    # ------------------------------------------------------------------ statistics
    def stats(self) -> dict:
        """Memory state. Internal fragmentation = allocated slots no token occupies / allocated slots."""
        bs = self.block_size
        fill: dict[int, int] = {}
        for seq in self.seqs.values():
            for i, b in enumerate(seq.blocks):
                fill[b] = max(fill.get(b, 0), min(bs, max(0, seq.length - i * bs)))
        used = len(fill)
        live = sum(fill.values())
        return {
            "used_blocks": used, "free_blocks": len(self._free), "cached_blocks": len(self._evictable),
            "allocated_slots": used * bs, "live_tokens": live,
            "fragmentation": (1 - live / (used * bs)) if used else 0.0,
            "utilization": used / self.num_blocks,
            "prefix_hit_rate": (self.prompt_tokens_cached / self.prompt_tokens_seen) if self.prompt_tokens_seen else 0.0,
        }

    def check_invariants(self) -> None:
        """Raise AssertionError if the books do not balance (used by the tests)."""
        refs = [0] * self.num_blocks
        for seq in self.seqs.values():
            for b in seq.blocks:
                refs[b] += 1
        assert refs == self._ref, "reference counts disagree with block tables"
        free, ev = set(self._free), set(self._evictable)
        used = {b for b in range(self.num_blocks) if self._ref[b] > 0}
        assert not (free & ev) and not (free & used) and not (ev & used), "a block is in two states"
        assert len(free) + len(ev) + len(used) == self.num_blocks, "a block is lost"
        assert len(self._free) == len(free), "duplicate in free list"
        for b in ev:
            assert self._hash[b] is not None and self._index.get(self._hash[b]) == b
