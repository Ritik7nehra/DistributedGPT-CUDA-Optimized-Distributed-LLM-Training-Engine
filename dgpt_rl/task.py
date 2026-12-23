"""A toy task with a checkable answer: add two integers, written out character by character.

    prompt      "37+25="
    completion  "62\\n"          (the newline is the end-of-sequence token)

A completion earns reward 1.0 if it ends with the end token and the digits before it are exactly
the sum, else 0.0. Operand sizes vary (1..max_digits digits), so correct completions are 2 to
max_digits+2 tokens long; a policy that does not stop generates until the token budget runs out,
which is what makes rollout lengths vary - and long rollouts straggle.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

SYMBOLS = "0123456789+=\n"
EOS = SYMBOLS.index("\n")  # 12
PAD = len(SYMBOLS)  # 13
VOCAB_SIZE = len(SYMBOLS) + 1


def encode(text: str) -> list[int]:
    return [SYMBOLS.index(c) for c in text]


def decode(tokens) -> str:
    return "".join(SYMBOLS[t] for t in tokens if t < len(SYMBOLS))


@dataclass(frozen=True)
class TaskSpec:
    """Which problems are drawn.

    kind "add":  "37+25=" -> "62\n"; operands have 1..max_digits digits, so correct answers are short and similar in length.
    kind "copy": "4815162342=" -> "4815162342\n"; the length of the string is the length of the answer. Most strings are short
                 (1..short_hi) and a fraction ``long_fraction`` are long (long_lo..long_hi), giving the heavy-tailed rollout
                 lengths of reasoning-style generation.
    """
    kind: str = "add"
    max_digits: int = 3
    short_hi: int = 4
    long_lo: int = 12
    long_hi: int = 20
    long_fraction: float = 0.15

    def __post_init__(self):
        if self.kind not in ("add", "copy"):
            raise ValueError(f"unknown task {self.kind!r}")

    @property
    def max_prompt_len(self) -> int:
        return 2 * self.max_digits + 2 if self.kind == "add" else self.long_hi + 1

    @property
    def max_answer_len(self) -> int:
        return self.max_digits + 2 if self.kind == "add" else self.long_hi + 1

    def sample(self, rng: random.Random) -> "Problem":
        if self.kind == "add":
            return Problem("add", _operand(rng, rng.randint(1, self.max_digits)), _operand(rng, rng.randint(1, self.max_digits)))
        n = rng.randint(self.long_lo, self.long_hi) if rng.random() < self.long_fraction else rng.randint(1, self.short_hi)
        return Problem("copy", text="".join(rng.choice("0123456789") for _ in range(n)))


@dataclass(frozen=True)
class Problem:
    kind: str = "add"
    a: int = 0
    b: int = 0
    text: str = ""

    @property
    def prompt(self) -> list[int]:
        return encode(f"{self.a}+{self.b}=" if self.kind == "add" else f"{self.text}=")

    @property
    def target(self) -> str:
        return str(self.a + self.b) if self.kind == "add" else self.text

    @property
    def answer(self) -> list[int]:
        return encode(self.target + "\n")

    @property
    def expected_len(self) -> int:
        """Tokens of a correct completion, including the end token: known up front, so usable for scheduling."""
        return len(self.target) + 1


def _operand(rng: random.Random, digits: int) -> int:
    lo = 0 if digits == 1 else 10 ** (digits - 1)
    return rng.randint(lo, 10**digits - 1)


def sample_problem(rng: random.Random, max_digits: int = 3) -> Problem:
    return TaskSpec("add", max_digits).sample(rng)


def reward(problem: Problem, completion: list[int]) -> float:
    """1.0 iff the completion is the correct string followed by the end token (generation stops at it)."""
    if EOS not in completion:
        return 0.0
    return 1.0 if decode(completion[: completion.index(EOS)]) == problem.target else 0.0


def sft_batch(rng: random.Random, n: int, spec: TaskSpec, block_size: int):
    """Supervised examples: ids (n, L) padded with PAD, and a mask that is 1 on the answer tokens only."""
    seqs, plens = [], []
    for _ in range(n):
        p = spec.sample(rng)
        seqs.append(p.prompt + p.answer)
        plens.append(len(p.prompt))
    width = min(block_size, max(len(s) for s in seqs))
    ids = torch.full((n, width), PAD, dtype=torch.long)
    mask = torch.zeros(n, width)
    for i, (s, pl) in enumerate(zip(seqs, plens)):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, pl : len(s)] = 1.0
    return ids, mask
