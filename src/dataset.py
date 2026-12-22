"""
Next-token-prediction dataset over a single tokenized text corpus.

Loads the whole encoded corpus into memory as a 1D tensor of token ids
(fine for the character-level baseline) and yields fixed-length
(input, target) windows, where target is input shifted by one position.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import Dataset

from tokenizer import CharTokenizer


class TextDataset(Dataset):
    def __init__(self, data: torch.Tensor, block_size: int):
        if data.numel() <= block_size:
            raise ValueError(
                f"Corpus has {data.numel()} tokens but block_size={block_size}; "
                "need at least block_size + 1 tokens."
            )
        self.data = data
        self.block_size = block_size

    def __len__(self) -> int:
        return self.data.numel() - self.block_size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y

    def batch(self, indices: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather many windows at once: (B,) start offsets -> x, y of shape (B, block_size).

        Uses a zero-copy sliding-window view, so there is no per-sample Python overhead
        (this is what the training loops use instead of a DataLoader).
        """
        windows = self.data.unfold(0, self.block_size + 1, 1)[indices]
        return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()

    def eval_indices(self, n: int) -> torch.Tensor:
        """``n`` evenly spaced window starts: a fixed validation set, identical on every call."""
        n = min(n, len(self))
        return torch.linspace(0, len(self) - 1, n).long()


def load_dataset(
    path: str, block_size: int, train_split: float = 0.9
) -> Tuple[TextDataset, TextDataset, CharTokenizer]:
    """Reads a text file, builds a tokenizer, and splits into train/val.

    Small corpora are handled explicitly: the validation split is enlarged to at least
    ``block_size + 1`` tokens (taking them from the training side), and a clear error is
    raised if the corpus cannot supply two such windows.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = CharTokenizer.from_text(text)
    ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    min_part = block_size + 1
    if ids.numel() < 2 * min_part:
        raise ValueError(
            f"Corpus has {ids.numel()} tokens; need at least {2 * min_part} "
            f"(block_size={block_size}) for a train/validation split. "
            "Use a larger corpus or a smaller block_size."
        )
    split_idx = min(int(len(ids) * train_split), len(ids) - min_part)
    split_idx = max(split_idx, min_part)
    train_ids, val_ids = ids[:split_idx], ids[split_idx:]

    train_ds = TextDataset(train_ids, block_size)
    val_ds = TextDataset(val_ids, block_size)
    return train_ds, val_ds, tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Sanity-check the dataset pipeline")
    parser.add_argument("--data", required=True, help="Path to a plain text file")
    parser.add_argument("--block-size", type=int, default=64)
    args = parser.parse_args()

    train_ds, val_ds, tok = load_dataset(args.data, args.block_size)
    x, y = train_ds[0]
    print(f"vocab_size={tok.vocab_size} train_len={len(train_ds)} val_len={len(val_ds)}")
    print(f"x={x.tolist()}")
    print(f"y={y.tolist()}")
