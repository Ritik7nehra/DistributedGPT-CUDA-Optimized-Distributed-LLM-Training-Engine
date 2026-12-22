"""Load a trained checkpoint and sample text from a prompt."""

from __future__ import annotations

import argparse
import time

import torch

from checkpoint_utils import load_for_inference
from envinfo import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample text from a trained checkpoint")
    parser.add_argument("--checkpoint", required=True, help="Path to ckpt.pt")
    parser.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (defaults next to checkpoint)")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--no-cache", action="store_true", help="disable the KV cache")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = pick_device(args.device)
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model, tokenizer, _ = load_for_inference(args.checkpoint, device, args.tokenizer)

    ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    t = time.perf_counter()
    out = model.generate(
        ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        use_cache=not args.no_cache,
    )
    dt = time.perf_counter() - t
    print(tokenizer.decode(out[0].tolist()))
    print(f"\n[{args.max_new_tokens / dt:.0f} tokens/s on {device}, cache={'off' if args.no_cache else 'on'}]")


if __name__ == "__main__":
    main()
