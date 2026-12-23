"""Checkpointing and recovery.

A checkpoint is *two* files so that serving never has to unpickle arbitrary objects:

* ``ckpt.pt``              - model weights, model config, step and small metadata.
                             Loadable with ``torch.load(..., weights_only=True)``.
* ``ckpt.pt.train_state``  - optimizer state and RNG state (python / numpy / torch / CUDA),
                             needed only to resume training exactly. The NumPy RNG state is stored
                             as a tensor, so this file also loads with ``weights_only=True``.
                             Files written by older versions (a pickled NumPy array) still load, but
                             only through the unsafe path and with a warning: resume from your own
                             checkpoints only, or run ``scripts/convert_checkpoint.py``.

Both are written atomically (``.tmp`` + ``os.replace``).
"""

from __future__ import annotations

import os
import random
import warnings
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np
import torch

TRAIN_STATE_SUFFIX = ".train_state"


def _numpy_state_to_safe(state: tuple) -> tuple:
    """``np.random.get_state()`` with its uint32 key array as an int64 tensor (plain-data pickle)."""
    name, keys, pos, has_gauss, cached = state
    return (name, torch.from_numpy(np.asarray(keys).astype(np.int64)), int(pos), int(has_gauss), float(cached))


def _numpy_state_from_saved(state: tuple) -> tuple:
    name, keys, pos, has_gauss, cached = state
    if isinstance(keys, torch.Tensor):  # current format; older files hold the ndarray itself
        keys = keys.numpy().astype(np.uint32)
    return (name, keys, pos, has_gauss, cached)


def _load_train_state(path: str, map_location: str) -> dict:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:  # an older file with a pickled ndarray: fall back, loudly
        warnings.warn(
            f"{path} was written by an older version and can only be loaded by unpickling arbitrary objects. "
            "Only resume from checkpoints you created yourself.", stacklevel=3)
        return torch.load(path, map_location=map_location, weights_only=False)


def _atomic_save(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    model_config: Any,
    extra: dict | None = None,
) -> None:
    payload = {
        "model": model.state_dict(),
        "step": step,
        "config": asdict(model_config) if is_dataclass(model_config) else dict(model_config),
    }
    if extra:
        payload.update(extra)
    _atomic_save(payload, path)

    if optimizer is not None:
        state = {
            "optimizer": optimizer.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": _numpy_state_to_safe(np.random.get_state()),
                "torch": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        _atomic_save(state, path + TRAIN_STATE_SUFFIX)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
    restore_rng: bool = True,
) -> int:
    """Restore weights (and optimizer / RNG when available). Returns the saved step."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(payload["model"])

    state_path = path + TRAIN_STATE_SUFFIX
    if optimizer is not None and os.path.exists(state_path):
        state = _load_train_state(state_path, map_location)
        optimizer.load_state_dict(state["optimizer"])
        if restore_rng and state.get("rng_state"):
            rng = state["rng_state"]
            random.setstate(rng["python"])
            np.random.set_state(_numpy_state_from_saved(rng["numpy"]))
            torch.set_rng_state(rng["torch"].cpu())
            if rng.get("torch_cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])
    return int(payload.get("step", 0))


def load_for_inference(checkpoint_path: str, device: str = "cpu", tokenizer_path: str | None = None):
    """Build (model, tokenizer) from a checkpoint without touching optimizer/RNG state."""
    from model import GPT, GPTConfig
    from tokenizer import CharTokenizer

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    tok_path = tokenizer_path or os.path.join(os.path.dirname(checkpoint_path), "tokenizer.json")
    tokenizer = CharTokenizer.load(tok_path)
    model = GPT(GPTConfig(**payload["config"])).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, tokenizer, payload
