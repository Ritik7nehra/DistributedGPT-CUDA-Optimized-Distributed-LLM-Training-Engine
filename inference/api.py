"""FastAPI inference service: single and batched generation with a KV cache.

    CHECKPOINT=checkpoints/ckpt.pt uvicorn inference.api:app --host 0.0.0.0 --port 8000

Security notes: checkpoints are loaded with ``torch.load(weights_only=True)`` (no pickle code
execution), and ``/reload`` only accepts files inside the directory of the startup checkpoint.
"""

from __future__ import annotations

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT))

from checkpoint_utils import load_for_inference  # noqa: E402
from envinfo import pick_device  # noqa: E402

STATE: dict = {"model": None, "tokenizer": None, "device": None, "checkpoint_path": None, "step": None}


def load_model(path: str, device: str | None = None) -> None:
    device = device or pick_device()
    model, tokenizer, payload = load_for_inference(path, device)
    STATE.update(model=model, tokenizer=tokenizer, device=device, checkpoint_path=str(path),
                 step=payload.get("step"))


def _allowed_root() -> Path:
    return Path(os.environ.get("CHECKPOINT", "checkpoints/ckpt.pt")).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.environ.get("CHECKPOINT", "checkpoints/ckpt.pt")
    if os.path.exists(path):
        load_model(path)
    yield


app = FastAPI(title="distributed-gpt inference API", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(100, ge=1, le=1000)
    temperature: float = Field(0.8, ge=0, le=5, description="0 = greedy")
    top_k: int | None = Field(50, ge=1)
    use_cache: bool = True


class BatchRequest(BaseModel):
    prompts: list[str] = Field(..., min_length=1, max_length=64)
    max_new_tokens: int = Field(100, ge=1, le=1000)
    temperature: float = Field(0.8, ge=0, le=5)
    top_k: int | None = Field(50, ge=1)
    use_cache: bool = True


def _require_model() -> None:
    if STATE["model"] is None:
        raise HTTPException(503, "No model loaded yet.")


def _encode(texts: list[str]) -> list[list[int]]:
    try:
        return [STATE["tokenizer"].encode(t) for t in texts]
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/health")
def health():
    return {
        "status": "ok" if STATE["model"] is not None else "no_model_loaded",
        "device": STATE["device"],
        "checkpoint": STATE["checkpoint_path"],
        "step": STATE["step"],
    }


@app.post("/reload")
def reload(checkpoint_path: str | None = None):
    path = Path(checkpoint_path or os.environ.get("CHECKPOINT", "checkpoints/ckpt.pt")).resolve()
    if _allowed_root() not in path.parents:
        raise HTTPException(403, "checkpoint must live in the directory of the startup checkpoint")
    if not path.exists():
        raise HTTPException(404, f"checkpoint not found: {path}")
    load_model(str(path))
    return {"status": "reloaded", "device": STATE["device"], "step": STATE["step"]}


@app.post("/generate")
@torch.no_grad()
def generate(r: GenerateRequest):
    _require_model()
    ids = torch.tensor(_encode([r.prompt]), dtype=torch.long, device=STATE["device"])
    t = time.perf_counter()
    out = STATE["model"].generate(ids, r.max_new_tokens, temperature=r.temperature, top_k=r.top_k,
                                  use_cache=r.use_cache)
    dt = time.perf_counter() - t
    return {
        "generated_text": STATE["tokenizer"].decode(out[0].tolist()),
        "prompt": r.prompt,
        "latency_ms": dt * 1000,
        "tokens_per_sec": r.max_new_tokens / dt if dt else None,
        "device": STATE["device"],
    }


@app.post("/generate_batch")
@torch.no_grad()
def generate_batch(r: BatchRequest):
    """Prompts of equal length are decoded together (absolute positions forbid ragged padding)."""
    _require_model()
    enc = _encode(r.prompts)
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(enc):
        if not e:
            raise HTTPException(400, f"prompt {i} is empty")
        groups.setdefault(len(e), []).append(i)
    outputs = [""] * len(r.prompts)
    t = time.perf_counter()
    for indices in groups.values():
        batch = torch.tensor([enc[i] for i in indices], dtype=torch.long, device=STATE["device"])
        gen = STATE["model"].generate(batch, r.max_new_tokens, temperature=r.temperature, top_k=r.top_k,
                                      use_cache=r.use_cache)
        for row, i in enumerate(indices):
            outputs[i] = STATE["tokenizer"].decode(gen[row].tolist())
    dt = time.perf_counter() - t
    return {
        "generated_texts": outputs,
        "prompts": r.prompts,
        "latency_ms": dt * 1000,
        "tokens_per_sec": len(r.prompts) * r.max_new_tokens / dt if dt else None,
        "device": STATE["device"],
    }
