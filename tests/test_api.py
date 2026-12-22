import pytest
import torch
from fastapi.testclient import TestClient

from checkpoint_utils import save_checkpoint
from model import GPT, GPTConfig
from tokenizer import CharTokenizer

import inference.api as api


@pytest.fixture()
def client(tmp_path, monkeypatch):
    text = "hello world, hello distributed gpt. " * 20
    tok = CharTokenizer.from_text(text)
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(str(ckpt), GPT(cfg), None, 3, cfg)
    tok.save(str(tmp_path / "tokenizer.json"))
    monkeypatch.setenv("CHECKPOINT", str(ckpt))
    api.STATE.update(model=None, tokenizer=None, device=None, checkpoint_path=None, step=None)
    with TestClient(api.app) as c:  # runs lifespan -> loads the checkpoint
        yield c, tmp_path


def test_health_reports_loaded_checkpoint(client):
    c, _ = client
    body = c.get("/health").json()
    assert body["status"] == "ok" and body["step"] == 3


def test_no_model_gives_503(monkeypatch, tmp_path):
    monkeypatch.setenv("CHECKPOINT", str(tmp_path / "missing.pt"))
    api.STATE.update(model=None, tokenizer=None)
    with TestClient(api.app) as c:
        assert c.get("/health").json()["status"] == "no_model_loaded"
        assert c.post("/generate", json={"prompt": "hi"}).status_code == 503


def test_generate_greedy_is_deterministic_and_cache_equals_no_cache(client):
    c, _ = client
    req = {"prompt": "hello ", "max_new_tokens": 20, "temperature": 0}
    a = c.post("/generate", json=req).json()
    b = c.post("/generate", json={**req, "use_cache": False}).json()
    assert a["generated_text"] == b["generated_text"]
    assert a["generated_text"].startswith("hello ") and len(a["generated_text"]) == 26
    assert a["tokens_per_sec"] > 0


def test_unknown_character_is_a_400_not_a_500(client):
    c, _ = client
    assert c.post("/generate", json={"prompt": "ZZZ###"}).status_code == 400


def test_request_validation(client):
    c, _ = client
    assert c.post("/generate", json={"prompt": ""}).status_code == 422
    assert c.post("/generate", json={"prompt": "hi", "max_new_tokens": 100000}).status_code == 422
    assert c.post("/generate_batch", json={"prompts": []}).status_code == 422


def test_generate_batch_mixed_lengths_matches_single_calls(client):
    c, _ = client
    prompts = ["hello ", "hello", "hi", "hello "]
    body = {"prompts": prompts, "max_new_tokens": 8, "temperature": 0}
    batch = c.post("/generate_batch", json=body).json()["generated_texts"]
    single = [c.post("/generate", json={"prompt": p, "max_new_tokens": 8, "temperature": 0}).json()["generated_text"]
              for p in prompts]
    assert batch == single


def test_reload_is_confined_to_checkpoint_directory(client, tmp_path_factory):
    c, root = client
    assert c.post("/reload").json()["status"] == "reloaded"
    outside = tmp_path_factory.mktemp("elsewhere") / "evil.pt"
    outside.write_bytes(b"x")
    assert c.post("/reload", params={"checkpoint_path": str(outside)}).status_code == 403
    assert c.post("/reload", params={"checkpoint_path": str(root / "nope.pt")}).status_code == 404
