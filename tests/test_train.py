import json
import math
import os

import pytest
import torch

from checkpoint_utils import load_for_inference
from distributed.launch_local import spawn_train
from train import get_lr, load_config, train


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    p = tmp_path_factory.mktemp("data") / "corpus.txt"
    p.write_text(("the quick brown fox jumps over the lazy dog. " * 60 + "\n") * 8, encoding="utf-8")
    return str(p)


def small_cfg(**train_kw):
    cfg = load_config(None)
    cfg["model"].update(block_size=32, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    cfg["train"].update(batch_size=8, warmup_steps=5, max_steps=40, eval_interval=20, log_interval=10,
                        eval_batches=4, learning_rate=3e-3, min_lr=3e-4)
    cfg["train"].update(train_kw)
    return cfg


def test_get_lr_warmup_cosine_and_floor():
    assert get_lr(0, 10, 100, 1.0, 0.1) == pytest.approx(0.1)
    assert get_lr(9, 10, 100, 1.0, 0.1) == pytest.approx(1.0)
    assert get_lr(55, 10, 100, 1.0, 0.1) == pytest.approx(0.55, abs=1e-6)  # cosine midpoint
    assert get_lr(1000, 10, 100, 1.0, 0.1) == pytest.approx(0.1)


def test_load_config_keeps_unknown_sections_and_defaults(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  n_layer: 3\ncheckpoint:\n  dir: foo\n")
    cfg = load_config(str(p))
    assert cfg["model"]["n_layer"] == 3 and cfg["model"]["n_head"] == 6  # merged with defaults
    assert cfg["checkpoint"] == {"dir": "foo"}  # previously dropped silently
    assert cfg["train"]["grad_accum_steps"] == 1


def test_training_learns_and_writes_summary(corpus, tmp_path):
    s = train(small_cfg(), corpus, str(tmp_path), device="cpu", seed=1, quiet=True)
    vocab = s["corpus"]["vocab_size"]
    assert s["history"][0]["val_loss"] > 0.8 * math.log(vocab)  # starts near chance
    assert s["final_val_loss"] < 0.6 * s["history"][0]["val_loss"]  # and actually learns
    for key in ("environment", "corpus", "params", "val_bits_per_char", "val_perplexity", "tokens_per_sec"):
        assert key in s
    assert s["corpus"]["sha256"] and s["tokens_per_sec"] > 0
    on_disk = json.load(open(os.path.join(tmp_path, "summary.json")))
    assert on_disk["final_val_loss"] == pytest.approx(s["final_val_loss"])
    assert os.path.exists(os.path.join(tmp_path, "logs", "train.jsonl"))


def test_same_seed_is_reproducible_and_different_seed_differs(corpus, tmp_path):
    a = train(small_cfg(max_steps=20), corpus, str(tmp_path / "a"), device="cpu", seed=7, quiet=True)
    b = train(small_cfg(max_steps=20), corpus, str(tmp_path / "b"), device="cpu", seed=7, quiet=True)
    c = train(small_cfg(max_steps=20), corpus, str(tmp_path / "c"), device="cpu", seed=8, quiet=True)
    assert a["final_val_loss"] == b["final_val_loss"]
    assert a["final_val_loss"] != c["final_val_loss"]


def test_grad_accum_trains_same_tokens_per_step(corpus, tmp_path):
    s = train(small_cfg(max_steps=10, grad_accum_steps=4), corpus, str(tmp_path), device="cpu", quiet=True)
    assert s["tokens_per_step"] == 8 * 32 * 4  # config value is honoured (it used to be ignored)


def test_resume_reproduces_uninterrupted_run_exactly(corpus, tmp_path):
    """20 steps straight == 10 steps, 'crash', resume to 20 (weights, optimizer, RNG restored)."""
    cfg = small_cfg(max_steps=20, eval_interval=10, dropout=0.0)
    cfg["model"]["dropout"] = 0.1  # make RNG restoration matter
    straight = train(cfg, corpus, str(tmp_path / "straight"), device="cpu", seed=3, quiet=True)
    train(cfg, corpus, str(tmp_path / "part"), device="cpu", seed=3, quiet=True, stop_step=10)
    resumed = train(cfg, corpus, str(tmp_path / "part"), device="cpu", seed=3, quiet=True,
                    resume=str(tmp_path / "part" / "ckpt.pt"))
    assert resumed["steps"] == 10
    assert resumed["final_val_loss"] == straight["final_val_loss"]
    a = torch.load(tmp_path / "straight" / "ckpt.pt", weights_only=True)["model"]
    b = torch.load(tmp_path / "part" / "ckpt.pt", weights_only=True)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_checkpoint_is_weights_only_loadable_and_generates(corpus, tmp_path):
    train(small_cfg(max_steps=10), corpus, str(tmp_path), device="cpu", quiet=True)
    model, tok, payload = load_for_inference(str(tmp_path / "ckpt.pt"), "cpu")  # weights_only=True inside
    out = model.generate(torch.tensor([tok.encode("the ")]), 12, temperature=0)
    assert len(tok.decode(out[0].tolist())) == 4 + 12 and payload["step"] == 9


def test_rmsnorm_and_manual_attention_variants_train(corpus, tmp_path):
    cfg = small_cfg(max_steps=15)
    cfg["model"].update(norm="rmsnorm", flash=False, tie_weights=True)
    s = train(cfg, corpus, str(tmp_path), device="cpu", quiet=True)
    assert math.isfinite(s["final_val_loss"])


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_distributed_training_end_to_end(corpus, tmp_path, strategy):
    out = str(tmp_path / strategy)
    spawn_train(2, cfg=small_cfg(max_steps=30, eval_interval=15), data_path=corpus, out_dir=out,
                strategy=strategy, seed=5, quiet=True)
    s = json.load(open(os.path.join(out, "summary.json")))
    assert s["world_size"] == 2 and s["strategy"] == strategy
    assert s["final_val_loss"] < 0.8 * s["history"][0]["val_loss"]
    assert s["tokens_per_step"] == 8 * 32 * 2  # global tokens/step = per-rank * world
    model, _, payload = load_for_inference(os.path.join(out, "ckpt.pt"), "cpu")
    assert payload["strategy"] == strategy and payload["world_size"] == 2
