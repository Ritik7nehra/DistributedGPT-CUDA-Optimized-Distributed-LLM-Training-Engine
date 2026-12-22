import os, torch
from checkpoint_utils import load_checkpoint,save_checkpoint
from model import GPT,GPTConfig

def test_save_load_restores_weights(tmp_path):
    c=GPTConfig(vocab_size=32,block_size=16,n_layer=2,n_head=2,n_embd=32,dropout=0.0); m=GPT(c); opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
    _,loss=m(torch.randint(0,32,(2,16)),torch.randint(0,32,(2,16))); loss.backward(); opt.step()
    p=str(tmp_path/"ckpt.pt"); save_checkpoint(p,m,opt,step=7,model_config=c); saved={k:v.clone() for k,v in m.state_dict().items()}
    with torch.no_grad():
        for q in m.parameters(): q.add_(1)
    assert load_checkpoint(p,m,opt)==7
    for k,v in m.state_dict().items(): assert torch.equal(v,saved[k])

def test_checkpoint_atomic(tmp_path):
    c=GPTConfig(vocab_size=16,block_size=8,n_layer=1,n_head=1,n_embd=16,dropout=0.0); m=GPT(c); opt=torch.optim.AdamW(m.parameters()); p=str(tmp_path/"ckpt.pt")
    save_checkpoint(p,m,opt,1,model_config=c); assert os.path.exists(p) and not os.path.exists(p+".tmp")


def test_old_format_checkpoint_converts_to_weights_only(tmp_path):
    """Pre-0.2 checkpoints pickled NumPy RNG state; they must be convertible, not stranded."""
    import random

    import numpy as np
    import pytest

    from checkpoint_utils import load_for_inference
    from scripts.convert_checkpoint import convert
    from tokenizer import CharTokenizer

    tok = CharTokenizer.from_text("hello world")
    c = GPTConfig(vocab_size=tok.vocab_size, block_size=8, n_layer=1, n_head=1, n_embd=16, dropout=0.0)
    m = GPT(c)
    old = tmp_path / "old" / "ckpt.pt"
    old.parent.mkdir()
    torch.save({"model": m.state_dict(), "optimizer": torch.optim.AdamW(m.parameters()).state_dict(), "step": 5,
                "config": c.__dict__, "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(),
                                                    "torch": torch.get_rng_state(), "torch_cuda": None}}, old)
    with pytest.raises(Exception):  # the old file cannot be loaded safely...
        torch.load(old, weights_only=True)
    new = tmp_path / "new" / "ckpt.pt"
    convert(str(old), str(new))
    tok.save(str(tmp_path / "new" / "tokenizer.json"))
    model, _, payload = load_for_inference(str(new), "cpu")  # ...but the converted one can
    assert payload["step"] == 5
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), m.state_dict().values()))
