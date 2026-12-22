import pytest
import torch

from model import GPT, GPTConfig, RMSNorm


def cfg(**kw):
    d = dict(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    d.update(kw)
    return GPTConfig(**d)


def test_forward_shapes():
    c = cfg()
    m = GPT(c)
    x = torch.randint(0, c.vocab_size, (4, c.block_size))
    logits, loss = m(x, x)
    assert logits.shape == (4, c.block_size, c.vocab_size) and loss is not None and loss.item() > 0


def test_forward_without_targets():
    c = cfg()
    logits, loss = GPT(c)(torch.randint(0, c.vocab_size, (2, c.block_size)))
    assert loss is None and logits.shape == (2, c.block_size, c.vocab_size)


@pytest.mark.parametrize("flash", [True, False])
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_causal_mask_blocks_future(flash, norm):
    c = cfg(flash=flash, norm=norm)
    m = GPT(c).eval()
    x = torch.randint(0, c.vocab_size, (1, c.block_size))
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % c.vocab_size
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(x2)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


def test_flash_matches_manual_attention():
    """SDPA path and explicit softmax(QK^T)V path are the same function."""
    torch.manual_seed(0)
    m_flash = GPT(cfg(flash=True)).eval()
    m_manual = GPT(cfg(flash=False)).eval()
    m_manual.load_state_dict(m_flash.state_dict())
    x = torch.randint(0, 32, (3, 16))
    with torch.no_grad():
        a, _ = m_flash(x)
        b, _ = m_manual(x)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_rmsnorm_module_matches_formula():
    n = RMSNorm(8)
    x = torch.randn(3, 5, 8)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + n.eps)
    assert torch.allclose(n(x), expected, atol=1e-6)


def test_unknown_norm_rejected():
    with pytest.raises(ValueError):
        GPT(cfg(norm="batchnorm"))


def test_tied_weights_share_storage():
    m = GPT(cfg(tie_weights=True))
    assert m.head.weight.data_ptr() == m.tok_emb.weight.data_ptr()
    assert m.num_params() < GPT(cfg(tie_weights=False)).num_params()


def test_optimizer_groups_decay_only_matrices():
    m = GPT(cfg())
    opt = m.configure_optimizer(1e-3, weight_decay=0.1)
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"]) and all(p.dim() < 2 for p in no_decay["params"])
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(m.parameters()))


def test_loss_decreases():
    torch.manual_seed(0)
    c = cfg()
    m = GPT(c)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    x = torch.randint(0, c.vocab_size, (8, c.block_size))
    y = torch.randint(0, c.vocab_size, (8, c.block_size))
    losses = []
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        _, loss = m(x, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_flops_estimate_positive_and_scales_with_depth():
    assert GPT(cfg(n_layer=4)).estimate_flops_per_token() > GPT(cfg(n_layer=2)).estimate_flops_per_token() > 0


# ----------------------------------------------------------------------------- KV cache
@pytest.mark.parametrize("flash", [True, False])
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_cached_logits_match_full_forward(flash, norm):
    """Prefill + one-token-at-a-time decoding yields the same logits as one full forward."""
    torch.manual_seed(1)
    c = cfg(flash=flash, norm=norm)
    m = GPT(c).eval()
    x = torch.randint(0, c.vocab_size, (2, c.block_size))
    with torch.no_grad():
        full, _ = m(x)
        logits, past = m.forward_cached(x[:, :5], None)
        chunks = [logits]
        for t in range(5, c.block_size):
            logits, past = m.forward_cached(x[:, t : t + 1], past)
            chunks.append(logits)
    assert torch.allclose(torch.cat(chunks, dim=1), full, atol=1e-4), "cached != full"


def test_chunked_prefill_with_past_matches_full_forward():
    """The T>1-with-past branch (masked attention against cached keys)."""
    torch.manual_seed(2)
    for flash in (True, False):
        m = GPT(cfg(flash=flash)).eval()
        x = torch.randint(0, 32, (2, 16))
        with torch.no_grad():
            full, _ = m(x)
            a, past = m.forward_cached(x[:, :6], None)
            b, _ = m.forward_cached(x[:, 6:], past)
        assert torch.allclose(torch.cat([a, b], dim=1), full, atol=1e-4)


@pytest.mark.parametrize("new_tokens", [5, 10, 40])  # 40 forces the window to overflow block_size
def test_greedy_generation_identical_with_and_without_cache(new_tokens):
    torch.manual_seed(3)
    m = GPT(cfg()).eval()
    prompt = torch.randint(0, 32, (2, 4))
    a = m.generate(prompt, new_tokens, temperature=0, use_cache=True)
    b = m.generate(prompt, new_tokens, temperature=0, use_cache=False)
    assert torch.equal(a, b)


def test_generate_extends_sequence_and_restores_mode():
    c = cfg()
    m = GPT(c)
    m.train()
    x = torch.randint(0, c.vocab_size, (1, 4))
    out = m.generate(x, 10)
    assert out.shape == (1, 14) and torch.equal(out[:, :4], x)
    assert m.training, "generate() must restore the previous train/eval mode"


def test_sampling_respects_top_k():
    torch.manual_seed(4)
    m = GPT(cfg()).eval()
    x = torch.randint(0, 32, (1, 3))
    out = m.generate(x, 30, temperature=1.0, top_k=1)
    greedy = m.generate(x, 30, temperature=0)
    assert torch.equal(out, greedy)  # top_k=1 is greedy
