"""StaticDecoder must be an exact (greedy) replacement for GPT.generate."""

import pytest
import torch

from model import GPT, GPTConfig
from static_decode import StaticDecoder


def model(seed=0, **kw):
    torch.manual_seed(seed)
    d = dict(vocab_size=96, block_size=64, n_layer=3, n_head=4, n_embd=64, dropout=0.0)
    d.update(kw)
    return GPT(GPTConfig(**d)).eval()


@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("flash", [True, False])
@pytest.mark.parametrize("batch,prompt_len,new", [(1, 5, 30), (3, 8, 50), (2, 1, 20)])
def test_matches_generate_with_kv_cache(norm, flash, batch, prompt_len, new):
    m = model(norm=norm, flash=flash)
    prompt = torch.randint(0, 96, (batch, prompt_len))
    expected = m.generate(prompt, new, temperature=0, use_cache=True)
    for max_len in (None, prompt_len + new):  # full block, and a buffer sized to the request
        assert torch.equal(StaticDecoder(m, batch, max_len=max_len).generate(prompt, new), expected)


def test_decoder_is_reusable_and_leaves_no_state_between_calls():
    m = model()
    d = StaticDecoder(m, 2, max_len=40)
    a, b = torch.randint(0, 96, (2, 6)), torch.randint(0, 96, (2, 6))
    first = d.generate(a, 20)
    d.generate(b, 25)  # a different request in between must not leak into the next one
    assert torch.equal(first, d.generate(a, 20))


def test_zero_new_tokens_returns_the_prompt():
    prompt = torch.randint(0, 96, (1, 4))
    assert torch.equal(StaticDecoder(model(), 1).generate(prompt, 0), prompt)


def test_rejects_wrong_batch_overflow_and_oversized_buffers():
    m = model()
    d = StaticDecoder(m, 1, max_len=16)
    with pytest.raises(ValueError, match="batch"):
        d.generate(torch.zeros(2, 4, dtype=torch.long), 3)
    with pytest.raises(ValueError, match="max_len"):
        d.generate(torch.zeros(1, 10, dtype=torch.long), 10)
    with pytest.raises(ValueError, match="block_size"):
        StaticDecoder(m, 1, max_len=m.config.block_size + 1)


def test_cuda_graph_requires_a_cuda_device():
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    with pytest.raises(ValueError, match="CUDA"):
        StaticDecoder(model(), 1, use_graph=True)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_graph_decoding_equals_dynamic_cache_on_gpu():
    m = model().cuda()
    prompt = torch.randint(0, 96, (2, 8), device="cuda")
    expected = m.generate(prompt, 40, temperature=0, use_cache=True)
    d = StaticDecoder(m, 2, max_len=48)
    assert d.graph is not None
    assert torch.equal(d.generate(prompt, 40), expected)
    assert torch.equal(d.generate(prompt, 40), expected)  # replay twice: state is reset, graph reusable


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_graph_decoding_with_the_rmsnorm_kernel_on_gpu():
    """Capturing a graph launches the custom kernel on the capture stream; a launch on the default stream fails there."""
    m = model(norm="rmsnorm").cuda()
    prompt = torch.randint(0, 96, (2, 8), device="cuda")
    expected = m.generate(prompt, 30, temperature=0, use_cache=True)
    d = StaticDecoder(m, 2, max_len=48)
    assert d.graph is not None
    assert torch.equal(d.generate(prompt, 30), expected)
