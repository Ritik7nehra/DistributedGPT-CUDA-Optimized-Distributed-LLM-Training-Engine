import pytest
import torch
from dataset import TextDataset, load_dataset

def test_next_token_shift():
    data=torch.arange(20); ds=TextDataset(data,block_size=5); x,y=ds[0]
    assert torch.equal(x,data[0:5]); assert torch.equal(y,data[1:6])

def test_len_matches_formula():
    data=torch.arange(100); assert len(TextDataset(data,10))==90

def test_too_short_raises():
    try: TextDataset(torch.arange(5),10); assert False
    except ValueError: pass

def test_load_dataset_splits(tmp_path):
    p=tmp_path/"corpus.txt"; p.write_text("the quick brown fox "*50,encoding="utf-8")
    train,val,tok=load_dataset(str(p),block_size=16,train_split=.9)
    assert len(train)>0 and len(val)>0
    x,y=train[0]; assert x.shape==(16,) and y.shape==(16,); assert torch.equal(x[1:],y[:-1])


def test_batch_matches_getitem_and_is_contiguous():
    data = torch.arange(50)
    ds = TextDataset(data, block_size=6)
    idx = torch.tensor([0, 7, 30])
    x, y = ds.batch(idx)
    assert x.is_contiguous() and y.is_contiguous()
    for row, i in enumerate(idx.tolist()):
        gx, gy = ds[i]
        assert torch.equal(x[row], gx) and torch.equal(y[row], gy)


def test_batch_feeds_model_loss_without_view_errors():
    from model import GPT, GPTConfig
    ds = TextDataset(torch.randint(0, 20, (200,)), block_size=8)
    x, y = ds.batch(torch.randint(len(ds), (4,)))
    _, loss = GPT(GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=1, n_embd=16, dropout=0.0))(x, y)
    assert torch.isfinite(loss)


def test_eval_indices_fixed_and_in_range():
    ds = TextDataset(torch.arange(300), block_size=10)
    a, b = ds.eval_indices(16), ds.eval_indices(16)
    assert torch.equal(a, b) and a.min() >= 0 and a.max() < len(ds) and len(a) == 16


def test_small_corpus_gets_a_valid_split_instead_of_crashing(tmp_path):
    # the bundled Hugging Face sample (1.2k chars) used to crash with block_size=128
    p = tmp_path / "small.txt"
    p.write_text("abcdefghij" * 120, encoding="utf-8")
    train, val, _ = load_dataset(str(p), block_size=128)
    assert len(train) > 0 and len(val) > 0


def test_corpus_too_small_for_any_split_gives_clear_error(tmp_path):
    p = tmp_path / "tiny.txt"
    p.write_text("abc" * 20, encoding="utf-8")
    with pytest.raises(ValueError, match="need at least"):
        load_dataset(str(p), block_size=128)
