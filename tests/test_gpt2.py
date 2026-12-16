from pathlib import Path

import torch

from toyllm.models.gpt2 import GELU, GPTModel, GPTModelConfig, LayerNorm, MultiHeadAttention, TransformerBlock


def test_causal_forward(model: GPTModel, tmp_path: Path) -> None:
    ids = torch.tensor([[1, 2, 3], [1, 2, 4]])
    logits = model(ids)
    assert logits.shape == (2, 3, 32)
    torch.testing.assert_close(logits[0, :2], logits[1, :2])
    path = tmp_path / "tiny.pt"
    model.save(path)
    restored = GPTModel(model.config).load(path).eval()
    torch.testing.assert_close(restored(ids), logits)


def test_attention_matches_sdpa() -> None:
    torch.manual_seed(42)
    att = MultiHeadAttention(16, 16, ctx_len=8, dropout_rate=0.1, n_heads=4, qkv_bias=True).eval()
    x = torch.randn(2, 5, 16)
    q, k, v = (proj(x).reshape(2, 5, 4, 4).transpose(1, 2) for proj in (att.W_query, att.W_key, att.W_value))
    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = att.out_proj(reference.transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(att(x), expected)


def test_layer_norm_and_gelu() -> None:
    x = torch.linspace(-5, 5, 96).reshape(2, 3, 16)
    norm = LayerNorm(16)
    expected = torch.nn.functional.layer_norm(x, (16,), norm.scale, norm.shift, norm.eps)
    torch.testing.assert_close(norm(x), expected)
    torch.testing.assert_close(GELU()(x), torch.nn.functional.gelu(x, approximate="tanh"))


def test_feed_forward_dropout_once() -> None:
    block = TransformerBlock(GPTModelConfig("tiny", 16, 2, 1, ctx_len=8, drop_rate=0.1))
    x = torch.randn(2, 8, 16)
    block.eval()
    expected = block.ff(x)
    block.train()
    torch.manual_seed(42)
    actual = block.drop_resid(block.ff(x))
    torch.manual_seed(42)
    torch.testing.assert_close(actual, torch.nn.functional.dropout(expected, p=0.1))
