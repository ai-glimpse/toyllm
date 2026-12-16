import pytest
import torch

from toyllm.inference.generate import generate
from toyllm.inference.kv_cache import KVCache, cached_forward, generate_with_kv_cache
from toyllm.inference.sampling import GenerationConfig
from toyllm.models.gpt2 import GPTModel


def test_cached_chunks(model: GPTModel) -> None:
    ids = torch.randint(32, (2, 8))
    caches = [KVCache(8) for _ in model.trf_blocks]
    chunks = [cached_forward(model, chunk, caches) for chunk in ids.split([3, 1, 4], dim=1)]
    torch.testing.assert_close(torch.cat(chunks, dim=1), model(ids))
    with pytest.raises(ValueError, match="capacity"):
        caches[0].update(torch.ones(2, 2, 1, 8), torch.ones(2, 2, 1, 8))


def test_independent_requests_and_context_rollover(model: GPTModel) -> None:
    config = GenerationConfig(9)
    for length in (2, 5, 10):
        ids = torch.randint(32, (2, length))
        assert torch.equal(generate_with_kv_cache(model, ids, config), generate(model, ids, config))
