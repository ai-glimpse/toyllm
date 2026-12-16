import pytest
import torch

from toyllm.inference.generate import generate
from toyllm.inference.kv_cache import generate_with_kv_cache
from toyllm.inference.sampling import GenerationConfig, probabilities, sample
from toyllm.inference.speculative import speculative_sampling
from toyllm.models.gpt2 import GPTModel


def test_batched_top_k() -> None:
    logits = torch.tensor([[0.0, 1.0, 2.0], [6.0, 4.0, 2.0]])
    config = GenerationConfig(top_k=2, temperature=0.5)
    expected = torch.tensor([[-torch.inf, 2.0, 4.0], [12.0, 8.0, -torch.inf]]).softmax(-1)
    torch.testing.assert_close(probabilities(logits, config), expected)
    assert sample(logits, GenerationConfig()).tolist() == [[2], [0]]
    assert sample(logits, GenerationConfig(top_k=1, temperature=1)).tolist() == [[2], [0]]


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="top_k"):
        GenerationConfig(top_k=0)
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=-1)
    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfig(0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temperature", [1e-4, 1e-40])
def test_cold_sampling(dtype: torch.dtype, temperature: float) -> None:
    logits = torch.tensor([[10.0, 9.0], [-10.0, -10.0]], dtype=dtype)
    probs = probabilities(logits, GenerationConfig(temperature=temperature))
    torch.testing.assert_close(probs, torch.tensor([[1.0, 0.0], [0.5, 0.5]]))


@pytest.mark.parametrize("shape", [(1, 0), (0, 1), (3,), (1, 1, 1)])
def test_invalid_prompts(model: GPTModel, shape: tuple[int, ...]) -> None:
    ids = torch.empty(shape, dtype=torch.long)
    with pytest.raises(ValueError, match="nonempty"):
        generate(model, ids)
    with pytest.raises(ValueError, match="nonempty"):
        generate_with_kv_cache(model, ids)
    with pytest.raises(ValueError, match="nonempty"):
        speculative_sampling(model, model, ids)
