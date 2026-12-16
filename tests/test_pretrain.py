import torch

from toyllm.models.gpt2 import GPTModel, GPTModelConfig
from toyllm.training.pretrain import create_dataloader, evaluate, train


def test_pretrain(model: GPTModel) -> None:
    loader = create_dataloader(torch.arange(17), 8, 2, shuffle=False)
    inputs, targets = next(iter(loader))
    assert torch.equal(inputs + 1, targets)
    before = model.out_head.weight.detach().clone()
    history = train(model, loader, loader, torch.optim.AdamW(model.parameters()))
    assert history[0][0] == inputs.numel()
    assert not torch.equal(before, model.out_head.weight)


def test_evaluation_frequency_preserves_training() -> None:
    def run(interval: int) -> torch.Tensor:
        torch.manual_seed(42)
        model = GPTModel(GPTModelConfig("tiny", 16, 2, 1, vocab_size=32, ctx_len=8, drop_rate=0.1))
        loader = create_dataloader(torch.randint(32, (65,)), 8, 2)
        train(model, loader, loader, torch.optim.AdamW(model.parameters()), epochs=2, eval_every=interval)
        return model.out_head.weight.detach()

    assert torch.equal(run(1), run(5))


def test_repeatable_evaluation(model: GPTModel) -> None:
    generator = torch.Generator().manual_seed(123)
    dataset = create_dataloader(torch.randint(32, (65,)), 8, 2).dataset
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True, generator=generator)
    state = generator.get_state()
    model.train()
    loss = evaluate(model, loader, batches=1)
    assert model.training
    assert torch.equal(generator.get_state(), state)
    assert evaluate(model, loader, batches=1) == loss
