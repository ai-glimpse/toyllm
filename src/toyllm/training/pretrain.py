# Copyright 2024 Xiangzhuang Shen
# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

from itertools import islice

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset


def create_dataloader(tokens: Tensor, context_length: int, batch_size: int, *, shuffle: bool = True) -> DataLoader:
    """Pair each token with its successor, dropping the final incomplete window."""
    if tokens.numel() <= context_length:
        raise ValueError("Need at least context_length + 1 tokens")
    windows = tokens.unfold(0, context_length + 1, context_length)
    dataset = TensorDataset(windows[:, :-1], windows[:, 1:])
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def batch_loss(model: nn.Module, inputs: Tensor, targets: Tensor) -> Tensor:
    device = next(model.parameters()).device
    logits = model(inputs.to(device))
    return nn.functional.cross_entropy(logits.flatten(0, 1), targets.to(device).flatten())


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, batches: int = 5) -> float:
    """Evaluate a repeatable subset without advancing the training RNG."""
    was_training = model.training
    total_loss = tokens = 0
    # DataLoader draws a worker seed even when shuffle is disabled.
    generator = loader.generator if loader.generator is not None else torch.default_generator
    state = generator.get_state()
    try:
        generator.manual_seed(0)
        model.eval()
        for inputs, targets in islice(loader, batches):
            total_loss += batch_loss(model, inputs, targets).item() * targets.numel()
            tokens += targets.numel()
    finally:
        generator.set_state(state)
        model.train(was_training)
    if tokens == 0:
        raise ValueError("Evaluation requires at least one batch")
    return total_loss / tokens


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    epochs: int = 1,
    eval_every: int = 5,
) -> list[tuple[int, float, float]]:
    """Return tokens seen, training loss and validation loss at each evaluation."""
    history = []
    step = tokens_seen = 0
    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            loss = batch_loss(model, inputs, targets)
            loss.backward()
            optimizer.step()
            tokens_seen += inputs.numel()
            if step % eval_every == 0:
                train_loss = evaluate(model, train_loader)
                val_loss = evaluate(model, val_loader)
                history.append((tokens_seen, train_loss, val_loss))
                print(f"Epoch {epoch + 1}, step {step}, train {train_loss:.3f}, validation {val_loss:.3f}")
            step += 1
    return history
