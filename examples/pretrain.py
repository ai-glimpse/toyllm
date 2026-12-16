import argparse
from pathlib import Path

import torch

from toyllm.models.gpt2 import GPTModel, GPTModelConfig, get_gpt2_tokenizer
from toyllm.training.pretrain import create_dataloader, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    text = (Path(__file__).parent / "data/the-verdict.txt").read_text(encoding="utf-8")
    tokenizer = get_gpt2_tokenizer()
    tokens = torch.tensor(tokenizer.encode(text))
    split = int(len(tokens) * 0.9)

    # A small model makes the entire training loop practical on CPU.
    config = GPTModelConfig("tiny_gpt2", emb_dim=64, n_heads=4, n_layers=2, ctx_len=128)
    model = GPTModel(config).to(device)
    train_loader = create_dataloader(tokens[:split], config.ctx_len, batch_size=2)
    val_loader = create_dataloader(tokens[split:], config.ctx_len, batch_size=2, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1)
    history = train(model, train_loader, val_loader, optimizer, epochs=args.epochs)
    if args.plot:
        import matplotlib.pyplot as plt

        seen, training, validation = zip(*history, strict=True)
        plt.plot(seen, training, label="Training")
        plt.plot(seen, validation, label="Validation")
        plt.xlabel("Tokens seen")
        plt.ylabel("Loss")
        plt.legend()
        plt.savefig("loss.pdf")


if __name__ == "__main__":
    main()
