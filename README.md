# ToyLLM

Learn how a language model works by reading one small PyTorch implementation at a time.

Start with [GPT-2](src/toyllm/models/gpt2.py). The file contains the tokenizer entry point,
model sizes, attention, transformer blocks and checkpoint loading. From there, follow
either path.

| Training | Inference |
| --- | --- |
| [Pretrain on a short story](src/toyllm/training/pretrain.py) · Turn text into next-token targets and update the weights. | [Generate](src/toyllm/inference/generate.py) · Predict one token at a time. |
| [Fine-tune Qwen](examples/finetune/qwen3-0.6B.ipynb) · Explore a separate notebook example. | [Sample](src/toyllm/inference/sampling.py) · Compare greedy decoding, temperature and top-k. |
| | [Cache keys and values](src/toyllm/inference/kv_cache.py) · Reuse previous attention computations. |
| | [Speculative sampling](src/toyllm/inference/speculative.py) · Verify several draft tokens in one target pass. |

## Train a tiny GPT-2

From the repository root, use [uv](https://docs.astral.sh/uv/) with Python 3.14.

```sh
uv run examples/pretrain_gpt2.py
```

This trains a two-layer model from scratch on [The Verdict](examples/data/the-verdict.txt).
The first run downloads the GPT-2 tokenizer. No pretrained weights are needed.
Use `uv run --extra plot examples/pretrain_gpt2.py --plot` to save the loss curves.

## Generate text

Download the [GPT-2 checkpoints](https://huggingface.co/MathewShen/toyllm-gpt2/tree/main)
into `models/` at the repository root. The first two examples use `gpt_124m.pt`.
Speculative sampling also needs `gpt_1558m.pt` by default.

```sh
uv run examples/generate_gpt2.py --prompt "Once upon a time"
uv run examples/generate_gpt2_kv.py --temperature 0.8 --top-k 10
uv run examples/speculative_sampling.py --lookahead 4
```

All three examples accept `--help`. The examples choose CUDA when available and otherwise
run on CPU. In Python, place the model and tokens on the same device and call `model.eval()`
before decoding. Generation returns the prompt and new tokens together.

## Compare decoding time

```sh
uv run benchmarks/gpt2_kv.py --tokens 10 50 100
uv run --extra plot benchmarks/gpt2_kv.py --plot-only benchmark_results.csv
```

The benchmark uses the same weights for both paths. [Historical results](benchmarks/gpt2kv/benchmark_results.csv)
are included for reference. Timings depend on hardware and prompt length.

## Development

Run `uv run pytest` for offline tests with randomly initialized models, or `just check`
for lint, formatting, type checks, tests and packaging.

## References

- [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch)
- [TransformerLens](https://github.com/neelnanda-io/TransformerLens)
