# Changelog

## [Unreleased]

### Changed

- Group GPT-2 and its tokenizer in `toyllm.models.gpt2`. Move training to
  `toyllm.training.pretrain` and tensor-based decoding to `toyllm.inference`.
- Replace the former CLI modules and generator classes with runnable scripts in
  `examples/` and `benchmarks/`. Existing GPT-2 state dictionaries remain compatible.
- Resolve default checkpoints relative to the working directory under `models/`.
- Move the documentation into the README and make plotting optional.
- Update Python dependencies and the setup-uv, setup-python and PyPI publishing actions.
- Keep only PyTorch and tiktoken as runtime dependencies. Move plotting and notebook tools to uv groups.
- Combine GPT-2 generation examples under `examples/generate.py` with an optional `--kv-cache` flag.
- Remove Marimo walkthroughs and outdated benchmark results. Group weekly dependency updates by ecosystem.
- Run `just check` locally and in CI with a 95% coverage threshold.

### Fixed

- Isolate KV caches between requests and rebuild them when absolute positions shift.
- Apply top-k independently per row and respect the requested speculative decoding length.

- Apply dropout once on the feed-forward residual branch and isolate evaluation from training randomness.
- Stabilize low-temperature sampling in reduced precision and reject empty prompts before decoding.

## [0.1.0] - 2024-05-20

### Added

- GPT-2 model
