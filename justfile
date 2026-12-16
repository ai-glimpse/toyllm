check:
    uv lock --check
    uv run ruff check
    uv run ruff format --check
    uv run --group plot ty check
    uv run pytest --cov=toyllm --cov-report=term-missing --cov-fail-under=95 --doctest-modules src tests
    uv build

format:
    uv run ruff check --fix
    uv run ruff format
