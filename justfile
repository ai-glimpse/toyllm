check:
    uv lock --check
    uv run ruff check
    uv run ruff format --check
    uv run ty check
    uv run pytest --doctest-modules src tests
    uv build

format:
    uv run ruff check --fix
    uv run ruff format
