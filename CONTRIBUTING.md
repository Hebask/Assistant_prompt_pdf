# Contributing

Run `uv sync --locked` to install the Python dependencies. Before opening a pull request, run the same Python checks as CI.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

Changes that affect model behavior should identify the model tags and include actual outcomes from the [evaluation harness](docs/evaluation.md). Use synthetic documents and keep local keys, database dumps, raw model outputs, and personal information out of commits and issue reports.

Create a topic branch and open a pull request. Explain the behavior change and how you verified it. Use a [Conventional Commit](https://www.conventionalcommits.org/en/v1.0.0/) title, for example `fix: scope retrieval to ready documents`. Releases are tagged after the changes merge and the default branch passes CI.
