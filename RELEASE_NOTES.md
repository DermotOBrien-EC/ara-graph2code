# Release Notes

## 1.0.0

- Includes the graph2code v1 profile-to-code CLI, graph anomaly report,
  provenance output, gated PDF edge, and offline execution validation report.
- Offline release validation: mypy, pytest, ruff, format check, and diff
  whitespace check pass.
- Clean-env sanity: `uv sync --frozen --offline` and pytest passed in a fresh
  temporary environment.
- Real-client PDF smoke passed on the OpenAI/GPT path with `gpt-4.1-mini`;
  API key details and PDF path are intentionally not recorded.
