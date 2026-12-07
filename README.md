# ara-graph2code

Convert an Agentic Reproducibility Assessment (ARA) `PaperProfile` workflow graph into a runnable Python reproduction scaffold with anomaly and provenance audit artifacts, plus Step-2 execution validation and reproducibility assessment utilities.

Personal project, not affiliated with or endorsed by the JRC or ETH Zurich.

Reference framework: Agentic Reproducibility Assessment, arXiv:2605.02651.

## Status

Version `1.0.0` (see [RELEASE_NOTES.md](RELEASE_NOTES.md)).

## What it does

- **Profile JSON to code (`ara-step1-graph2code generate`):** deterministic, offline, SDK-free path that turns an ARA `PaperProfile` workflow graph into a typed Python reproduction scaffold (`<profile-stem>.py` with one function per graph node and `run(dry_run=True)`), an `anomaly_report.json` deterministic graph anomaly report, and a `provenance.json` per-node body-origin and source-quote audit file.
- **Gated PDF to code (`ara-step1-graph2code from-pdf`):** optional thin edge that extracts a profile from a paper PDF via an LLM provider (`gemini` or `gpt`). Network calls and provider SDK imports are blocked unless `--confirm-real-client` is passed explicitly.
- **Execution validation (`ara-step1-graph2code validate-execution`):** in-process diagnostic harness that produces a structured `execution_report.json` covering compile, import, and `run()` checks.
- **Step-2 assessment tooling (`ara-step2`):** staging, leakage/redaction guards, oracle comparison, method-class detection, and Docker-isolated replication utilities for reproducibility experiments.

Note: `generate` and `from-pdf` dynamically load `repro_scoring.build_graph` (and online extraction pipelines for `from-pdf`) from a local checkout of the upstream ARA repository (`upstream_ara/`, not bundled here). The offline test suite runs standalone without it.

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/):

```sh
uv sync
```

To include optional Step-2 scientific dependencies (`numpy`, `scikit-learn`, `pandas`):

```sh
uv sync --extra step2
```

## Usage

### Profile JSON to code (offline)

```sh
uv run python -m ara_step1_graph2code generate path/to/profile.json --out-dir out/profile_run
```

Outputs:

- `<profile-stem>.py`: generated module with one function per graph node and `run(dry_run=True)`.
- `anomaly_report.json`: deterministic graph anomaly report.
- `provenance.json`: per-node body origin and source quote.

The `generate` command stays offline even when `--fill` or `--attribute` is passed (those flags degrade to scaffold-only and flag-only behavior unless a client is injected through the Python API).

### PDF to code (explicitly gated)

```sh
uv run python -m ara_step1_graph2code from-pdf paper.pdf \
  --out-dir out/pdf_run \
  --provider gemini \
  --confirm-real-client
```

Optional real-client flags: `--provider gemini|gpt`, `--api-key "$ARA_GRAPH2CODE_REAL_API_KEY"`, `--model MODEL_NAME`, `--fill`, `--attribute`. Without `--confirm-real-client`, the command exits before importing provider SDKs or making network calls.

### Execution validation

```sh
uv run python -m ara_step1_graph2code validate-execution out/profile_run/profile.py --out-dir out/execution
```

Writes `execution_report.json`. This is an in-process validation harness, not a security sandbox.

## Running tests and checks

Run the offline unit test suite:

```sh
uv run pytest -q tests
```

Run static checks on the Step-1 package:

```sh
uv run ruff check src/ara_step1_graph2code
uv run mypy src/ara_step1_graph2code
```

Tests marked `real_client`, `needs_deps`, or `needs_docker` are skipped by default in offline runs.

## License

MIT License. See [LICENSE](LICENSE).
