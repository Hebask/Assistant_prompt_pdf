# Local evaluation

Use a disposable MongoDB database with a running API and both configured Ollama models. Export `OPERATOR_API_KEY` for that instance. The harness generates three small text PDFs, uploads them to a fresh workspace, and uses a separate empty workspace for the isolation case. Each invocation leaves synthetic records in MongoDB.

```bash
uv run python scripts/evaluate.py \
  --base-url http://127.0.0.1:8000 \
  --report .local/evaluation.json \
  --require-pass
```

| Case | Pass condition |
| --- | --- |
| Orchard meeting point | `found: true`, answer contains “Cobalt Gate”, and orchard page 1 is cited |
| Greenhouse capacity | `found: true`, answer contains “18 liters” or an equivalent accepted spelling, and greenhouse page 1 is cited |
| Station callsign | `found: true`, answer contains “LUNA-7” or an equivalent accepted spacing, and station page 1 is cited |
| Unsupported question | `found: false` and no citations in the populated workspace |
| Workspace isolation | The orchard question returns `found: false` and no citations in the empty workspace |

The JSON report contains per-case checks and elapsed HTTP time, plus pass and total counts. It omits API keys, raw answers, and workspace IDs. `--require-pass` makes the command exit 1 if a completed check fails. An unavailable service, failed indexing request, or malformed API response produces a separate execution error.

## v0.1.0 baseline

The release configuration passed **3 of 5** cases on Linux with CPU-only Ollama 0.40.21, `qwen2.5:0.5b`, `nomic-embed-text:v1.5`, and MongoDB 8.0.23. The callsign answer and citation, unsupported question, and workspace isolation passed. The orchard question yielded an abstention. The greenhouse response cited the expected page but missed the expected answer pattern. This is one run of the five-case fixture.

Record the chat and embedding model tags, commit, and runtime environment alongside any result you publish. The fixture checks basic behavior under controlled conditions. Production document quality and model behavior need a separate representative dataset and manual review.
