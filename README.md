# Local PDF Assistant

[![CI](https://github.com/Hebask/Assistant_prompt_pdf/actions/workflows/ci.yml/badge.svg)](https://github.com/Hebask/Assistant_prompt_pdf/actions/workflows/ci.yml)
[![v0.1.0 test coverage 88%](https://img.shields.io/badge/v0.1.0_test_coverage-88%25-green)](https://github.com/Hebask/Assistant_prompt_pdf/actions/workflows/ci.yml)

Ask questions about a set of PDFs through a FastAPI service backed by local Ollama models and MongoDB. The API extracts text, indexes chunks, and returns citations with each supported answer. Use `POST /chat` for conversational assistance and `POST /documents/ask` for answers that must be supported by the PDFs.

- Upload one PDF or a batch and track which documents are ready for retrieval.
- Retrieve only ready, compatible chunks in the requested workspace. An unanswered question returns `found: false`.
- List documents and read conversation history by workspace. A separate admin key controls the assistant role.
- Check the API at `/health` and check MongoDB and the configured Ollama models at `/ready`.

## Architecture

```mermaid
flowchart LR
    client["Local operator"] --> api["FastAPI · operator and admin keys"]
    api --> ingest["PDF extraction and chunking"]
    ingest --> embed["Ollama embeddings"]
    embed --> db[("MongoDB · documents and chunks")]
    api --> retrieve["Workspace-scoped cosine retrieval"]
    retrieve --> embed
    retrieve --> db
    retrieve --> generate["Ollama chat · grounded response"]
    generate --> api
    api --> history[("MongoDB · memory and history")]
```

Python and FastAPI define the API, pypdf extracts text, Ollama serves chat and embedding models, and MongoDB stores records. Docker Compose runs the stack locally. GitHub Actions checks the code, tests, source hygiene, and container startup.

## Run with Docker Compose

Install [Docker with the Compose plugin](https://docs.docker.com/compose/install/), then enter the repository directory.

```bash
cp .env.example .env
python3 -c 'import secrets; print(secrets.token_urlsafe(32)); print(secrets.token_urlsafe(32))'
```

Assign one generated value to `OPERATOR_API_KEY` and the other to `ADMIN_API_KEY` in `.env`. The file stays on your machine. Leave `OLLAMA_URL` unset for the bundled Ollama service. Docker builds the API and starts MongoDB and Ollama.

```bash
docker compose --profile model up -d --build
docker compose --profile model exec ollama ollama pull qwen2.5:0.5b
docker compose --profile model exec ollama ollama pull nomic-embed-text:v1.5
curl --fail http://127.0.0.1:8000/ready
```

The first run downloads the embedding and chat models. The readiness endpoint returns HTTP 503 until MongoDB is reachable and both tags are installed. The API publishes port 8000 on loopback. The bundled MongoDB and Ollama services stay on the Compose network. Use this stack on a machine where you trust everyone who can access the Docker daemon. [Data handling and operating boundaries](docs/data-handling.md)

## Run the API on your machine

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama](https://ollama.com/download). Use the same `.env` keys as above and set the following values for MongoDB and Ollama.

```dotenv
MONGODB_URI=mongodb://127.0.0.1:27017
OLLAMA_URL=http://127.0.0.1:11434
```

Start Ollama locally if the application or service has not started it. Download the models and start the app.

```bash
ollama pull qwen2.5:0.5b
ollama pull nomic-embed-text:v1.5
docker compose -f compose.yml -f compose.native.yml up -d mongo
uv sync --locked
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

`OLLAMA_MODEL` and `EMBED_MODEL` select the model tags. Use the same embedding model for indexing and retrieval, and re-upload PDFs after switching embedding models. See the [environment template](.env.example) for tunable limits.

## Try the API

Put a synthetic text PDF named `sample.pdf` in the current directory. In Bash, enter the value of `OPERATOR_API_KEY` from your local `.env` at the silent prompt.

```bash
read -rsp "Local operator key: " OPERATOR_API_KEY
printf '\n'
export OPERATOR_API_KEY

curl --fail-with-body \
  -H "X-API-Key: ${OPERATOR_API_KEY}" \
  -F "file=@sample.pdf;type=application/pdf" \
  "http://127.0.0.1:8000/documents/upload?user_id=local-demo"

curl --fail-with-body \
  -H "X-API-Key: ${OPERATOR_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"local-demo","question":"What does the document say about the meeting location?"}' \
  http://127.0.0.1:8000/documents/ask
```

By default a batch can include up to five PDFs, each with a limit of 5 MiB and 60 pages. FastAPI serves interactive Swagger documentation at `http://127.0.0.1:8000/docs`. The Swagger page loads assets from jsDelivr. For offline use, see the [API reference](docs/api.md) and the checked-in [OpenAPI schema](openapi.json).

![Swagger UI served by the local FastAPI app showing liveness, readiness, chat, document, role, and history endpoints](docs/images/local-api.png)

## Evaluate answer quality

Use a disposable local MongoDB database. Export its instance's `OPERATOR_API_KEY`, then run the evaluator against the running app.

```bash
uv run python scripts/evaluate.py --report .local/evaluation.json
```

The evaluator indexes three synthetic PDFs and checks three factual answers and their page citations, one unsupported question, and one empty-workspace query. The v0.1.0 CPU run passed three of five cases. [Evaluation methodology and results](docs/evaluation.md)

## Limitations and roadmap

- The PDF pipeline extracts selectable text. Scans and image-only PDFs need a future OCR stage.
- A bounded chunk scan keeps the local setup simple. Larger collections need an indexed search and a representative latency study.
- The operator key grants access to all workspace IDs. Multi-user deployment needs authenticated identities, TLS, and per-user authorization.
- The evaluator covers a small English fixture. CPU latency, model quality, and retrieval thresholds require measurement on the target workload.
- Add a supported deletion and re-indexing flow before taking on long-lived document collections.

[Contribution guide](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache-2.0 license](LICENSE)
