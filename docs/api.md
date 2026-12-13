# HTTP API

The default local origin is `http://127.0.0.1:8000`. For interactive schema and requests, open [Swagger UI](http://127.0.0.1:8000/docs).

A `user_id` is a workspace label supplied by the operator. The operator key can access any label. Use a non-sensitive identifier and send the key in `X-API-Key`. Keep the admin key in a separate process or operator session.

| Method and route | Key | Request | Response |
| --- | --- | --- | --- |
| `GET /health` | None | None | Process liveness |
| `GET /ready` | None | None | Dependency readiness, with HTTP 503 when unavailable |
| `POST /documents/upload` | Operator | Query `user_id`, multipart field `file` | `items` with one result |
| `POST /documents/upload-multiple` | Operator | Query `user_id`, repeat multipart field `files` | `items`, one result per uploaded file |
| `GET /documents/{user_id}` | Operator | Path workspace label | `items` with document IDs and metadata |
| `POST /documents/ask` | Operator | JSON `user_id`, `question`, optional `top_k` | `found`, `answer`, `citations`, `confidence` |
| `POST /chat` | Operator | JSON `user_id`, `message`, optional `system_prompt`, `use_documents`, `doc_top_k` | `answer` |
| `GET /history/{user_id}` | Operator | Optional query `limit`, default 50 | Recent `items` in chronological order |
| `POST /admin/role` | Admin | JSON `user_id`, `role`, optional `locked` defaulting to `true` | `ok` |

A ready upload reports `document_id`, `filename`, `status`, `pages`, and `chunks`. Inspect each item in a batch because one PDF can fail while other PDFs index successfully. A failed item may include an `error`.

Each document citation identifies a filename, a page, a chunk index, and a numbered snippet. The response exposes `confidence` as a heuristic category. Treat `found: false` as an abstention.

The API applies a combined per-minute limit to chat, uploads, and document questions. An HTTP 429 response includes a `Retry-After` header. Upload limits and the rate can be configured in [the environment template](../.env.example).

Chat accepts three document modes.

- `auto` allows the assistant to use document tools when appropriate.
- `always` routes the turn through grounded document retrieval and permits abstention.
- `never` excludes document tools and retrieval from the turn.

For applications using the legacy routes, add the appropriate `X-API-Key` header and configure the Ollama models explicitly before rollout.
