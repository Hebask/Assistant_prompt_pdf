#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
override=$(mktemp)
project="rag-smoke-${RANDOM}"
export OPERATOR_API_KEY ADMIN_API_KEY
OPERATOR_API_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
ADMIN_API_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')

cat > "$override" <<'YAML'
services:
  api:
    ports: !override
      - "127.0.0.1::8000"
    environment:
      OLLAMA_URL: http://127.0.0.1:1
  mongo:
    volumes: !reset []
    tmpfs: ["/data/db:rw,size=1024m"]
YAML
compose=(docker compose --project-name "$project" -f compose.yml -f "$override")
trap '"${compose[@]}" down --volumes >/dev/null 2>&1 || true; rm -f -- "$override"' EXIT

docker build --secret id=build_ca,src=/etc/ssl/certs/ca-certificates.crt -t "$project-api" .
"${compose[@]}" up --no-build --detach --wait --wait-timeout 90
endpoint="http://$("${compose[@]}" port api 8000)"
curl -fsS "$endpoint/health" | python3 -c 'import json, sys; assert json.load(sys.stdin) == {"status": "ok"}'
curl -fsS "$endpoint/openapi.json" >/dev/null
status=$(curl -sS -o /dev/null -w '%{http_code}' "$endpoint/history/synthetic-smoke")
test "$status" = 401
printf 'X-API-Key: %s\n' "$OPERATOR_API_KEY" |
  curl -fsS --header @- "$endpoint/history/synthetic-smoke" |
  python3 -c 'import json, sys; assert json.load(sys.stdin) == {"items": []}'
curl -sS "$endpoint/ready" |
  python3 -c 'import json, sys; assert json.load(sys.stdin)["checks"] == {"mongo": "ok", "ollama": "unavailable"}'
"${compose[@]}" exec -T api python - <<'PY'
from app.config import Settings
from app.db import create_mongo_client
from app.doc_repo import fetch_user_chunks

with create_mongo_client(Settings()) as client:
    db = client["container_smoke_index"]
    for index, owner, status, model in [
        (0, "synthetic-a", "ready", None),
        (1, "synthetic-b", "ready", None),
        (2, "synthetic-a", "processing", None),
        (3, "synthetic-a", "ready", "other-embedding-model"),
    ]:
        parent = db.documents.insert_one({"user_id": owner, "status": status})
        chunk = {
            "document_id": str(parent.inserted_id),
            "user_id": "synthetic-a",
            "chunk_index": index,
        }
        if model is not None:
            chunk["embedding_model"] = model
        db.document_chunks.insert_one(chunk)
    with fetch_user_chunks(
        db, user_id="synthetic-a", embedding_model="nomic-embed-text:v1.5", limit=10
    ) as chunks:
        assert [chunk["chunk_index"] for chunk in chunks] == [0]
PY
printf '%s\n' 'Container smoke checked liveness, OpenAPI, access, readiness and MongoDB document isolation.'
