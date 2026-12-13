# Data handling

The default Compose stack sends PDF text and prompts to its Ollama service on the local Docker network. If you change `OLLAMA_URL` or `MONGODB_URI`, those destinations receive the relevant inputs or records.

MongoDB stores document metadata, extracted chunks, embeddings, memory, role configuration, and chat history. Treat the MongoDB volume and backups as sensitive. The upload route uses PDF bytes during indexing. Use a disposable database for evaluation. Stop the stack and drop only the corresponding disposable database or volume when you finish.

The shared operator key authorizes requests within the trusted local deployment. Workspace labels scope database queries and are chosen by the operator. Separate end-user identities, operator access management, TLS, and network controls are required before exposing this service to users outside that trust boundary. The admin key permits role changes. Keep both keys in runtime configuration and set unique values per deployment.

Chunks are gated by the owning document, its ready status, and compatible embeddings. Bounded extraction, indexing and retrieval limit work per request. Treat retrieved text as untrusted input. Use public or synthetic files while testing, and review citations against the underlying PDF.
