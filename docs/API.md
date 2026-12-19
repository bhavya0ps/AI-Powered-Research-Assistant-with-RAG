# Local API reference

Base URL: http://127.0.0.1:8000. Interactive Swagger: /docs. Single-user
loopback-only lab. Requests from browser mutation origins other than the expected
local port are rejected. Use the provided port unless also updating origin checks.

| Method / route | Purpose |
|---|---|
| GET /health | Profile, index, generator, corpus counts |
| GET /v1/documents | List indexed document metadata |
| POST /v1/documents | Multipart upload field file |
| DELETE /v1/documents/{doc_id} | Delete document, chunks and rebuild indexes |
| POST /v1/search | Compare bm25 / dense / hybrid retrieval without generation |
| POST /v1/ask | Hybrid retrieve + answer generation + citation sources |

Example (curl, use curl.exe on Windows if needed):
```bash
curl http://127.0.0.1:8000/health
curl -F "file=@corpus/02_bm25.md" http://127.0.0.1:8000/v1/documents
curl -H "Content-Type: application/json" -d '{"question":"How does hybrid retrieval work?","top_k":3}' http://127.0.0.1:8000/v1/ask
curl -H "Content-Type: application/json" -d '{"question":"cosine similarity","method":"dense","top_k":3}' http://127.0.0.1:8000/v1/search
```
Use the returned document ID with DELETE. Quoting rules differ in PowerShell;
the dashboard or Swagger is an easy alternative.

Answer contains answer, status, sources, profile, generator, vector_backend and
timing. Each source includes label, doc_id, filename, page, ordinal, chunk_id,
text, bm25_score, dense_score, rrf_score and rerank_score. Null means no score
for that ranker. Status: answered, insufficient_evidence or unverified_citations.
HTTP 413 exceeds size; 422 invalid file/question; 404 unknown document ID;
503 unavailable local model or retrieval error. Local 200 with insufficient
evidence is not a failed HTTP request.
