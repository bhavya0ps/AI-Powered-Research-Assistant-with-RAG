# Validation summary — 19 December 2026

## Executed checks
- 26/26 automated Python tests passed (see test_run.txt). These cover ingestion,
  actual PDF text extraction/page provenance, deduplication, persistent data,
  reload, deletion, BM25/dense/hybrid demo search, citations, API access,
  request validation, limits and mocked local model HTTP contracts.
- Executed actual loopback FastAPI offline demo: dashboard and JS returned
  successfully, citation-bearing answer produced, uploaded/deleted synthetic
  document. Data generated during the test is excluded from this archive.
- Python compileall, JavaScript syntax check, Compose YAML and JSON parse passed.
- In-process benchmark: 50 warm demo queries, median 0.204 ms,
  p95 0.452 ms, 50/50 under two seconds.
- Live HTTP demo: 30 warm queries, median 1.656 ms,
  p95 2.283 ms, 30/30 under two seconds.
  30/30 answers had valid citation tags.
- Demo BM25, hashing-based dense and hybrid all obtained Recall@3=1.0 and
  MRR@3=1.0 on the ten authored labelled questions. This is an easy and tiny
  corpus, and shows no measured improvement between methods.

## Important limitations
The demo benchmark uses NumPy feature hashing, lexical reranking and extractive
sentences. It does **not** measure neural embedding, cross-encoder or llama.cpp /
Ollama token generation latency. The sub-two-second real LLM target remains
unverified. Citation presence does not measure factual accuracy.

Docker, FAISS, ChromaDB, Sentence Transformers, LlamaIndex and actual local model
servers/weights were not available in the build environment. The supplied full
profile is implemented but untested with those dependencies. Download models
separately and use full smoke tests plus full live benchmark before claiming a
real model result. The model provider HTTP contract was verified with in-process
mock transport only. Dashboard assets passed HTTP/static checks; no graphical
browser renderer was available for visual verification.

The dependency ranges are not a verified reproducible lock. Full-scale retrieval
quality, throughput and security/factuality are outside this small evaluation.
