# Architecture

```mermaid
flowchart TD
    A[Local user dashboard] --> B[FastAPI]
    B --> C[Upload PDF TXT MD]
    C --> D[Extract text and page metadata]
    D --> E[Chunking: LlamaIndex in full mode]
    E --> F[CPU sentence embeddings]
    F --> G[(SQLite chunks + vectors)]
    G --> H[BM25 lexical index]
    G --> I[FAISS or Chroma dense index]
    B --> J[Question]
    J --> H
    J --> I
    H --> K[Reciprocal rank fusion]
    I --> K
    K --> L[Cross-encoder reranking]
    L --> M[Top passages + stable source IDs]
    M --> N[Local llama.cpp or Ollama]
    N --> O[Citation tag validation]
    O --> P[Answer + evidence + stage timings]
```

## Ingestion
A file is validated by supported suffix and extraction. PDF pages retain
1-based page numbers; TXT/MD have null page. Raw binary files are not retained.
Each source document ID is SHA-256 of its file bytes; same-byte uploads are
deduplicated even if renamed. Each chunk has document ID + ordinal. Full mode
uses LlamaIndex SentenceSplitter with the local embedding tokenizer, 220 tokens
and 35 overlap (demo uses 160-word windows, overlap 30). Neural embeddings are
normalized float32 vectors. SQLite stores chunk text, page, filename and
embeddings as BLOBs with an embedding signature. Switching FAISS/Chroma can reuse
the same vectors. Replacing weights requires a new ingestion/signature.

The engine computes a replacement index before committing each document
mutation, swaps the active index after commit, and serializes operations with
a process lock. The SQLite database is authoritative; restart reconstructs the
indexes without recomputing vectors. Only one server worker is supported per DB
in this implementation. Limits: 8 MiB file, 80 PDF pages, 400,000 extracted
characters, 250 documents, 10,000 chunks. These limits are not a sandbox for
malicious PDF parsers. Corpus changes may be slow on CPU.

## Retrieval
- **BM25:** lexical scoring with term frequency saturation (k1=1.5), length
  normalization (b=0.75) and positive smooth inverse document frequency.
- **Dense:** cosine similarity using normalized vectors; FAISS exact inner
  product or Chroma HNSW cosine. Chroma returns cosine distance, converted to
  1-distance. The demo uses exact NumPy inner product of hashed vectors.
- **Candidate filter:** BM25 score >0 or dense similarity >= configured threshold
  (default 0.20, must calibrate for real data).
- **RRF:** for item d, sum 1/(60+rank(d)) over both lists. Raw score scales
  are not mixed. Select up to CANDIDATES from the fused ranks.
- **Cross-encoder:** score (question, candidate passage) pairs with CPU MiniLM;
  sort descending scores, top TOP_K returned. Scores are relevance ranking
  values, not calibrated probabilities. Demo uses lexical coverage instead.

## Generation and evidence
The model receives a fixed system instruction and JSON-encoded question plus
untrusted passages tagged [S1] etc. Context is capped at 4,500 characters and
1,600 characters per source. Output is capped by MAX_NEW_TOKENS. An answer
without at least one valid source tag or with a fabricated numbered tag is
withheld. Valid tags do not prove the answer is supported; inspect exact
retrieved text. The app never calls tools or executes document instructions.
No-retrieval → insufficient evidence. Matching retrieval is also not proof that
the evidence is sufficient. Demo extraction returns matching sentences only.

## Latency design
- Small off-the-shelf MiniLM models on CPU; configurable worker threads.
- One query embedding, no re-embedding indexed documents on each question.
- Fast candidate retrieval; rerank only the candidate shortlist.
- Limited context and output tokens; compact quantized GGUF for CPU.
- Persistent vectors avoid cold index embedding.
- No hidden response cache; repeated queries are actually processed.
- Time each stage and report warm and first-query wall times separately.

The process lock avoids concurrent model contention but serializes requests.
Queue wait is measured. A CPU-only full pipeline under two seconds needs
hardware/model-specific benchmarking; smaller cap may reduce answer quality.
