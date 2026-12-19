# AI-Powered Research Assistant with RAG 2024

An offline-first, single-user research application for PDF, Markdown and text
documents. Search with **BM25 + dense vectors**, fuse ranks, rerank candidates,
generate a source-tagged answer locally, and inspect the evidence and timings.
The name follows the proposed 2024 project title; implementation uses contemporary
library APIs.

Two intentionally distinct configurations are provided:

| Component | Quick demo | Full CPU RAG |
|---|---|---|
| Document chunking | Word windows | LlamaIndex SentenceSplitter |
| Lexical search | Real BM25 | Real BM25 |
| Dense representations | Deterministic 512-d feature hashing | Local MiniLM sentence-transformer embeddings |
| Vector backend | NumPy cosine | FAISS IndexFlatIP or ChromaDB cosine |
| Fusion | Reciprocal rank fusion | Reciprocal rank fusion |
| Reranking | Token-coverage baseline | Local MiniLM cross-encoder |
| Answer | Extractive snippets | llama.cpp or Ollama local model |
| Persistent data | SQLite document/chunk/vector store | Same with neural vectors |
| Internet at runtime | Not required | Not required after assets are prepared |

**The demo is not a neural LLM. A sub-two-second neural end-to-end response is
a performance target, not a verified guarantee.** The project includes a
benchmark to test it on your own CPU and model.

## Option A — Quickest start (no Docker or model downloads)

Requires Python 3.12. Extract this archive, open the project folder in VS Code
or a terminal, and create a virtual environment.

```bash
python -m venv .venv
```

Activate:
- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements-core.txt
python tools/run_demo.py
```

Open **http://127.0.0.1:8000/**. Swagger API documentation is at
http://127.0.0.1:8000/docs. The app automatically indexes seven short bundled
educational documents. Upload a PDF/TXT/MD, ask a question, inspect citation
passages, compare search modes, or remove a document.

Stop with Ctrl+C. Your demo workspace persists in runtime/demo.sqlite3.
Stop the previous gateway project if it is using port 8000.

## Option B — Docker demo

```bash
docker compose up --build -d
docker compose ps
```

Open the same URL. Docker uses a named persistent data volume, with no vector
or model server ports exposed. The first build requires internet to fetch the
image and dependencies. After preparation the demo has no external runtime
service dependency. Stop with `docker compose down`, without deleting volumes.

## Option C — Full local model stack using llama.cpp (recommended for the concept)

Requires Docker Desktop/Compose v2, Python 3.12, sufficient disk/RAM for CPU
PyTorch and model weights, and network access for one-time downloads.
Actual model files are not bundled (large size and independent licenses).

1. In a virtual environment, install only the model-preparation dependency:
   `python -m pip install "huggingface-hub>=0.28,<2"`.
2. Run `python tools/prepare_models.py` to download the MiniLM embedding and
   cross-encoder weights into models/embedding and models/reranker.
3. Obtain a compatible, licensed **instruction/chat GGUF** model (small quantized
   CPU model recommended) and place it at **models/model.gguf**. The model must
   support a usable chat template. Record its source, quantization and checksum.
4. Optionally copy .env.example to .env and change CPU_THREADS, CANDIDATES,
   TOP_K, MAX_NEW_TOKENS and VECTOR_BACKEND. The Docker override sets full mode
   and local llama.cpp server automatically.
5. Start:

```bash
docker compose -f compose.yaml -f compose.full.yaml up --build -d
docker compose -f compose.yaml -f compose.full.yaml ps
```

The CPU-only llama.cpp server is on the private Compose network at llama:8080,
not published to the host. Wait for the model to finish loading.
Check http://127.0.0.1:8000/health for profile=full and vector_backend=faiss.
Health confirms local indexing, not model readiness; ask a question to verify
actual generation. If the LLM is still loading the API may return 503; retry after
inspecting `docker compose -f compose.yaml -f compose.full.yaml logs llama`.

To use **ChromaDB**, set VECTOR_BACKEND=chroma in .env before starting.
Vectors and texts persist in SQLite; Chroma's ephemeral cosine collection or
FAISS index is reconstructed from these vectors on startup, without re-embedding.
To change embedding weights, change EMBEDDING_REVISION and use a fresh DB/re-ingest.
Do not delete the data volume without backing up your indexed document text.

## Option D — Full Docker using Ollama instead of raw llama.cpp

Prepare the two neural retrieval models with tools/prepare_models.py as above.
Do not combine the Ollama and llama.cpp override files. Start the Ollama service,
download a small model while online, then start the full application:

```bash
docker compose -f compose.yaml -f compose.ollama.yaml up -d ollama
docker compose -f compose.yaml -f compose.ollama.yaml exec ollama ollama pull qwen2.5:0.5b
docker compose -f compose.yaml -f compose.ollama.yaml up --build -d
```

The default is qwen2.5:0.5b as a small example; choose a stronger model if hardware
permits and set OLLAMA_MODEL in .env to match. No GPU devices are requested;
the request options specify num_gpu=0. Once pulled, no hosted LLM API is necessary.
Use Docker log output or service commands to check readiness.

## Option E — Real local model without Docker

Install CPU PyTorch first using its official platform-specific instructions
(https://pytorch.org/get-started/locally/), then:
```bash
python -m pip install -r requirements-full.txt
python tools/prepare_models.py
```

Run a separate, already installed local model server. For llama.cpp:
```bash
llama-server -m models/model.gguf --host 127.0.0.1 --port 8080 -c 4096 -ngl 0 -t 4
```

In another terminal:
```bash
python tools/run_full.py --backend faiss --generator llama_cpp
```

For installed Ollama, pull the model and start the local Ollama server if not
already running:
```bash
ollama pull qwen2.5:0.5b
python tools/run_full.py --backend chroma --generator ollama --model qwen2.5:0.5b
```

These modes use local weights with Hugging Face/Transformers offline settings.
Only configured local origins are accepted. Initial downloads/installations need
network access, but generation/retrieval do not require an external API.

## Test and benchmark

```bash
python -m unittest discover -v
python -m tools.benchmark --repeats 5
```

The first benchmark runs the demo in-process. With a fresh running service,
benchmark the actual configured pipeline over local HTTP:
```bash
python -m tools.benchmark --live --repeats 3 --output reports/full_benchmark.local.json
```
For a real full configuration, optionally run:
```bash
python tools/full_smoke.py
```
Review the report configuration before interpreting latency. Model loading,
network transfer, prompt prefill, generation and knowledge corpus all matter.
The report's retrieval recall/MRR are filename-level measures on the seven
bundled documents, not semantic factuality grades. See docs/BENCHMARKING.md.

## Repository layout
```text
AI-Research-Assistant-RAG-2024/
├── rag/                    API, chunking, embeddings, database, search, reranking, generation
├── web/                    Responsive offline research dashboard
├── corpus/                 Seven original educational sample documents
├── models/                 Instructions for local neural and GGUF model assets
├── tools/                  Model setup, run scripts, qrels, benchmarks, full smoke test
├── tests/                  Automated core and HTTP model-contract tests
├── docs/                   Architecture, benchmark methodology, API and viva guide
├── reports/                Executed tests and demo benchmark evidence
├── Dockerfile              Lightweight and full CPU build stages
├── compose.yaml            Demo setup
├── compose.full.yaml       FAISS/Chroma + llama.cpp
├── compose.ollama.yaml     FAISS/Chroma + Ollama
└── requirements*.txt       Dependency ranges
```

## Limitations and safety
Local single-user educational assistant; not hardened for multi-user or public
deployment. No application auth, OCR, PDF layout preservation, web search,
multi-tenant isolation or real-world factuality verification. Source tag validation
rejects absent/out-of-range citation tags but cannot verify entailment. Treat
documents/model outputs as untrusted; do not give model tools or secrets.
Use only trusted PDFs (decompression/parsing can be expensive) and keep loopback
binding. Document data and embeddings are plaintext in the local SQLite database.
Deletion removes indexed rows and rebuilds the index; SQLite storage is not a
guaranteed secure erasure mechanism. Back up the database for long-term retention.

Full neural dependencies, weights, Docker, FAISS/ChromaDB and model servers were
not available in the build environment. Their integration code/config is provided,
but actual runtime and latency must be validated after installation. The verified
demo test and benchmark results are in reports/VALIDATION.md.

## Implementation references
- LlamaIndex node parsers: https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/modules/
- Sentence Transformers CrossEncoder: https://www.sbert.net/docs/package_reference/cross_encoder/model.html
- FAISS metric definitions: https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances
- Chroma collection/index configuration: https://cookbook.chromadb.dev/core/configuration/
- llama.cpp server: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- Ollama API: https://github.com/ollama/ollama/blob/main/docs/api.md
