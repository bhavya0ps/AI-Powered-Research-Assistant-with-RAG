# Project report and viva guide

## Problem and objective
Research documents can be too lengthy to inspect manually. A local
retrieval-augmented assistant finds relevant evidence, answers queries with
traceable source passages and avoids requiring a cloud generation service.
The objective is to integrate complementary lexical/semantic retrieval,
reranking, local inference and a reproducible CPU latency measurement.

## Demonstrate
1. Open the dashboard and show indexed educational documents.
2. Upload your own trusted text/PDF; explain chunking and page metadata.
3. Ask a question and inspect the cited answer and exact source excerpts.
4. Compare BM25 and dense mode, then hybrid mode.
5. Show elapsed retrieval/reranking/generation timings separately.
6. Delete your new file and show the source no longer appears.
7. Run a real full-model benchmark on the target CPU before claiming <2 s.
   If demo-only, explicitly call it a hashing/extractive baseline.

## Viva questions
- What is RAG? Retrieval-augmented generation retrieves relevant document
  passages and supplies them to a language model as context.
- BM25 versus dense retrieval? BM25 emphasizes matching exact words; learned
  dense retrieval represents text as vectors for semantic similarity.
- Why hybrid? Complementary evidence can improve recall; RRF combines ranks
  without comparing different score units. This must be tested on real qrels.
- Why cross-encoder reranking? A pairwise model jointly reads the query and
  passage, improving contextual relevance ranking at extra computational cost.
- Why FAISS or Chroma? Both index vectors; FAISS is a similarity search library,
  while Chroma provides a vector collection interface. Here SQLite retains the
  authoritative persistent embeddings and metadata.
- What does LlamaIndex do? Provides token-aware sentence chunking in full mode.
- Why llama.cpp or Ollama? Both provide local inference APIs; quantized models
  can run on CPUs without sending the documents to an external model API.
- How measure latency? Separate first-run, warm end-to-end p95, retrieval
  latency, generation latency and workload configuration.
- Can citations guarantee factuality? No. They show which passages were
  retrieved. Citation tags can be syntactically valid yet factually unsupported.
- Limitations? No OCR, full-model benchmark pending, single-user design, tiny
  authored test corpus and English-oriented retrieval models.

## Honest resume description
"Developed an offline-first research assistant with BM25 and configurable
FAISS/ChromaDB retrieval, RRF, cross-encoder integration, local llama.cpp/Ollama
generation adapters, FastAPI and Docker. Implemented persistent document indexing,
citation evidence and configurable CPU benchmark tooling. Validated the core
offline demo and API tests." Add actual neural model latency only after testing.
