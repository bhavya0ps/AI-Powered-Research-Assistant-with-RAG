# Performance evaluation and sub-2-second target

## Reproducibility
The corpus contains 7 short authored educational documents and 10 labelled
questions, each with expected relevant filenames in tools/qrels.json. The
benchmark compares BM25-only, dense-only, and hybrid with reranking. For each
method, recall@3 and reciprocal rank@3 are computed once per labelled query;
the latency samples repeat all questions. Filename-level metrics deduplicate
retrieved filenames; document ranking is not passage-level or answer grading.

Warm-up: record first ask separately, warm each retrieval mode once, then
measure repeated queries. In-process benchmark includes engine wall-clock time;
live benchmark includes local HTTP round trip. The API reports BM25, embedding,
dense, fusion, rerank, aggregate retrieval, generation, queue and total server
timings. No cache is used. Store raw JSON reports alongside configuration and
hardware metadata. Use a fresh seeded corpus for comparable results.

- Recall@k = relevant documents returned in first k / total relevant documents.
- MRR@k = average of 1/rank of first relevant result (zero if none).
- Median: middle observation; p95: 95th percentile latency.
- Target: **warm end-to-end wall p95 < 2,000 ms**, with model configuration and
  completed query denominator recorded. Also report maximum and first ask.
- Check source relevance and human factual correctness; valid citation tag count
  is not equivalent to accurate or grounded answers.

## Test real full CPU setup
1. Install and start full models using README. Confirm expected profile and
   actual generator. Do not benchmark extractive mode and call it llama.cpp.
2. Execute tools/full_smoke.py, inspect returned citations.
3. Run live benchmark with at least 3 repeats, then increase test set size.
4. Report OS/CPU model, physical cores, RAM, GGUF/model version & quantization,
   embedding/reranker revisions, corpus size/chunk count, context length and
   max output tokens. The included benchmark records what it can automatically;
   add missing hardware/model metadata manually.
5. Compare real baseline, dense and hybrid quality, then tune one variable at
   a time (CPU_THREADS, CANDIDATES, TOP_K, MAX_NEW_TOKENS). Use identical qrels
   and model settings for fair comparison. If target is missed, state it;
   don't redefine the target as retrieval-only or use cached answers.

Cold model load, long documents, larger models, multiple users, longer outputs,
and PDF ingestion latency are distinct from this warm question benchmark.
The tiny demo corpus produces optimistic retrieval metrics and cannot establish
a general quality improvement from hybrid search. Actual model weights and
full backend were not exercised in the build environment.
