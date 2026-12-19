# Model assets (not bundled)
Run tools/prepare_models.py online once to obtain the MiniLM embedding and cross-encoder
reranker directories. The application never downloads weights at inference time.
For llama.cpp obtain a compatible, licensed instruction-tuned GGUF model (a small
quantized model is recommended for CPU) and place it at models/model.gguf.
For Ollama pull a compatible local chat model separately. No model weights are
included in this ZIP. Record the source, revision, license and SHA-256 for each model
you use; change EMBEDDING_REVISION and reindex whenever the embedding weights change.
