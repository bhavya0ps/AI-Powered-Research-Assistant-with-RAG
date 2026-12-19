"""Run real CPU embeddings/reranker and selected local backend outside Docker."""
import argparse
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser()
p.add_argument("--backend",choices=["faiss","chroma"],default="faiss")
p.add_argument("--generator",choices=["llama_cpp","ollama","extractive"],default="llama_cpp")
p.add_argument("--url",default=None)
p.add_argument("--model",default="local")
p.add_argument("--threads",type=int,default=4)
p.add_argument("--db",default=str(ROOT/"runtime/full.sqlite3"))
a=p.parse_args()
os.environ.update(RAG_PROFILE="full",VECTOR_BACKEND=a.backend,GENERATOR=a.generator,DB_PATH=a.db,
                  MODEL_ROOT=str(ROOT/"models"),LLM_URL=a.url or ("http://127.0.0.1:11434" if a.generator=="ollama" else "http://127.0.0.1:8080"),
                  LLM_MODEL=a.model,CPU_THREADS=str(a.threads),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false",ANONYMIZED_TELEMETRY="false")
import uvicorn
uvicorn.run("rag.api:create_app",factory=True,host="127.0.0.1",port=8000,access_log=False,proxy_headers=False)
