from dataclasses import dataclass,field
from pathlib import Path
import os
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
@dataclass
class Settings:
    profile:str=field(default_factory=lambda:os.getenv("RAG_PROFILE","demo"))
    vector_backend:str=field(default_factory=lambda:os.getenv("VECTOR_BACKEND","numpy"))
    generator:str=field(default_factory=lambda:os.getenv("GENERATOR","extractive"))
    db_path:str=field(default_factory=lambda:os.getenv("DB_PATH",str(ROOT/"runtime/research.sqlite3")))
    model_root:Path=field(default_factory=lambda:Path(os.getenv("MODEL_ROOT",str(ROOT/"models"))))
    embedding_revision:str=field(default_factory=lambda:os.getenv("EMBEDDING_REVISION","minilm-local-v1"))
    llm_url:str=field(default_factory=lambda:os.getenv("LLM_URL","http://127.0.0.1:8080"))
    llm_model:str=field(default_factory=lambda:os.getenv("LLM_MODEL","local"))
    threads:int=field(default_factory=lambda:int(os.getenv("CPU_THREADS","4")))
    candidates:int=field(default_factory=lambda:int(os.getenv("CANDIDATES","8")))
    top_k:int=field(default_factory=lambda:int(os.getenv("TOP_K","3")))
    max_tokens:int=field(default_factory=lambda:int(os.getenv("MAX_NEW_TOKENS","160")))
    dense_min:float=field(default_factory=lambda:float(os.getenv("DENSE_MIN","0.20")))
    seed:bool=field(default_factory=lambda:os.getenv("SEED_CORPUS","true").lower()=="true")
    max_upload:int=8*1024*1024
    max_pages:int=80
    max_chars:int=400000
    max_chunks:int=10000
    max_docs:int=250
    context_chars:int=4500

    def validate(self):
        if self.profile not in ("demo","full"): raise ValueError("RAG_PROFILE must be demo or full")
        if self.vector_backend not in ("numpy","faiss","chroma"): raise ValueError("Invalid vector backend")
        if self.generator not in ("extractive","llama_cpp","ollama"): raise ValueError("Invalid generator")
        if self.profile=="demo" and (self.vector_backend!="numpy" or self.generator!="extractive"):
            raise ValueError("Demo mode uses NumPy and extractive generation; choose full for model adapters.")
        if self.profile=="full" and self.vector_backend=="numpy":
            raise ValueError("Full mode requires FAISS or Chroma")
        if not (1<=self.threads<=64 and 1<=self.top_k<=self.candidates<=30 and 16<=self.max_tokens<=512 and 0<=self.dense_min<=1):
            raise ValueError("Invalid CPU or retrieval limits")
        if self.generator!="extractive":
            p=urlparse(self.llm_url)
            # fixed operator-configured local HTTP origin; no user supplied endpoints
            if p.scheme!="http" or p.hostname not in ("127.0.0.1","localhost","::1","host.docker.internal","llama","ollama") or p.username or p.password or p.path not in ("","/") or p.query or p.fragment:
                raise ValueError("LLM_URL must be a known local HTTP origin")
        return self
