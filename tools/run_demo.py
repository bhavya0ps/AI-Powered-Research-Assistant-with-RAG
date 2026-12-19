"""Quickstart, no model downloads. Run at project root."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.update(RAG_PROFILE="demo",VECTOR_BACKEND="numpy",GENERATOR="extractive",
                  DB_PATH=str(ROOT/"runtime/demo.sqlite3"))
import uvicorn
uvicorn.run("rag.api:create_app",factory=True,host="127.0.0.1",port=8000,access_log=False,proxy_headers=False)
