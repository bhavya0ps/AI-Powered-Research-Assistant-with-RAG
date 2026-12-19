"""Opt-in verification of a running local full model stack; only synthetic corpus."""
import json
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[1]

def main():
    checks={};doc=None
    with httpx.Client(base_url="http://127.0.0.1:8000",timeout=140,trust_env=False) as c:
        h=c.get("/health");h.raise_for_status();meta=h.json()
        if meta["profile"]!="full" or meta["generator"] not in ("llama_cpp","ollama"):
            raise SystemExit("Start full neural stack with local LLM first.")
        checks["full_mode"]=meta["vector_backend"] in ("faiss","chroma") and meta["reranker"]=="cross-encoder-cpu"
        try:
            r=c.post("/v1/documents",files={"file":("smoke-unique.txt",b"Synthetic research specimen code ZETA-973. The specimen is blue.","text/plain")});r.raise_for_status()
            d=r.json()
            if d["duplicate"]:raise SystemExit("Existing smoke file found; remove manually before rerunning.")
            doc=d["id"]
            s=c.post("/v1/search",json={"question":"ZETA-973 specimen code","method":"hybrid"});s.raise_for_status()
            checks["neural_retrieval"]=any(x["doc_id"]==doc for x in s.json()["sources"])
            a=c.post("/v1/ask",json={"question":"What does BM25 do?","top_k":3});a.raise_for_status()
            out=a.json()
            checks["local_generation_with_valid_citations"]=out["status"]=="answered" and "[S" in out["answer"]
            timing=out["timing"]
        finally:
            if doc:checks["delete_cleanup"]=c.delete("/v1/documents/"+doc).status_code==200
    report={"configuration":meta,"checks":checks,"timing":timing,"passed":all(checks.values())}
    (ROOT/"reports/full_smoke.local.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    if not report["passed"]:raise SystemExit(1)
if __name__=="__main__":main()
