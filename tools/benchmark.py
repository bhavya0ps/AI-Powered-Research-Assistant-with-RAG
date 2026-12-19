"""Reproducible benchmark; local in-process demo or live local server actual model."""
import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime,timezone
from pathlib import Path
import httpx
import numpy as np
from rag.config import ROOT,Settings
from rag.engine import Engine

def stats(xs):
    return {"n":len(xs),"median_ms":round(statistics.median(xs),3),"p95_ms":round(float(np.percentile(xs,95)),3),
            "min_ms":round(min(xs),3),"max_ms":round(max(xs),3),"below_2000_ms":sum(x<2000 for x in xs)}
def metric(items,relevant,k=3):
    unique=[]
    for x in items:
        if x["filename"] not in unique: unique.append(x["filename"])
    first=next((i+1 for i,x in enumerate(unique[:k]) if x in relevant),None)
    return len(set(unique[:k])&set(relevant))/len(set(relevant)), 1/first if first else 0.0

def run(live=False,repeats=3):
    cases=json.loads((ROOT/"tools/qrels.json").read_text())
    engine=None;client=None
    t=time.perf_counter()
    if live:
        client=httpx.Client(base_url="http://127.0.0.1:8000",timeout=140,trust_env=False,follow_redirects=False)
        def request(path,payload):
            r=client.post(path,json=payload);r.raise_for_status();return r.json()
        def search(q,method):
            data=request("/v1/search",{"question":q,"method":method,"top_k":3});return data["sources"],data["timing"]
        def ask(q): return request("/v1/ask",{"question":q,"top_k":3})
        ready=client.get("/health");ready.raise_for_status();meta=ready.json()
    else:
        engine=Engine(Settings(profile="demo",vector_backend="numpy",generator="extractive",db_path=":memory:",seed=True))
        search=lambda q,method:engine.search(q,3,method)
        ask=lambda q:engine.ask(q,3)
        meta=engine.status()
    setup_ms=round((time.perf_counter()-t)*1000,3)
    try:
        # Record first request separately, warm each search mode once thereafter.
        start=time.perf_counter();first=ask(cases[0]["query"])
        first_ms=(time.perf_counter()-start)*1000
        method_results={}
        for method in ("bm25","dense","hybrid"):
            search(cases[0]["query"],method)
            recall=[];mrr=[];wall=[];server=[]
            for i in range(repeats):
                for row in cases:
                    start=time.perf_counter();sources,timing=search(row["query"],method);wall.append((time.perf_counter()-start)*1000)
                    server.append(timing["retrieval_ms"])
                    if i==0:
                        r,m=metric(sources,row["relevant"]);recall.append(r);mrr.append(m)
            method_results[method]={"recall_at_3":round(statistics.mean(recall),4),"mrr_at_3":round(statistics.mean(mrr),4),
                                    "retrieval_server":stats(server),"observed_wall":stats(wall)}
        walls=[];totals=[];gen=[];retrieval=[];answers=[]
        for _ in range(repeats):
            for row in cases:
                start=time.perf_counter();d=ask(row["query"]);walls.append((time.perf_counter()-start)*1000)
                totals.append(d["timing"]["total_ms"]);gen.append(d["timing"]["generation_ms"]);retrieval.append(d["timing"]["retrieval_ms"])
                answers.append(d["status"]=="answered")
        return {"generated_utc":datetime.now(timezone.utc).isoformat(),
            "scope":"live_http" if live else "in_process_demo",
            "configuration":meta,"environment":{"platform":platform.platform(),"processor":platform.processor() or "not exposed","logical_cpus":os.cpu_count(),"numpy":np.__version__},
            "queries":len(cases),"repeats":repeats,"setup_or_health_ms":setup_ms,"first_ask_wall_ms":round(first_ms,3),
            "first_answer_status":first["status"],"retrieval_methods":method_results,
            "answering":{"wall":stats(walls),"server_total":stats(totals),"retrieval":stats(retrieval),"generation":stats(gen),
                "citation_valid_answer_count":sum(answers),"completed":len(answers)},
            "target_ms":2000,"target_met_on_warm_p95":stats(walls)["p95_ms"]<2000,
            "limitations":"Small authored corpus/qrels; filename-level retrieval relevance, not factual answer grading. In-process demo uses hashing, lexical reranking and extractive output, not neural inference. Live run includes local HTTP wall time; model warmup and corpus size matter."}
    finally:
        if engine:engine.close()
        if client:client.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--live",action="store_true",help="Benchmark local running app on seeded corpus (no external hosts)")
    p.add_argument("--repeats",type=int,default=3,choices=range(1,11))
    p.add_argument("--output",default=str(ROOT/"reports/benchmark.local.json"))
    args=p.parse_args()
    report=run(args.live,args.repeats)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
