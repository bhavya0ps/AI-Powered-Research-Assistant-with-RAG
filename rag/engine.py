"""Offline corpus lifecycle plus timed retrieval/generation pipeline."""
from pathlib import Path
import threading
import time
import numpy as np
from .config import ROOT
from .ingest import WordSplitter,LlamaSplitter,make_chunks,IngestError,safe_name
from .models import HashEmbedder,NeuralEmbedder,LexicalReranker,NeuralReranker
from .generator import Extractive,LocalLLM,NO_ANSWER,validate_citations
from .store import Store
from .retrieval import Retriever

class Engine:
    def __init__(self,s,embedder=None,reranker=None,generator=None):
        self.s=s.validate()
        self.lock=threading.RLock()
        self.embedder=embedder or (HashEmbedder() if s.profile=="demo" else NeuralEmbedder(s))
        self.reranker=reranker or (LexicalReranker() if s.profile=="demo" else NeuralReranker(s))
        self.splitter=WordSplitter() if s.profile=="demo" else LlamaSplitter(s.model_root)
        self.generator=generator or (Extractive() if s.generator=="extractive" else LocalLLM(s))
        self.store=Store(s.db_path,self.embedder.signature,self.embedder.dimension)
        self.index=None
        try:
            self.index=self._build(*self.store.snapshot())
            if s.seed and not self.store.seeded():
                for path in sorted((ROOT/"corpus").glob("*.md")):
                    self.add_document(path.name,path.read_bytes())
                self.store.mark_seeded()
        except Exception:
            self.close()
            raise

    def _build(self,chunks,vectors):
        # Keep deterministic index order across restart; IDs remain stable.
        order=sorted(range(len(chunks)),key=lambda i:(chunks[i].doc_id,chunks[i].ordinal))
        return Retriever([chunks[i] for i in order],np.ascontiguousarray(vectors[order],dtype=np.float32),self.embedder,self.reranker,self.s)
    def _swap(self,index):
        old=self.index;self.index=index
        if old:
            try: old.close()
            except Exception: pass

    def add_document(self,filename,data):
        with self.lock:
            if len(data)>self.s.max_upload: raise IngestError("File exceeds upload limit")
            doc_id,name,chunks=make_chunks(filename,data,self.s,self.splitter)
            if self.store.contains(doc_id):
                old=next(x for x in self.store.list() if x["id"]==doc_id)
                return {**old,"duplicate":True}
            existing,vectors=self.store.snapshot()
            if len(existing)+len(chunks)>self.s.max_chunks or len(self.store.list())>=self.s.max_docs:
                raise IngestError("Corpus capacity exceeded")
            new=self.embedder.encode([c.text for c in chunks])
            if new.shape!=(len(chunks),self.embedder.dimension) or not np.isfinite(new).all():
                raise RuntimeError("Invalid embedding result")
            next_index=self._build(existing+chunks,np.concatenate([vectors,new],axis=0))
            try: self.store.add(doc_id,name,len(data),chunks,new)
            except Exception:
                next_index.close();raise
            self._swap(next_index)
            return {"id":doc_id,"filename":name,"bytes":len(data),"chunks":len(chunks),"duplicate":False}

    def delete_document(self,id):
        with self.lock:
            if not self.store.contains(id): return False
            chunks,vectors=self.store.snapshot()
            kept=[i for i,c in enumerate(chunks) if c.doc_id!=id]
            next_index=self._build([chunks[i] for i in kept],vectors[kept])
            try: deleted=self.store.delete(id)
            except Exception:
                next_index.close();raise
            self._swap(next_index)
            return deleted

    def documents(self):
        with self.lock: return self.store.list()

    def _retrieve(self,query,k,method):
        results,timing=self.index.search(query,k,method)
        sources=[];remaining=self.s.context_chars
        for item in results:
            c=item["chunk"]
            excerpt=c.text[:min(1600,remaining)]
            if not excerpt: break
            remaining-=len(excerpt)
            sources.append({"label":f"S{len(sources)+1}","doc_id":c.doc_id,"filename":c.filename,
                "page":c.page,"chunk_id":c.id,"ordinal":c.ordinal,"text":excerpt,
                **{key:(round(value,6) if value is not None else None) for key,value in item.items() if key!="chunk"}})
        return sources,timing

    def search(self,query,k=None,method="hybrid"):
        with self.lock: return self._retrieve(query,k,method)

    def ask(self,query,k=None):
        start=time.perf_counter()
        with self.lock:
            active=time.perf_counter()
            sources,timing=self._retrieve(query,k,"hybrid")
            before_gen=time.perf_counter()
            if sources:
                raw=self.generator.generate(query,sources)
                answer,status=validate_citations(raw,sources)
                if raw==NO_ANSWER: status="insufficient_evidence"
            else: answer,status=NO_ANSWER,"insufficient_evidence"
            end=time.perf_counter()
        return {"answer":answer,"status":status,"sources":sources,"profile":self.s.profile,"generator":self.s.generator,
                "vector_backend":self.s.vector_backend,"timing":{"queue_ms":round((active-start)*1000,3),**timing,
                "generation_ms":round((end-before_gen)*1000,3),"total_ms":round((end-start)*1000,3)}}

    def status(self):
        with self.lock:
            return {"status":"ready","profile":self.s.profile,"vector_backend":self.s.vector_backend,"generator":self.s.generator,
                    "embedding":"hashing-demo" if self.s.profile=="demo" else "sentence-transformers-cpu",
                    "reranker":"lexical-demo" if self.s.profile=="demo" else "cross-encoder-cpu",
                    "documents":len(self.store.list()),"chunks":len(self.index.chunks),"cpu_threads":self.s.threads,
                    "target_ms":2000}

    def close(self):
        if self.index: self.index.close()
        self.store.close()
