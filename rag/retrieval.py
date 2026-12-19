"""BM25 + normalized dense similarity + reciprocal-rank fusion and reranking."""
from collections import Counter
import math
import time
import uuid
import numpy as np
from .models import tokens

class BM25:
    def __init__(self,chunks,k1=1.5,b=0.75):
        self.docs=[Counter(tokens(c.text)) for c in chunks]
        self.length=[sum(d.values()) for d in self.docs]
        self.avg=sum(self.length)/max(1,len(self.docs)) or 1
        df=Counter()
        for d in self.docs: df.update(d.keys())
        n=len(self.docs)
        self.idf={term:math.log(1+(n-f+0.5)/(f+0.5)) for term,f in df.items()}
        self.k1=k1; self.b=b
    def search(self,query,k):
        q=set(tokens(query))
        scored=[]
        for i,d in enumerate(self.docs):
            norm=self.k1*(1-self.b+self.b*self.length[i]/self.avg)
            score=sum(self.idf.get(t,0)*d[t]*(self.k1+1)/(d[t]+norm) for t in q if d[t])
            if score>0: scored.append((i,score))
        return sorted(scored,key=lambda x:(-x[1],x[0]))[:k]

class DenseIndex:
    def __init__(self,vectors,backend,threads):
        self.backend=backend;self.vectors=vectors;self.client=None;self.collection=None
        if backend=="faiss":
            import faiss
            faiss.omp_set_num_threads(threads)
            self.index=faiss.IndexFlatIP(vectors.shape[1])
            if len(vectors): self.index.add(vectors)
        elif backend=="chroma":
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            self.client=chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
            self.collection=self.client.create_collection("rag_"+uuid.uuid4().hex,configuration={"hnsw":{"space":"cosine","num_threads":threads}},embedding_function=None)
            for i in range(0,len(vectors),256):
                self.collection.add(ids=[str(j) for j in range(i,min(i+256,len(vectors)))],embeddings=vectors[i:i+256].tolist())
    def search(self,vector,k):
        k=min(k,len(self.vectors))
        if not k: return []
        if self.backend=="faiss":
            scores,ids=self.index.search(np.ascontiguousarray(vector[None,:],dtype=np.float32),k)
            return [(int(i),float(s)) for i,s in zip(ids[0],scores[0]) if i>=0 and np.isfinite(s)]
        if self.backend=="chroma":
            result=self.collection.query(query_embeddings=[vector.tolist()],n_results=k,include=["distances"])
            return [(int(i),1-float(d)) for i,d in zip(result["ids"][0],result["distances"][0]) if np.isfinite(d)]
        scores=self.vectors@vector
        ids=np.argsort(-scores,kind="stable")[:k]
        return [(int(i),float(scores[i])) for i in ids]
    def close(self):
        if self.collection is not None:
            self.client.delete_collection(self.collection.name)

class Retriever:
    def __init__(self,chunks,vectors,embedder,reranker,s):
        self.chunks=chunks;self.bm25=BM25(chunks);self.dense=DenseIndex(vectors,s.vector_backend,s.threads)
        self.embedder=embedder;self.reranker=reranker;self.s=s
    def close(self): self.dense.close()
    def search(self,query,k=None,method="hybrid"):
        k=k or self.s.top_k
        start=time.perf_counter()
        if not self.chunks or not tokens(query): return [],{"bm25_ms":0,"embedding_ms":0,"dense_ms":0,"fusion_ms":0,"rerank_ms":0,"retrieval_ms":0}
        t=time.perf_counter()
        lex=self.bm25.search(query,self.s.candidates) if method!="dense" else []
        t1=time.perf_counter()
        dense=[]
        if method!="bm25":
            v=self.embedder.encode([query])[0];t2=time.perf_counter()
            dense=[(i,s) for i,s in self.dense.search(v,self.s.candidates) if s>=self.s.dense_min]
        else: t2=t1
        t3=time.perf_counter()
        lexical=dict(lex);semantic=dict(dense)
        fused={}
        for ranking in [lex,dense]:
            for rank,(i,_) in enumerate(ranking,1): fused[i]=fused.get(i,0)+1/(60+rank)
        candidates=sorted(fused,key=lambda i:(-fused[i],i))[:self.s.candidates]
        t4=time.perf_counter()
        if method=="hybrid" and candidates:
            scores=self.reranker.score(query,[self.chunks[i].text for i in candidates])
            if len(scores)!=len(candidates) or not np.isfinite(scores).all(): raise RuntimeError("Invalid reranker output")
        else: scores=[fused[i] for i in candidates]
        pairs=sorted(zip(candidates,scores),key=lambda x:(-x[1],-fused[x[0]],x[0]))[:k]
        result=[{"chunk":self.chunks[i],"bm25_score":lexical.get(i),"dense_score":semantic.get(i),
                 "rrf_score":fused[i],"rerank_score":float(score) if method=="hybrid" else None} for i,score in pairs]
        end=time.perf_counter()
        ms=lambda a,b:round((b-a)*1000,3)
        return result,{"bm25_ms":ms(t,t1),"embedding_ms":ms(t1,t2),"dense_ms":ms(t2,t3),"fusion_ms":ms(t3,t4),"rerank_ms":ms(t4,end),"retrieval_ms":ms(start,end)}
