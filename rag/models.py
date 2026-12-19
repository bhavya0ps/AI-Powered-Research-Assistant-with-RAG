"""CPU model adapters. Full mode fails if local weights are unavailable."""
import hashlib
import os
import re
import numpy as np

STOP=set("a an the of in on at to for and or is are was were what why how when where which who do does did can could should would tell me about explain please from by with it this that be as have has".split())
def tokens(text):
    return [x for x in re.findall(r"[\w]+",text.lower()) if x not in STOP and len(x)>1]

def normalize(arr):
    arr=np.ascontiguousarray(arr,dtype=np.float32)
    return np.ascontiguousarray(arr/np.maximum(np.linalg.norm(arr,axis=1,keepdims=True),1e-12),dtype=np.float32)

class HashEmbedder:
    """Deterministic feature hashing, not a neural semantic embedder."""
    dimension=512
    signature="hash-v1-512"
    def encode(self,texts):
        vec=np.zeros((len(texts),self.dimension),dtype=np.float32)
        for i,text in enumerate(texts):
            for word in tokens(text):
                h=int.from_bytes(hashlib.blake2b(word.encode(),digest_size=8).digest(),"little")
                vec[i,h%self.dimension]+=1 if h>>63 else -1
        return normalize(vec)

class NeuralEmbedder:
    def __init__(self,s):
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        os.environ["TOKENIZERS_PARALLELISM"]="false"
        import torch
        torch.set_num_threads(s.threads)
        from sentence_transformers import SentenceTransformer
        path=s.model_root/"embedding"
        if not path.is_dir(): raise RuntimeError("Missing local embedding weights; run tools/prepare_models.py first")
        self.model=SentenceTransformer(str(path),device="cpu",local_files_only=True,trust_remote_code=False)
        self.model.max_seq_length=256
        self.dimension=int(self.model.get_sentence_embedding_dimension())
        # Include explicit operator revision and architecture dimension in persistent-store compatibility.
        self.signature=f"neural:{s.embedding_revision}:{self.dimension}:max256"
    def encode(self,texts):
        if not texts: return np.empty((0,self.dimension),dtype=np.float32)
        return normalize(self.model.encode(texts,batch_size=16,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False))

class LexicalReranker:
    """Demo scoring based on token coverage; deliberately not a cross-encoder."""
    def score(self,query,texts):
        q=set(tokens(query))
        return [len(q & set(tokens(t)))/max(1,len(q)) for t in texts]

class NeuralReranker:
    def __init__(self,s):
        from sentence_transformers import CrossEncoder
        path=s.model_root/"reranker"
        if not path.is_dir(): raise RuntimeError("Missing local reranker weights")
        self.model=CrossEncoder(str(path),device="cpu",local_files_only=True,trust_remote_code=False,max_length=256)
    def score(self,query,texts):
        return np.asarray(self.model.predict([(query,t) for t in texts],batch_size=8,show_progress_bar=False)).reshape(-1).tolist()
