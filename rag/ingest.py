"""Local PDF, TXT and Markdown text extraction, per-page chunking."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import unicodedata

@dataclass(frozen=True)
class Chunk:
    id:str
    doc_id:str
    filename:str
    page:int|None
    ordinal:int
    text:str

class IngestError(ValueError): pass

def safe_name(name):
    n=Path((name or "").replace("\\","/")).name
    n="".join(c for c in n if unicodedata.category(c)[0]!="C").strip()
    if not n or len(n)>180 or Path(n).suffix.lower() not in (".pdf",".md",".txt"):
        raise IngestError("Upload a PDF, TXT or Markdown file (filename <= 180 characters)")
    return n

def extract(name,data,s):
    if not data or len(data)>s.max_upload: raise IngestError("File empty or exceeds upload limit")
    ext=Path(name).suffix.lower()
    pages=[]
    if ext==".pdf":
        if not data.startswith(b"%PDF"): raise IngestError("Invalid PDF header")
        from pypdf import PdfReader
        try:
            reader=PdfReader(BytesIO(data),strict=False)
            if reader.is_encrypted: raise IngestError("Encrypted PDFs are not supported")
            if len(reader.pages)>s.max_pages: raise IngestError("PDF exceeds page limit")
            pages=[(i+1,p.extract_text() or "") for i,p in enumerate(reader.pages)]
        except IngestError: raise
        except Exception as exc: raise IngestError("Could not extract PDF text") from exc
    else:
        try: pages=[(None,data.decode("utf-8-sig"))]
        except UnicodeError: raise IngestError("Text files must be UTF-8")
    if sum(len(t) for _,t in pages)>s.max_chars: raise IngestError("Extracted text exceeds character limit")
    clean=[(p,re.sub(r"\s+"," ",t).strip()) for p,t in pages]
    if not any(t for _,t in clean): raise IngestError("No extractable text; scanned PDFs require OCR outside this app")
    return clean

class WordSplitter:
    """Small dependency-free demo splitter, not token-aware LlamaIndex."""
    def split(self,text):
        words=text.split()
        return [" ".join(words[i:i+160]) for i in range(0,len(words),130) if i==0 or len(words)-i>30]

class LlamaSplitter:
    def __init__(self,model_root):
        # The tokenizer is pre-downloaded explicitly; no tokenizer downloads at runtime.
        from transformers import AutoTokenizer
        from llama_index.core.node_parser import SentenceSplitter
        tokenizer=AutoTokenizer.from_pretrained(str(model_root/"embedding"),local_files_only=True,trust_remote_code=False)
        self.splitter=SentenceSplitter(
            chunk_size=220,chunk_overlap=35,
            tokenizer=lambda text:tokenizer.encode(text,add_special_tokens=False),
            # Avoid the default NLTK sentence tokenizer requiring downloaded assets.
            chunking_tokenizer_fn=lambda text:re.findall(r".+?(?:[.!?](?:\s+|$)|$)",text,flags=re.S))
    def split(self,text):
        return self.splitter.split_text(text)

def make_chunks(name,data,settings,splitter):
    name=safe_name(name)
    doc_id=sha256(data).hexdigest()
    chunks=[]
    for page,text in extract(name,data,settings):
        if not text: continue
        for part in splitter.split(text):
            part=part.strip()
            if not part: continue
            n=len(chunks)
            chunks.append(Chunk(f"{doc_id}:{n}",doc_id,name,page,n,part))
    if not chunks: raise IngestError("No indexable chunks")
    if len(chunks)>settings.max_chunks: raise IngestError("Document exceeds chunk limit")
    return doc_id,name,chunks
