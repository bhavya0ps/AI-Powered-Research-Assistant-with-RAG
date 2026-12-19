import tempfile
import unittest
from pathlib import Path
from io import BytesIO
import numpy as np
from fastapi.testclient import TestClient
from rag.config import Settings
from rag.engine import Engine
from rag.api import create_app
from rag.ingest import make_chunks,WordSplitter,IngestError
from rag.models import HashEmbedder
from rag.generator import NO_ANSWER,validate_citations
from rag.store import Store

def settings(path=":memory:",seed=True):
    return Settings(profile="demo",vector_backend="numpy",generator="extractive",db_path=path,seed=seed)

def text_pdf():
    from pypdf import PdfWriter
    from pypdf.generic import DictionaryObject,NameObject,DecodedStreamObject
    w=PdfWriter()
    page=w.add_blank_page(width=300,height=300)
    font=DictionaryObject({NameObject("/Type"):NameObject("/Font"),NameObject("/Subtype"):NameObject("/Type1"),NameObject("/BaseFont"):NameObject("/Helvetica")})
    page[NameObject("/Resources")]=DictionaryObject({NameObject("/Font"):DictionaryObject({NameObject("/F1"):w._add_object(font)})})
    stream=DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 240 Td (The specimen identifier is AURORA-42.) Tj ET")
    page[NameObject("/Contents")]=w._add_object(stream)
    buf=BytesIO();w.write(buf);return buf.getvalue()

class EngineTests(unittest.TestCase):
    def setUp(self): self.e=Engine(settings())
    def tearDown(self): self.e.close()
    def test_seed(self):
        self.assertEqual(self.e.status()["documents"],7)
        self.assertEqual(self.e.status()["profile"],"demo")
    def test_all_search_modes(self):
        for method in ("bm25","dense","hybrid"):
            sources,timing=self.e.search("BM25 term frequency saturation",method=method)
            self.assertTrue(sources)
            self.assertEqual(sources[0]["filename"],"02_bm25.md")
            self.assertGreaterEqual(timing["retrieval_ms"],0)
    def test_cited_answer(self):
        result=self.e.ask("What is BM25 term frequency saturation?")
        self.assertEqual(result["status"],"answered")
        self.assertIn("[S1]",result["answer"])
        self.assertTrue(any(s["filename"]=="02_bm25.md" for s in result["sources"]))
        self.assertGreaterEqual(result["timing"]["total_ms"],result["timing"]["retrieval_ms"])
    def test_no_evidence(self):
        result=self.e.ask("zxqfrbnqqzz")
        self.assertEqual(result["answer"],NO_ANSWER)
        self.assertEqual(result["status"],"insufficient_evidence")
        self.assertEqual(result["sources"],[])
    def test_add_duplicate_delete(self):
        data=b"The project codename is ORCHID-617. The schedule is Monday."
        d=self.e.add_document("../memo.txt",data)
        self.assertEqual(d["filename"],"memo.txt")
        self.assertFalse(d["duplicate"])
        self.assertTrue(self.e.add_document("renamed.txt",data)["duplicate"])
        r=self.e.ask("ORCHID 617 project codename")
        self.assertIn("ORCHID-617",r["answer"])
        self.assertTrue(self.e.delete_document(d["id"]))
        self.assertFalse(self.e.delete_document(d["id"]))
        self.assertNotIn(d["id"],[s["doc_id"] for s in self.e.search("ORCHID 617")[0]])
    def test_pdf_page_provenance(self):
        d=self.e.add_document("specimen.pdf",text_pdf())
        matches=self.e.search("AURORA 42 specimen identifier")[0]
        first=next(x for x in matches if x["doc_id"]==d["id"])
        self.assertEqual(first["page"],1)
        self.assertIn("AURORA-42",first["text"])
    def test_invalid_file(self):
        for name,data in [("bad.exe",b"hi"),("bad.pdf",b"not pdf"),("empty.txt",b""),("binary.txt",b"\xff")]:
            with self.assertRaises(IngestError): self.e.add_document(name,data)
    def test_restart_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            path=str(Path(td)/"test.db")
            e=Engine(settings(path,False));d=e.add_document("note.txt",b"The record code is WIDGET-149.");e.close()
            e=Engine(settings(path,False))
            try:
                self.assertEqual(e.documents()[0]["id"],d["id"])
                self.assertIn("WIDGET-149",e.ask("WIDGET-149 record")["answer"])
            finally: e.close()
    def test_seed_deleted_stays_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            path=str(Path(td)/"test.db")
            e=Engine(settings(path))
            d=e.documents()[0];e.delete_document(d["id"]);e.close()
            e=Engine(settings(path))
            try: self.assertEqual(len(e.documents()),6)
            finally:e.close()
    def test_incompatible_embedding(self):
        with tempfile.TemporaryDirectory() as td:
            p=str(Path(td)/"test.sqlite3")
            a=Store(p,"one",512);a.close()
            with self.assertRaises(RuntimeError):Store(p,"two",512)
    def test_normalized_embeddings(self):
        v=HashEmbedder().encode(["research retrieval",""])
        self.assertAlmostEqual(np.linalg.norm(v[0]),1.0,places=5)
        self.assertEqual(np.linalg.norm(v[1]),0)
    def test_citation_validation(self):
        sources=[{"label":"S1"}]
        self.assertEqual(validate_citations("unsupported [S9]",sources)[1],"unverified_citations")
        self.assertEqual(validate_citations("uncited",sources)[0],NO_ANSWER)
        self.assertEqual(validate_citations("supported [S1]",sources)[1],"answered")
    def test_empty_corpus(self):
        e=Engine(settings(seed=False))
        try:self.assertEqual(e.ask("hello")["status"],"insufficient_evidence")
        finally:e.close()
    def test_full_config_cannot_use_numpy(self):
        s=settings();s.profile="full"
        with self.assertRaises(ValueError):s.validate()

class APITests(unittest.TestCase):
    def setUp(self):
        self.c=TestClient(create_app(settings()));self.c.__enter__()
    def tearDown(self):self.c.__exit__(None,None,None)
    def test_dashboard(self):
        r=self.c.get("/")
        self.assertIn("Ask your documents",r.text)
        self.assertIn("script-src 'self'",r.headers["Content-Security-Policy"])
        self.assertEqual(self.c.get("/static/app.js").status_code,200)
    def test_health_docs(self):
        self.assertEqual(self.c.get("/health").json()["documents"],7)
        self.assertEqual(len(self.c.get("/v1/documents").json()["documents"]),7)
    def test_ask_and_search(self):
        r=self.c.post("/v1/ask",json={"question":"How does reciprocal rank fusion work?"})
        self.assertEqual(r.status_code,200)
        self.assertIn("reciprocal rank fusion",r.json()["answer"].lower())
        s=self.c.post("/v1/search",json={"question":"cosine similarity","method":"dense"})
        self.assertEqual(s.status_code,200);self.assertTrue(s.json()["sources"])
    def test_upload_and_delete(self):
        r=self.c.post("/v1/documents",files={"file":("memo.txt",b"Test unique keyword VIOLET-123","text/plain")})
        self.assertEqual(r.status_code,200)
        d=r.json()["id"]
        self.assertEqual(self.c.delete("/v1/documents/"+d).status_code,200)
        self.assertEqual(self.c.delete("/v1/documents/"+d).status_code,404)
    def test_bad_upload(self):
        self.assertEqual(self.c.post("/v1/documents",files={"file":("bad.exe",b"bad")}).status_code,422)
    def test_body_limit(self):
        self.assertEqual(self.c.post("/v1/ask",content=b"x"*(9*1024*1024)).status_code,413)
    def test_validation(self):
        for q in ("", "   ","x"*1001):
            self.assertEqual(self.c.post("/v1/ask",json={"question":q}).status_code,422)
        self.assertEqual(self.c.post("/v1/ask",json={"question":"a","top_k":10}).status_code,422)
        self.assertEqual(self.c.post("/v1/search",json={"question":"x","method":"unknown"}).status_code,422)
    def test_cross_origin_rejected(self):
        self.assertEqual(self.c.post("/v1/ask",json={"question":"test"},headers={"Origin":"https://untrusted.example"}).status_code,403)
    def test_host_rejected(self):
        self.assertEqual(self.c.get("/health",headers={"Host":"untrusted.example"}).status_code,400)

if __name__=="__main__":unittest.main()
