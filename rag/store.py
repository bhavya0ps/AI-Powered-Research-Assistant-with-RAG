"""SQLite is the source of truth for chunks + float32 embeddings; indexes rebuild locally."""
import sqlite3
from pathlib import Path
import threading
import numpy as np
from .ingest import Chunk

class Store:
    def __init__(self,path,signature,dimension):
        if path!=":memory:": Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path,check_same_thread=False)
        self.db.row_factory=sqlite3.Row
        self.lock=threading.RLock()
        self.dimension=dimension
        self.db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS metadata(k TEXT PRIMARY KEY,v TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,filename TEXT NOT NULL,bytes INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY,doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
          page INTEGER,ordinal INTEGER NOT NULL,text TEXT NOT NULL,vec BLOB NOT NULL);
        """)
        existing=self.db.execute("SELECT v FROM metadata WHERE k='embedding_signature'").fetchone()
        if existing and existing[0]!=signature:
            self.db.close()
            raise RuntimeError("Stored embeddings are incompatible; use a new DB_PATH and re-ingest")
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('embedding_signature',?)",(signature,))
        self.db.commit()

    def contains(self,id):
        with self.lock: return bool(self.db.execute("SELECT 1 FROM documents WHERE id=?",(id,)).fetchone())
    def seeded(self):
        with self.lock: return bool(self.db.execute("SELECT 1 FROM metadata WHERE k='seeded'").fetchone())
    def mark_seeded(self):
        with self.lock,self.db: self.db.execute("INSERT OR REPLACE INTO metadata VALUES ('seeded','yes')")
    def list(self):
        with self.lock:
            rows=self.db.execute("SELECT d.id,d.filename,d.bytes,COUNT(c.id) AS chunks FROM documents d LEFT JOIN chunks c ON d.id=c.doc_id GROUP BY d.id ORDER BY d.filename,d.id").fetchall()
            return [dict(r) for r in rows]
    def snapshot(self):
        with self.lock:
            rows=self.db.execute("SELECT c.*,d.filename FROM chunks c JOIN documents d ON d.id=c.doc_id ORDER BY c.doc_id,c.ordinal").fetchall()
        chunks=[Chunk(r["id"],r["doc_id"],r["filename"],r["page"],r["ordinal"],r["text"]) for r in rows]
        vectors=np.stack([np.frombuffer(r["vec"],dtype="<f4") for r in rows]) if rows else np.empty((0,self.dimension),dtype=np.float32)
        if vectors.shape!=(len(chunks),self.dimension) or not np.isfinite(vectors).all():
            raise RuntimeError("Incompatible or corrupt embedding data")
        return chunks,np.ascontiguousarray(vectors,dtype=np.float32)
    def add(self,doc_id,filename,size,chunks,vectors):
        if vectors.shape!=(len(chunks),self.dimension) or not np.isfinite(vectors).all():
            raise RuntimeError("Invalid embeddings")
        with self.lock,self.db:
            self.db.execute("INSERT INTO documents VALUES (?,?,?)",(doc_id,filename,size))
            self.db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)",
              [(c.id,c.doc_id,c.page,c.ordinal,c.text,np.asarray(v,dtype="<f4").tobytes()) for c,v in zip(chunks,vectors)])
    def delete(self,id):
        with self.lock,self.db:
            return self.db.execute("DELETE FROM documents WHERE id=?",(id,)).rowcount>0
    def close(self):
        with self.lock: self.db.close()
