"""Local single-user FastAPI application factory."""
from contextlib import asynccontextmanager
import re
from fastapi import FastAPI,File,UploadFile,HTTPException,Request
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel,Field,ConfigDict
from starlette.concurrency import run_in_threadpool
from .config import Settings,ROOT
from .engine import Engine
from .ingest import IngestError

class Question(BaseModel):
    model_config=ConfigDict(extra="forbid")
    question:str=Field(min_length=1,max_length=1000)
    top_k:int|None=Field(default=None,ge=1,le=10)
class Search(Question):
    method:str=Field(default="hybrid",pattern="^(hybrid|bm25|dense)$")

class MaxBody:
    def __init__(self,app,limit): self.app=app;self.limit=limit
    async def __call__(self,scope,receive,send):
        if scope["type"]!="http" or scope["method"] not in ("POST","PUT","PATCH"):
            return await self.app(scope,receive,send)
        # Limit streamed bytes before multipart parser runs.
        data=bytearray()
        while True:
            message=await receive()
            if message["type"]=="http.disconnect": return
            if message["type"]!="http.request": continue
            data.extend(message.get("body",b""))
            if len(data)>self.limit:
                return await JSONResponse({"detail":"Request exceeds size limit"},status_code=413)(scope,receive,send)
            if not message.get("more_body",False): break
        sent=False
        async def replay():
            nonlocal sent
            if sent: return await receive()
            sent=True
            return {"type":"http.request","body":bytes(data),"more_body":False}
        await self.app(scope,replay,send)

def create_app(settings=None):
    s=(settings or Settings()).validate()
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine=Engine(s)
        try: yield
        finally: app.state.engine.close()

    app=FastAPI(title="AI Research Assistant with RAG",version="1.0.0",lifespan=lifespan)
    from starlette.middleware.trustedhost import TrustedHostMiddleware
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","[::1]","testserver"])
    app.add_middleware(MaxBody,limit=s.max_upload+65536)
    @app.exception_handler(RequestValidationError)
    async def validation(request,exc):
        return JSONResponse({"detail":"Invalid request fields"},status_code=422)
    @app.middleware("http")
    async def headers(request,call_next):
        # Single-user local-only app. Browser origin check blocks cross-site mutations.
        origin=request.headers.get("origin")
        if request.method in ("POST","DELETE","PUT","PATCH") and origin and origin not in ("http://localhost:8000","http://127.0.0.1:8000","http://[::1]:8000"):
            return JSONResponse({"detail":"Cross-origin mutation rejected"},status_code=403)
        response=await call_next(request)
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Cache-Control"]="no-store"
        response.headers["X-Frame-Options"]="DENY"
        if request.url.path=="/" or request.url.path.startswith("/static/"):
            response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return response
    @app.get("/",include_in_schema=False)
    def root(): return FileResponse(ROOT/"web/index.html")
    app.mount("/static",StaticFiles(directory=ROOT/"web"),name="static")
    @app.get("/health")
    def health(): return app.state.engine.status()
    @app.get("/v1/documents")
    def docs(): return {"documents":app.state.engine.documents()}
    @app.post("/v1/documents")
    async def upload(file:UploadFile=File(...)):
        try:
            data=await file.read(s.max_upload+1)
            if len(data)>s.max_upload: raise HTTPException(413,"File exceeds upload limit")
            return await run_in_threadpool(app.state.engine.add_document,file.filename,data)
        except IngestError as exc: raise HTTPException(422,str(exc))
        finally: await file.close()
    @app.delete("/v1/documents/{doc_id}")
    def delete(doc_id:str):
        if not re.fullmatch("[a-f0-9]{64}",doc_id): raise HTTPException(422,"Invalid document ID")
        if not app.state.engine.delete_document(doc_id): raise HTTPException(404,"Document not found")
        return {"deleted":True,"id":doc_id}
    @app.post("/v1/search")
    def search(body:Search):
        q=body.question.strip()
        if not q or (body.top_k and body.top_k>s.candidates): raise HTTPException(422,"Invalid question or top_k")
        sources,timing=app.state.engine.search(q,body.top_k,body.method)
        return {"sources":sources,"method":body.method,"timing":timing}
    @app.post("/v1/ask")
    def ask(body:Question):
        q=body.question.strip()
        if not q or (body.top_k and body.top_k>s.candidates): raise HTTPException(422,"Invalid question or top_k")
        try: return app.state.engine.ask(q,body.top_k)
        except (RuntimeError,ValueError,KeyError,TypeError,IndexError):
            raise HTTPException(503,"Local model or retrieval backend unavailable")
        except Exception as exc:
            # HTTPX errors, including an unavailable model server, are not client details.
            import httpx
            if isinstance(exc,httpx.HTTPError): raise HTTPException(503,"Local model server unavailable")
            raise
    return app
