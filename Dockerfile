FROM python:3.12-slim AS demo
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements-core.txt requirements-full.txt ./
RUN pip install -r requirements-core.txt
COPY rag rag
COPY corpus corpus
COPY web web
RUN groupadd -r research && useradd -r -m -g research research && mkdir -p /app/runtime && chown research:research /app/runtime
USER research
EXPOSE 8000
CMD ["uvicorn","rag.api:create_app","--factory","--host","0.0.0.0","--port","8000","--workers","1","--no-access-log","--no-proxy-headers"]

FROM demo AS full
USER root
# Explicit CPU torch; first build requires network access.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements-full.txt
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false ANONYMIZED_TELEMETRY=false
USER research
