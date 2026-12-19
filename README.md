# Business Chameleon Agent 2025

**Offline-first agentic business intelligence and document processing.**
A local Phi-3 Mini 4K Instruct model selects typed, read-only business tools
through a bounded LangChain loop. Donut parses receipt images/PDF pages into
reviewable drafts, and Neo4j persists invoice, supplier, product, line item,
category and source-document relationships. Streamlit provides an integrated
analytics and document review workspace.

This project uses the name/year from the brief and contemporary dependency APIs.
It is a single-workspace research prototype, not an accounting system, production
fraud detector, multi-tenant SaaS or autonomous financial decision maker.

## What's advanced here

- **Model:** exact Microsoft Phi-3 Mini 4K Instruct Q4_K_M GGUF (3.8B parameter model),
  local llama.cpp endpoint, no external LLM service, constrained JSON generation.
- **OCR:** local Donut CORD-v2 image-to-structured receipt parsing; PDF page
  rasterization; manual review required for every invoice before ingestion.
- **Graph:** persistent Neo4j unique constraints, parameterized Cypher,
  atomic multi-node/relationship writes, source hashes and page provenance.
- **Analytics:** exact integer minor-unit math, currency isolation, supplier,
  category and overdue metrics, explicit as-of/date controls and screening flags.
- **Agent:** Finance, Procurement, Operations, Risk personas; typed LangChain
  StructuredTools, maximum steps, duplicate call checks, citation validation,
  tool execution evidence and downloadable trace.
- **Access:** generated owner/viewer passwords; viewer cannot ingest; optional
  public read-only synthetic demo. Personas are tool scopes, not access roles.
- **Dashboard:** KPI cards, charts, document/source preview, editable reviewed
  invoice fields, knowledge graph visualization, invoice register CSV export.
- **Evaluation:** 32 core tests, scripted multi-tool trace checks, six-case routing
  evaluator, real full-stack smoke and NVIDIA VRAM sampling scripts.

## System architecture

![Business Chameleon offline document and agent architecture](docs/03_Business_Chameleon_Architecture.png)

[Editable Draw.io architecture](docs/03_Business_Chameleon_Architecture.drawio) ·
[Detailed architecture notes](docs/ARCHITECTURE.md)

The ingestion pipeline turns documents into Donut receipt drafts, requires
human review and validates invoices before committing reviewed records to Neo4j.
The LangChain agent controller uses local Phi-3 Mini Q4 to choose validated,
read-only tools; deterministic analytics query graph-backed records and return
evidence to the bounded agent loop. Final responses are validated and shown with
tool traces in Streamlit.

The diagram depicts the full model stack; the fixture demo is separate. The
8 GB VRAM target is not a verified hardware result.

## Full model setup (recommended)

Prerequisites: Python 3.12, Docker Desktop/Engine with Compose v2, storage for
models/CPU Torch and container images. 16 GB system RAM recommended for the
combined local services (actual RAM depends on system/model allocation).

For NVIDIA GPU acceleration, install working NVIDIA drivers, NVIDIA container
support / Docker Desktop GPU support (Windows WSL2), and a recent Compose version
supporting `gpus: all`. Confirm `nvidia-smi` works. The CPU mode is a fallback.

### Step 1 — Extract and prepare secrets

Open the root project folder in VS Code terminal:
```bash
python tools/setup_env.py
```
This creates .env with strong distinct passwords. Do not upload it to GitHub.
OWNER_PASSWORD is for full edit/ingestion; VIEWER_PASSWORD for read-only use.

### Step 2 — Download the actual models (once, online)

```bash
python -m venv .venv
```
Activate:
- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

```bash
python -m pip install "huggingface-hub>=0.28,<1"
python tools/prepare_models.py
```

The script downloads precisely:
- https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf
  file `Phi-3-mini-4k-instruct-q4.gguf` (Q4_K_M, ~2.2 GiB/2.39 GB).
  It verifies SHA-256 against official file metadata.
- https://huggingface.co/naver-clova-ix/donut-base-finetuned-cord-v2
  into models/donut, with file integrity manifest recorded.

Full model weights are deliberately excluded from the small source ZIP. The
initial download/build requires network, but runtime uses local models. The
script permits explicit revisions; consult model cards and licenses. Ensure
models/Phi-3-mini-4k-instruct-q4.gguf and models/donut/config.json exist.
Do not substitute another checkpoint without noting the change.

### Step 3 — Start the actual GPU model stack

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
docker compose -f compose.yaml -f compose.gpu.yaml ps
docker compose -f compose.yaml -f compose.gpu.yaml logs -f phi
```

The main configuration is CPU by default; the GPU override uses the official
CUDA llama.cpp server image and requests all Phi layers offloaded with -ngl 99.
Donut always runs on **CPU**, not alongside Phi-3 in VRAM. Context is 4096,
parallel inference is 1, model output max 260 tokens and agent max 5 steps.
This is designed for an **8 GB VRAM target**, not a tested memory guarantee.

If the machine lacks NVIDIA GPU support, use the CPU stack:
```bash
docker compose up --build -d
```

Wait until logs show Phi model loaded and Neo4j healthy. Open
**http://127.0.0.1:8501**. Sign in using OWNER_PASSWORD from .env.
The viewer passphrase cannot add documents. A web server "healthy" status does
not by itself verify model inference; run the full smoke test.

### Step 4 — Demonstrate full processing

1. In Document intake select data/synthetic_receipt_01.pdf, page 1.
2. Extract with Donut (CORD receipt parser). Inspect its draft fields.
3. Enter confirmed invoice number, supplier, dates, INR, line details,
   tax and total using the source. Compare data/receipt_ground_truth.json.
   Explicitly review and commit. No unreviewed Donut output reaches graph.
4. Open graph tab to see Supplier -> Invoice -> SourceDocument and
   Invoice -> LineItem -> Product / Category relationships.
5. Choose Finance persona and ask "Show overview and overdue payables."
   Inspect actual tool calls and evidence IDs [E1], [E2], etc. Use the
   selected date scope; fixture invoices use 2025 dates.
6. Try Procurement, Operations and Risk personas. Export the analysis trace.
7. Log in as viewer to demonstrate read-only mode.

Run actual full-stack verification **inside the running app container**:
```bash
docker compose -f compose.yaml -f compose.gpu.yaml exec app python -m tools.full_smoke
docker compose -f compose.yaml -f compose.gpu.yaml exec app python -m tools.evaluate --full --output /tmp/full_evaluation.json
docker compose -f compose.yaml -f compose.gpu.yaml cp app:/tmp/full_evaluation.json reports/full_evaluation.local.json
```
For CPU setup use `docker compose exec app ...` with no GPU override.
Model failures/step limits are reported rather than silently replaced with demo
answers. The smoke test invokes Donut on a synthetic image; OCR output shape
is checked, not correctness. The evaluator measures expected tool routes, not
whether the model's prose accurately entails evidence.

### GPU memory measurement

Start a host terminal before model load (or capture loaded baseline), then run:
```bash
python tools/monitor_gpu.py --seconds 180
```
In another terminal run the full smoke test and exercise the dashboard. Report
GPU model/name, total memory, sampled peak, baseline and operation success.
If GPU OOM, lower -ngl in compose.gpu.yaml (some layers remain on CPU), or reduce
context e.g. -c 2048 and ensure prompts fit; reduce simultaneous workloads.
Report the actual observed VRAM and inference latency, not just GGUF file size.

## Quick demo (no big model downloads)

Useful for running the UI instantly. This mode does NOT use trained Phi-3,
Donut or Neo4j: rule-based tool routing, verified business calculations and
SQLite fixture persistence are explicit substitutes.

```bash
python tools/setup_env.py
python -m pip install -r requirements.txt -r requirements-core.txt
python tools/run_demo.py
```
Skip setup_env.py if .env exists. Open http://127.0.0.1:8501 and sign in.
10 fictional invoices are seeded once. Manual image/PDF preview and human entry
work in the owner dashboard, but no OCR is claimed.
Docker alternative:
```bash
docker compose -f compose.demo.yaml up --build -d
```

## Live link — full model vs Streamlit Community Cloud

**If the real model matters, run the full stack on your own NVIDIA machine and
tunnel ONLY the Streamlit port.** Do not expose Neo4j or llama.cpp endpoints.
Read docs/LIVE_DEPLOYMENT.md for a temporary authenticated-within-app demo
and a permanent access-controlled option. An internet-shareable URL necessarily
uses a network; local inference remains on your laptop. Never tunnel private
business invoices with only the lab's shared passphrase.

For a convenient free `.streamlit.app` portfolio link, deploy public_demo.py.
It is deliberately synthetic and read-only with no downloadable real models.
Do not describe the public fixture dashboard as genuine Phi-3 inference.

## Tests and evidence
```bash
python -m pip install -r requirements-core.txt
python -m unittest discover -v
python -m tools.demo_cli
python -m tools.evaluate --output reports/demo_evaluation.local.json
```
The executed results are in reports/VALIDATION.md. Docker, Streamlit rendering,
full neural dependencies, Neo4j, actual Phi-3/Donut inference and GPU measurement
were unavailable in the artifact environment, so these are explicitly unverified.
No claim of proven 8 GB VRAM or OCR/LLM accuracy is made.

## Folder structure
```text
Business-Chameleon-Agent-2025/
├── app.py / public_demo.py   Private Streamlit app / safe public fixture entry
├── chameleon/                Validated schemas, stores, analytics, agent, Donut
├── data/                     Synthetic receipt PDFs and human ground truth
├── models/                   Weight acquisition instructions (weights excluded)
├── tools/                    Setup, download, evaluation, smoke, GPU monitor
├── tests/                    32 automated core tests
├── docs/                     Architecture, deployment, evaluation and viva
├── reports/                  Actual core test/fixture evaluation evidence
├── Dockerfile                Demo and full build stages
├── compose.yaml              Full CPU setup
├── compose.gpu.yaml          NVIDIA Phi-3 acceleration
├── compose.demo.yaml         Lightweight setup
└── requirements*.txt         Public demo/core/full dependency ranges
```

## Data and security
Single workspace, trusted documents only. CORD-v2 specializes in receipts,
not universal business-document extraction; scanned multipage PDF pages are
reviewed individually. Supplier, number, dates and currency must be entered
manually even if OCR gives suggestions. Calculations are exact minor units,
non-forex, and payment status reflects reviewed snapshots (no bank integration).
Sources retain file hash/name/page, not the original document binaries; retain
originals separately. Neo4j graph/database and SQLite contain plaintext reviewed
records. Owner/viewer shared passwords are not enterprise identity or tenancy.
Local-only by default; no generated Cypher, arbitrary shell, internet search,
email, payment or other side-effecting agent tools. Do not rely on model
prose for facts or decisions without checking tool evidence.
