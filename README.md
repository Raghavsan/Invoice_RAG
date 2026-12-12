# Layout-Aware Multilingual Invoice RAG & Document AI Engine

A hybrid document ingestion, structured extraction, and Retrieval-Augmented Generation (RAG) engine built for multi-format and multilingual invoices. The pipeline routes digital PDFs through native text extraction while selectively applying OCR to scanned or image-only pages, preserves table structure via layout-aware row chunking, and pairs hybrid retrieval with calibrated field-level confidence gating.

---

## Key Features

- **Adaptive Ingestion Routing:** Separates digital PDFs (`PyMuPDF`) from scanned/image-only documents (`PaddleOCR`), avoiding redundant OCR overhead on native digital pages while normalizing multi-currency and multilingual fields.
- **Layout-Aware Chunking & Provenance:** Groups extracted tokens into horizontal row chunks (`invoice_rag/ingestion/chunk.py`) to preserve line-item integrity and supports fuzzy coordinate-level provenance matching back to source pages.
- **Hybrid & Multi-Hop Retrieval:** Combines SQL structured querying (`sql_retriever.py`), sparse keyword retrieval (BM25), dense vector search (`SentenceTransformers` + `ChromaDB`), Reciprocal Rank Fusion (RRF), and multi-hop query decomposition (`multihop.py`).
- **Calibrated Confidence & Human-in-the-Loop Gating:** Fits out-of-fold logistic confidence calibration (`scripts/calibrate.py`) across extracted fields and routes low-confidence scan extractions to human review thresholds rather than auto-accepting noisy parses.
- **Full-Stack API & Interactive Viewer:** Ships with a modular `FastAPI` backend (`/ingest`, `/search`, `/documents`, `/chunks`, `/health`) and a static web interface (`invoice_rag/api/static/index.html`) for document inspection and search.

---

## Benchmarks & Evaluation

Evaluated across a **200-page invoice corpus (6,565 indexed chunks)** and **229 extracted structured fields**:

| Metric / Component | Benchmark Result | Notes |
| :--- | :--- | :--- |
| **Retrieval Recall@5** | **0.783** | Sparse BM25 baseline across 6,565 row-grouped chunks |
| **Retrieval MRR@5** | **0.723** | Benchmarked against dense, RRF, and reranked variants |
| **Warm Query Latency (p95)** | **< 65 ms** | End-to-end retrieval latency on indexed corpus |
| **Expected Calibration Error (ECE)** | **0.439 $\rightarrow$ 0.110** | Out-of-fold logistic calibration across 229 fields |
| **Brier Score** | **0.278 $\rightarrow$ 0.100** | Enables reliable auto-accept vs. review gating |

---

## Repository Structure

```text
├── invoice_rag/
│   ├── api/                    # FastAPI app, REST routes, and static web viewer
│   │   ├── routes/             # chunks, documents, health, ingest, search endpoints
│   │   └── static/index.html   # Interactive frontend UI
│   ├── db/                     # SQLite schema models and persistence layer
│   ├── ingestion/              # Native PDF extraction, PaddleOCR, preprocessing, row chunking, VLM repair
│   ├── retrieval/              # Hybrid search, vector index, SQL retriever, multi-hop, confidence scoring
│   ├── storage/                # JSON artifact storage and duplicate document detection
│   ├── config.py               # Pipeline configuration and thresholds
│   ├── currency.py             # Currency normalization utilities
│   ├── language.py             # Multilingual detection and handling
│   └── schemas.py              # Pydantic data models
├── scripts/                    # CLI utilities for ingestion, indexing, calibration, and benchmarking
├── tests/                      # Core unit and integration tests
├── requirements-invoice-rag.txt
└── start_api.sh                # API server launch script
