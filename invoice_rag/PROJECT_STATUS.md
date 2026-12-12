# Invoice RAG prototype: evidence-based status

## Requirement assessment

1. **Python RAG + FastAPI, structured invoice fields and line items across scan formats: partial.** The project has a FastAPI API, SQLite invoice/field/line-item tables, OCR/PDF rendering, Chroma indexing, and now accepts PDF, PNG, JPEG, TIFF, and BMP inputs through the ingest API. Raster images can be displayed in the document viewer. This is a prototype, not a demonstrated scalable service: ingestion is synchronous, batching is local-directory based, and there is no queue, concurrency/load test, or multi-format accuracy evaluation. Line items are represented and can be populated by extraction, but the fallback is heuristic and should not be treated as reliable table extraction.

2. **Fuzzy matching and coordinate highlights: implementation exists; 100% precision is not supported.** Field-to-OCR-span matching now prefers contiguous spatially adjacent spans and assigns a match-derived confidence; fields without adequate provenance are left without a bbox rather than receiving a misleading whole-page location. Existing evaluation evidence is from a *separate fine-tuned extraction run*, not this matcher: 147 field records across 40 matched documents had 96.6% exact value accuracy (142/147), 99.32% page accuracy (146/147), and only 21.09% with bbox IoU >= 0.50 (31/147); mean bbox IoU was 0.2085. Therefore the honest replacement for the 100% highlight claim is: **not measured for this matcher; the adjacent benchmark achieved 21.1% bbox IoU@0.50**, not 100%. These values must not be presented as current-project performance.

3. **Confidence scoring and hybrid search: implemented as a prototype; business claims remain unverified.** The isolated 15-invoice OCR sample has 229 labeled fields and 22 exact matches. Five-fold invoice-grouped out-of-fold logistic calibration changed ECE 0.439 to 0.110 and Brier 0.278 to 0.100; at probability >=0.85, precision is 52.8% at 15.7% coverage. This sample is too small and weak for production confidence, so the API continues to require review for all fields. On 30 curated queries over 6,565 real OCR row chunks, BM25 achieved Recall@5 0.783 / MRR@5 0.723 (p50/p95 15.92/23.26ms), dense 0.654/0.489 (4.75/5.13ms), RRF 0.742/0.569 (20.62/28.29ms), and RRF plus cross-encoder 0.746/0.637 (37.20/62.90ms). Timings are warm, in-process, and exclude HTTP/FastAPI overhead. The SQL intent classifier routed 10/10 structured probes correctly, but SQL answers were not scored. No controlled evidence supports a 15% ingestion-error reduction.

## Changes in this prototype pass

- API ingestion accepts raster scans as well as PDFs, indexes newly ingested chunks in Chroma, and returns per-document ingestion time.
- The file endpoint serves the source media type and the viewer can render single-page raster scans.
- Dense and BM25 retrieval share a cached lexical postings index instead of rescanning every stored document for each BM25 query.
- Extracted field confidence is persisted; coordinate provenance uses contiguous spatial OCR spans and declines weak matches.
- Warm retrieval benchmark command: `PYTHONPATH=all_files .venv2/bin/python all_files/scripts/benchmark_invoice_retrieval.py`.
- Copied a separate 15-PDF ZALORA evaluation sample, locally cached MiniLM + cross-encoder weights, and added retrieval ablation and grouped calibration scripts under `all_files/scripts/`.
- Replaced the quadratic-ish fuzzy substring loop with RapidFuzz partial matching; this was found while the first calibration-data build was taking impractically long.
- Ingest/document responses expose `needs_review: true` and a null calibrated probability until a representative field-calibration set is available.

## Pilot measurements (15-document ZALORA subset)

The latest benchmark now uses 6,565 real OCR/layout row chunks from 15 invoices; detailed results and limitations are in `data/invoice_rag_eval/README.md`. PaddleOCR is initialized once in FastAPI lifespan and embedded PDF text bypasses image OCR. This reduces redundant work but does not make scan OCR fast: 15-document ingest took 402.3s total OCR time across 200 pages, dominated by 5 image-only invoices. Artifact copies are saved under `data/ingested_docs/` and SQLite stores relative paths so `/documents/{id}/file` can serve files independent of the source location. Layout chunking groups spans into horizontal rows before indexing.

The OCR-derived calibration sample is 229 fields (22 correct, 207 incorrect). Grouped out-of-fold logistic calibration changed ECE 0.439 to 0.110 and Brier 0.278 to 0.100. At >=0.85 probability, precision was 52.8% at 15.7% coverage. Diagnostic only; the API deliberately does not load the model and flags all fields for review.

## Remaining evidence needed before making performance claims

- Run a labeled field/value and bbox benchmark against this exact ingestion/matching pipeline, with per-field results and a stated IoU threshold.
- Compare ingestion errors against a baseline on the same labeled documents before claiming a percentage reduction; define “error” first.
- Run latency measurements on the target machine at representative collection sizes, warm and cold, with reranker on/off and API overhead separated.
- Replace heuristic line-item fallback with validated table/row extraction before claiming robust tabular parsing.
