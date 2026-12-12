"""POST /ingest — trigger document ingestion.

This endpoint starts a synchronous (blocking) ingest of a single PDF or
a batch directory.  For the Tailscale ~2-3 user scenario, synchronous
blocking is fine; for larger batches use the CLI scripts directly.

POST /ingest
    body: { "pdf_path": "...", "run_vlm": false, "dpi": 200 }

    OR for batch:
    body: { "invoice_dir": "...", "limit": 10, "run_vlm": false }

Response:
    { "ingested": N, "results": [...per-doc summary...] }
"""
from __future__ import annotations

from time import perf_counter
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


class IngestSingleRequest(BaseModel):
    pdf_path: str | None = Field(None, description="Absolute path to a PDF or image scan")
    file_path: str | None = Field(None, description="Alias for pdf_path; accepts PDF/JPEG/PNG/TIFF")
    run_vlm: bool = False
    dpi: int = Field(200, ge=72, le=600)


class IngestBatchRequest(BaseModel):
    invoice_dir: str | None = Field(None, description="Directory of PDF or image invoices to ingest")
    limit: int = Field(10, ge=1, le=500)
    run_vlm: bool = False
    dpi: int = Field(200, ge=72, le=600)


@router.post("/single", summary="Ingest a single PDF")
def ingest_single(body: IngestSingleRequest, request: Request) -> dict[str, Any]:
    source_path = body.file_path or body.pdf_path
    if not source_path:
        raise HTTPException(status_code=400, detail="Provide pdf_path or file_path")
    path = Path(source_path)
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"File not found: {path}")
    if path.suffix.lower() not in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        raise HTTPException(status_code=400, detail="Supported files: PDF, PNG, JPEG, TIFF, BMP")
    results = _run_ingest(
        [path], body.run_vlm, body.dpi,
        db_path=request.app.state.db_path,
        chroma_path=request.app.state.chroma_path,
        collection_name=request.app.state.collection_name,
        embedding_model=request.app.state.embedding_model,
        ocr_pipeline=request.app.state.ocr_pipeline,
    )
    return {"ingested": len(results), "results": results}


@router.post("/batch", summary="Ingest a batch of PDFs from a directory")
def ingest_batch(body: IngestBatchRequest, request: Request) -> dict[str, Any]:
    from invoice_rag.config import DEFAULT_INVOICE_DIR

    invoice_dir = Path(body.invoice_dir) if body.invoice_dir else DEFAULT_INVOICE_DIR
    if not invoice_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {invoice_dir}")
    supported = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    invoice_files = sorted(p for p in invoice_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)[: body.limit]
    if not invoice_files:
        raise HTTPException(status_code=400, detail="No supported invoice files found in directory")
    results = _run_ingest(
        invoice_files, body.run_vlm, body.dpi,
        db_path=request.app.state.db_path,
        chroma_path=request.app.state.chroma_path,
        collection_name=request.app.state.collection_name,
        embedding_model=request.app.state.embedding_model,
        ocr_pipeline=request.app.state.ocr_pipeline,
    )
    return {"ingested": len(results), "results": results}


def _run_ingest(
    pdf_files: list[Path],
    run_vlm: bool,
    dpi: int,
    db_path: Path | None = None,
    chroma_path: Path | None = None,
    collection_name: str | None = None,
    embedding_model: str | None = None,
    ocr_pipeline: Any | None = None,
) -> list[dict[str, Any]]:
    """Shared ingest logic used by both endpoints."""
    import shutil

    from invoice_rag.config import DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION, DEFAULT_WORK_DIR, PROJECT_ROOT, PipelineConfig
    from invoice_rag.db.models import get_connection
    from invoice_rag.db.store import upsert_full_document
    from invoice_rag.ingestion.chunk import build_chunks
    from invoice_rag.ingestion.extract import extract_invoice_record
    from invoice_rag.ingestion.ocr import OCRConfig, OCRPipeline
    from invoice_rag.ingestion.render import render_document_pages
    from invoice_rag.retrieval.index import index_chunks
    from invoice_rag.retrieval.multihop import clear_retriever_cache
    from invoice_rag.ingestion.vlm_repair import OllamaVLMRepair
    from invoice_rag.storage.json_store import persist_document_parse
    from invoice_rag.utils import stable_id

    work_dir = db_path.parent if db_path else DEFAULT_WORK_DIR
    config = PipelineConfig(work_dir=work_dir, render_dpi=dpi)
    config.rendered_dir.mkdir(parents=True, exist_ok=True)
    config.parsed_dir.mkdir(parents=True, exist_ok=True)

    ocr = ocr_pipeline or OCRPipeline(OCRConfig(
        low_confidence_threshold=config.ocr_low_confidence_threshold,
        use_surya=False,
        use_paddle=True,
        prefer_embedded_text=True,
    ))
    vlm = OllamaVLMRepair(config.vlm_primary_model, config.vlm_fallback_model) if run_vlm else None
    conn = get_connection(db_path or (DEFAULT_WORK_DIR / "invoices.db"))

    results = []
    for pdf_path in pdf_files:
        started = perf_counter()
        try:
            source = pdf_path.expanduser().resolve()
            document_id = stable_id(str(source), prefix="doc_")
            artifact_dir = PROJECT_ROOT / "data" / "ingested_docs"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            artifact_path = artifact_dir / f"{document_id}{pdf_path.suffix.lower()}"
            if not artifact_path.exists() or artifact_path.resolve() != source:
                shutil.copy2(source, artifact_path)
            stored_source = artifact_path.relative_to(PROJECT_ROOT).as_posix()

            rendered_pages = render_document_pages(pdf_path, config.rendered_dir, dpi=dpi)
            for page in rendered_pages:
                page.source_file = stored_source
            ocr_pages = [ocr.parse_page(page) for page in rendered_pages]
            if vlm:
                for page in ocr_pages:
                    if page.needs_vlm_repair:
                        repaired = vlm.repair_invoice_region(page.rendered_page.image_path, page.text)
                        if repaired.repaired_text:
                            page.text = f"{page.text}\n\n[VLM repair via {repaired.model}]\n{repaired.repaired_text}".strip()
                            page.repair_reasons.append(f"vlm_repair_applied:{repaired.model}")

            record = extract_invoice_record(document_id, stored_source, ocr_pages)
            chunks = build_chunks(record, ocr_pages)
            persist_document_parse(config.parsed_dir, record, ocr_pages, chunks)
            upsert_full_document(conn, record, ocr_pages, chunks)
            index_chunks(
                chunks,
                chroma_path=chroma_path or DEFAULT_CHROMA_PATH,
                collection_name=collection_name or DEFAULT_COLLECTION,
                model_name=embedding_model or PipelineConfig().embedding_model,
            )
            clear_retriever_cache()

            results.append({
                "document_id": record.document_id,
                "source_file": str(pdf_path),
                "pages": len(rendered_pages),
                "chunks": len(chunks),
                "parse_confidence": round(record.parse_confidence, 3),
                "field_confidence": record.field_confidence,
                "field_review": [
                    {
                        "field_name": name,
                        "confidence": field.confidence,
                        "calibrated_probability": None,
                        "needs_review": True,
                    }
                    for name, field in record.extracted_fields.items()
                ],
                "calibration_status": "review_all_fields_until_representative_calibration_is_available",
                "ingestion_latency_ms": round((perf_counter() - started) * 1000, 2),
                "is_invoice": record.is_invoice,
                "validation_warnings": record.validation_warnings,
                "status": "ok",
            })
        except Exception as exc:
            results.append({
                "source_file": str(pdf_path),
                "status": "error",
                "ingestion_latency_ms": round((perf_counter() - started) * 1000, 2),
                "error": str(exc),
            })

    conn.close()
    return results
