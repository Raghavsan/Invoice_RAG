"""Run the production page/OCR/extraction/chunk/index path on the 15-file eval set."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from invoice_rag.config import PROJECT_ROOT
from invoice_rag.db.models import get_connection
from invoice_rag.db.store import upsert_full_document
from invoice_rag.ingestion.chunk import build_chunks
from invoice_rag.ingestion.extract import extract_invoice_record
from invoice_rag.ingestion.ocr import OCRConfig, OCRPipeline
from invoice_rag.ingestion.render import render_pdf_pages

ROOT = PROJECT_ROOT
EVAL = ROOT / "data" / "invoice_rag_eval"
MODEL = ROOT / "models" / "all-MiniLM-L6-v2"
COLLECTION = "zalora_ocr_layout_v1"
GT_TO_PRED = {"vendor_name": "vendor_legal_entity", "total_amount_before_vat": "total_amount_before_vat_gst", "total_amount": "total_amount_after_vat_gst"}
NUMERIC_FIELDS = {"total_amount_before_vat_gst", "vat_gst", "total_amount_after_vat_gst", "wht", "net_amount_after_wht"}


def normalize(value: object, field_name: str) -> str:
    text = re.sub(r"<[^>]+>", "", str(value or "")).strip()
    if field_name in NUMERIC_FIELDS:
        try:
            from decimal import Decimal
            return str(Decimal(re.sub(r"[^0-9.-]", "", text)).normalize())
        except Exception:
            pass
    return "".join(re.findall(r"[\w]+", text.casefold()))


def expected_fields(pdf_path: Path) -> dict[str, str]:
    gt_path = EVAL / "ground_truth" / f"{pdf_path.stem}.json"
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    return {GT_TO_PRED.get(row["field"], row["field"]): str(row.get("value") or "") for row in data.get("metadata", [])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("auto", "paddle", "surya", "both"), default="auto")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--limit", type=int, default=15)
    args = parser.parse_args()

    engine = args.engine
    pipeline = OCRPipeline(OCRConfig(
        use_surya=engine in {"surya", "both"},
        use_paddle=engine in {"auto", "paddle", "both"},
        use_embedded_text=True,
        prefer_embedded_text=engine == "auto",
        paddle_lang="en",
    ))
    init_started = time.perf_counter()
    pipeline.initialize()
    model_init_ms = (time.perf_counter() - init_started) * 1000

    client = chromadb.PersistentClient(path=str(EVAL / "chroma_ocr"))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    embedder = SentenceTransformer(str(MODEL), local_files_only=True)
    conn = get_connection(EVAL / "invoice_ocr.sqlite")
    all_chunks = []
    docs_report = []
    calibration_records = []

    pdfs = sorted((EVAL / "documents").glob("*.pdf"))[:args.limit]
    if args.limit == 15 and len(pdfs) != 15:
        raise RuntimeError(f"Expected exactly 15 PDFs; found {len(pdfs)}")
    for pdf_path in pdfs:
        stages = {}
        started = time.perf_counter()
        rendered = render_pdf_pages(pdf_path, EVAL / "rendered_ocr", dpi=args.dpi)
        stages["render_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        pages = [pipeline.parse_page(page) for page in rendered]
        stages["ocr_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        record = extract_invoice_record(rendered[0].document_id, str(pdf_path), pages)
        stages["extraction_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        chunks = build_chunks(record, pages)
        stages["chunking_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        upsert_full_document(conn, record, pages, chunks)
        stages["sqlite_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        vectors = embedder.encode([chunk.content for chunk in chunks], batch_size=32, normalize_embeddings=True, show_progress_bar=False).tolist()
        collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=vectors,
            metadatas=[chunk.chroma_metadata() for chunk in chunks],
        )
        stages["chroma_ms"] = (time.perf_counter() - started) * 1000

        predicted = {name: field.value for name, field in record.extracted_fields.items()}
        expected = {name: value for name, value in expected_fields(pdf_path).items() if value.strip()}
        correct = sum(normalize(predicted.get(name, ""), name) == normalize(value, name) for name, value in expected.items())
        mean_ocr_confidence = sum(page.mean_confidence for page in pages) / max(len(pages), 1)
        field_rows = []
        for name, value in expected.items():
            prediction = predicted.get(name, "")
            field = record.extracted_fields.get(name)
            numeric_or_id = name in NUMERIC_FIELDS or name in {"invoice_number", "invoice_date", "vendor_vat_id", "customer_vat_id"}
            field_rows.append({
                "field_name": name,
                "expected_value": value,
                "prediction_value": prediction,
                "is_correct": int(normalize(prediction, name) == normalize(value, name)),
                "ocr_confidence": mean_ocr_confidence,
                "fuzzy_match_score": float(field.confidence) if field else 0.0,
                "regex_format_valid": float(bool(prediction.strip()) and (bool(re.search(r"\d", prediction)) if numeric_or_id else True)),
                "document_id": pdf_path.stem,
            })
        calibration_records.append({"document_id": pdf_path.stem, "source_file": pdf_path.name, "extraction_source": "embedded_text_with_paddle_fallback", "fields": field_rows})
        all_chunks.extend({"chunk_id": chunk.chunk_id, "document_id": pdf_path.stem, "content": chunk.content} for chunk in chunks)
        row = {
            "file": pdf_path.name,
            "document_id": pdf_path.stem,
            "pages": len(pages),
            "chunks": len(chunks),
            "ocr_spans": sum(len(page.spans) for page in pages),
            "has_embedded_text": any(page.embedded_text.strip() for page in rendered),
            "fields_exact": correct,
            "fields_labeled": len(expected),
            **{key: round(value, 2) for key, value in stages.items()},
        }
        docs_report.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    conn.close()
    result = {
        "engine": engine,
        "dpi": args.dpi,
        "model_initialization_ms": round(model_init_ms, 2),
        "documents": len(docs_report),
        "pages": sum(item["pages"] for item in docs_report),
        "chunks": sum(item["chunks"] for item in docs_report),
        "field_exact_accuracy": sum(item["fields_exact"] for item in docs_report) / max(sum(item["fields_labeled"] for item in docs_report), 1),
        "stages_ms": {key: round(sum(row[key] for row in docs_report), 2) for key in ("render_ms", "ocr_ms", "extraction_ms", "chunking_ms", "sqlite_ms", "chroma_ms")},
        "per_document": docs_report,
    }
    (EVAL / "ocr_ingestion_benchmark.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (EVAL / "ocr_retrieval_corpus.json").write_text(json.dumps(all_chunks, ensure_ascii=False), encoding="utf-8")
    (EVAL / "ocr_ground_truth.json").write_text(json.dumps(calibration_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_document"}, indent=2))
    print(f"Saved real OCR retrieval corpus ({len(all_chunks)} chunks) to {EVAL / 'ocr_retrieval_corpus.json'}")


if __name__ == "__main__":
    main()
