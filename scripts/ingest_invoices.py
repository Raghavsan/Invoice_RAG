from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invoice_rag.config import DEFAULT_INVOICE_DIR, DEFAULT_WORK_DIR, PipelineConfig
from invoice_rag.db.models import get_connection
from invoice_rag.db.store import upsert_full_document
from invoice_rag.ingestion.chunk import build_chunks
from invoice_rag.ingestion.extract import extract_invoice_record
from invoice_rag.ingestion.ocr import OCRConfig, OCRPipeline
from invoice_rag.ingestion.render import render_pdf_pages
from invoice_rag.ingestion.vlm_repair import OllamaVLMRepair
from invoice_rag.storage.json_store import persist_document_parse


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Reverie invoice PDFs into parsed JSON artifacts and SQLite.")
    parser.add_argument("--invoice-dir", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--run-vlm", action="store_true", help="Call local Ollama VLM for triggered repair pages.")
    args = parser.parse_args()

    config = PipelineConfig(
        invoice_dir=args.invoice_dir or DEFAULT_INVOICE_DIR,
        work_dir=args.work_dir or DEFAULT_WORK_DIR,
        render_dpi=args.dpi,
    )
    config.rendered_dir.mkdir(parents=True, exist_ok=True)
    config.parsed_dir.mkdir(parents=True, exist_ok=True)
    db_path = config.work_dir / "invoices.db"

    files = sorted(list(config.invoice_dir.glob("*.pdf")) + list(config.invoice_dir.glob("*.PDF")))[: args.limit]
    ocr = OCRPipeline(OCRConfig(low_confidence_threshold=config.ocr_low_confidence_threshold))
    vlm = OllamaVLMRepair(config.vlm_primary_model, config.vlm_fallback_model) if args.run_vlm else None
    conn = get_connection(db_path)

    if not vlm:
        print("VLM repair is disabled (run with --run-vlm to enable it for low-confidence or handwritten pages).")
    else:
        print(f"VLM repair enabled using primary model: {config.vlm_primary_model}")

    for pdf_path in files:
        print(f"ingesting {pdf_path.name}")
        try:
            rendered_pages = render_pdf_pages(pdf_path, config.rendered_dir, dpi=config.render_dpi)
            from invoice_rag.utils import read_json
            doc_id = rendered_pages[0].document_id
            json_path = config.parsed_dir / doc_id / "invoice_record.json"
            if json_path.exists():
                data = read_json(json_path, {})
                if data.get("vendor_address") or data.get("vendor_bank_account_number") or data.get("vendor_vat_id"):
                    print(f"  [SKIPPED] {pdf_path.name} (already fully parsed by VLM)")
                    continue
            ocr_pages = [ocr.parse_page(page) for page in rendered_pages]
            if vlm:
                for page in ocr_pages:
                    if page.needs_vlm_repair:
                        reasons = ", ".join(page.repair_reasons)
                        print(f"  [VLM] Triggered repair on page {page.rendered_page.page_number} (Reasons: {reasons})")
                        repaired = vlm.repair_invoice_region(page.rendered_page.image_path, page.text)
                        if repaired.repaired_text:
                            page.text = f"{page.text}\n\n[VLM repair via {repaired.model}]\n{repaired.repaired_text}".strip()
                            page.repair_reasons.append(f"vlm_repair_applied:{repaired.model}")
                            print(f"  [VLM] Successfully applied repair via model {repaired.model}")
                        else:
                            print(f"  [VLM] Warning: VLM returned empty repair text. Error: {repaired.error}")
            record = extract_invoice_record(rendered_pages[0].document_id, str(pdf_path), ocr_pages, vlm_client=vlm)
            chunks = build_chunks(record, ocr_pages)
            # Persist JSON artifacts (original format preserved)
            out = persist_document_parse(config.parsed_dir, record, ocr_pages, chunks)
            # NEW: also write to SQLite structured store for multi-hop queries
            upsert_full_document(conn, record, ocr_pages, chunks)
            print(
                f"  pages={len(rendered_pages)} chunks={len(chunks)} "
                f"confidence={record.parse_confidence:.3f} "
                f"warnings={len(record.validation_warnings)} out={out}"
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")

    conn.close()
    print(f"\nDone. SQLite: {db_path}")


if __name__ == "__main__":
    main()
