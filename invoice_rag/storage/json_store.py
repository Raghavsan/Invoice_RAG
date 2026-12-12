from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from invoice_rag.schemas import Chunk, InvoiceRecord, OCRPage
from invoice_rag.utils import write_json


def persist_document_parse(output_dir: Path, record: InvoiceRecord, pages: list[OCRPage], chunks: list[Chunk]) -> Path:
    doc_dir = output_dir / record.document_id
    doc_dir.mkdir(parents=True, exist_ok=True)
    write_json(doc_dir / "invoice_record.json", asdict(record))
    write_json(
        doc_dir / "ocr_pages.json",
        [
            {
                "rendered_page": {
                    "document_id": page.rendered_page.document_id,
                    "source_file": page.rendered_page.source_file,
                    "page_number": page.rendered_page.page_number,
                    "image_path": page.rendered_page.image_path,
                    "geometry": page.rendered_page.geometry.as_dict(),
                    "embedded_text_chars": len(page.rendered_page.embedded_text),
                },
                "text": page.text,
                "language_hints": page.language_hints,
                "mean_confidence": page.mean_confidence,
                "needs_vlm_repair": page.needs_vlm_repair,
                "repair_reasons": page.repair_reasons,
                "spans": [span.as_dict() for span in page.spans],
            }
            for page in pages
        ],
    )
    write_json(
        doc_dir / "chunks.json",
        [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "content_type": chunk.content_type,
                "ocr_confidence": chunk.ocr_confidence,
                "language_hints": chunk.language_hints,
                "metadata": chunk.metadata,
                "spans": [span.as_dict() for span in chunk.spans],
            }
            for chunk in chunks
        ],
    )
    return doc_dir

