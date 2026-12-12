from __future__ import annotations

from invoice_rag.schemas import Chunk, InvoiceRecord, OCRPage, OCRSpan
from invoice_rag.utils import normalize_spaces, stable_id


def build_chunks(record: InvoiceRecord, pages: list[OCRPage]) -> list[Chunk]:
    chunks: list[Chunk] = []
    chunks.append(invoice_summary_chunk(record, pages))

    for page in pages:
        grouped_spans = group_spans_by_row(page.spans)
        for index, spans in enumerate(grouped_spans, start=1):
            content = normalize_spaces("\n".join(span.text for span in spans))
            if not content:
                continue
            ocr_conf = sum(span.confidence for span in spans) / max(len(spans), 1)
            chunk_id = stable_id(record.document_id, page.rendered_page.page_number, index, content[:200], prefix="chunk_")
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=record.document_id,
                    source_file=record.source_file,
                    page_number=page.rendered_page.page_number,
                    content=content,
                    content_type=guess_content_type(content),
                    spans=spans,
                    ocr_confidence=ocr_conf,
                    language_hints=page.language_hints,
                    metadata=page.rendered_page.geometry.as_dict()
                    | {
                        "repair_reasons": ",".join(page.repair_reasons),
                        "needs_vlm_repair": page.needs_vlm_repair,
                    },
                )
            )
    return chunks


def invoice_summary_chunk(record: InvoiceRecord, pages: list[OCRPage]) -> Chunk:
    fields = [
        f"Source file: {record.source_file}",
        f"Invoice number: {record.invoice_number}",
        f"Invoice date: {record.invoice_date}",
        f"Vendor: {record.vendor_name}",
        f"Customer: {record.customer_name}",
        f"PO number: {record.po_number}",
        f"Currency: {record.currency_normalized or record.currency_raw}",
        f"Tax: {record.tax}",
        f"Total: {record.total}",
        f"Validation warnings: {', '.join(record.validation_warnings)}",
    ]
    content = normalize_spaces("\n".join(field for field in fields if not field.endswith(": ")))
    conf = record.parse_confidence
    first_page = pages[0].rendered_page if pages else None
    metadata = first_page.geometry.as_dict() if first_page else {}
    metadata.update(
        {
            "invoice_number": record.invoice_number,
            "invoice_date": record.invoice_date,
            "vendor_name_normalized": record.vendor_name_normalized,
            "customer_name_normalized": record.customer_name_normalized,
            "currency_normalized": record.currency_normalized,
            "total": record.total if record.total is not None else "",
            "duplicate_fingerprint": record.duplicate_fingerprint,
        }
    )
    return Chunk(
        chunk_id=stable_id(record.document_id, "summary", prefix="chunk_"),
        document_id=record.document_id,
        source_file=record.source_file,
        page_number=1,
        content=content,
        content_type="field",
        spans=[],
        ocr_confidence=conf,
        language_hints=pages[0].language_hints if pages else ["unknown"],
        metadata=metadata,
    )


def group_spans_by_vertical_band(spans: list[OCRSpan], band_px: int = 180) -> list[list[OCRSpan]]:
    return group_spans_by_row(spans)


def group_spans_by_row(spans: list[OCRSpan]) -> list[list[OCRSpan]]:
    if not spans:
        return []
    heights = sorted(max(span.bbox_image_px.y1 - span.bbox_image_px.y0, 1.0) for span in spans)
    median_height = heights[len(heights) // 2]
    tolerance = max(0.5 * median_height, 1.0)
    ordered = sorted(spans, key=lambda span: (
        (span.bbox_image_px.y0 + span.bbox_image_px.y1) / 2,
        span.bbox_image_px.x0,
    ))
    rows: list[list[OCRSpan]] = []
    centers: list[float] = []
    for span in ordered:
        center = (span.bbox_image_px.y0 + span.bbox_image_px.y1) / 2
        if not rows or abs(center - centers[-1]) > tolerance:
            rows.append([span])
            centers.append(center)
        else:
            rows[-1].append(span)
            centers[-1] = sum(
                (item.bbox_image_px.y0 + item.bbox_image_px.y1) / 2
                for item in rows[-1]
            ) / len(rows[-1])
    return [sorted(row, key=lambda span: span.bbox_image_px.x0) for row in rows]


def guess_content_type(content: str) -> str:
    lower = content.lower()
    if any(term in lower for term in ("subtotal", "gst", "tax", "total", "balance due")):
        return "totals"
    if any(term in lower for term in ("qty", "quantity", "unit price", "amount", "description", "item")):
        return "table"
    if any(term in lower for term in ("invoice no", "invoice number", "customer", "vendor")):
        return "header"
    return "text"

