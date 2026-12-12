"""Insert / upsert helpers for the SQLite structured store.

All functions accept a live sqlite3.Connection so callers control
transaction boundaries (e.g. wrapping a whole document ingest in one
BEGIN / COMMIT for performance).
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from typing import Any

from invoice_rag.schemas import Chunk, InvoiceRecord, OCRPage


# ─────────────────────────────────────────────────────────────────────────────
# Invoice record
# ─────────────────────────────────────────────────────────────────────────────

def upsert_invoice(conn: sqlite3.Connection, record: InvoiceRecord, page_count: int = 0) -> None:
    """Insert or replace an invoice row. Duplicate fingerprints are kept."""
    conn.execute(
        """
        INSERT OR REPLACE INTO invoices (
            document_id, source_file, is_invoice,
            invoice_number, invoice_date, due_date,
            vendor_name, vendor_name_normalized,
            customer_name, customer_name_normalized,
            currency_raw, currency_normalized,
            subtotal, tax, total,
            payment_terms, po_number,
            vendor_address, vendor_vat_id,
            customer_address, customer_vat_id,
            wht, net_amount_after_wht,
            vendor_bank_name, vendor_bank_account_name,
            vendor_bank_account_number, vendor_bank_swift,
            parse_confidence, duplicate_fingerprint, duplicate_of,
            validation_warnings, field_confidence, page_count
        ) VALUES (
            :document_id, :source_file, :is_invoice,
            :invoice_number, :invoice_date, :due_date,
            :vendor_name, :vendor_name_normalized,
            :customer_name, :customer_name_normalized,
            :currency_raw, :currency_normalized,
            :subtotal, :tax, :total,
            :payment_terms, :po_number,
            :vendor_address, :vendor_vat_id,
            :customer_address, :customer_vat_id,
            :wht, :net_amount_after_wht,
            :vendor_bank_name, :vendor_bank_account_name,
            :vendor_bank_account_number, :vendor_bank_swift,
            :parse_confidence, :duplicate_fingerprint, :duplicate_of,
            :validation_warnings, :field_confidence, :page_count
        )
        """,
        {
            "document_id": record.document_id,
            "source_file": record.source_file,
            "is_invoice": int(record.is_invoice),
            "invoice_number": record.invoice_number or None,
            "invoice_date": record.invoice_date or None,
            "due_date": record.due_date or None,
            "vendor_name": record.vendor_name or None,
            "vendor_name_normalized": record.vendor_name_normalized or None,
            "customer_name": record.customer_name or None,
            "customer_name_normalized": record.customer_name_normalized or None,
            "currency_raw": record.currency_raw or None,
            "currency_normalized": record.currency_normalized or None,
            "subtotal": record.subtotal,
            "tax": record.tax,
            "total": record.total,
            "payment_terms": record.payment_terms or None,
            "po_number": record.po_number or None,
            "vendor_address": record.vendor_address or None,
            "vendor_vat_id": record.vendor_vat_id or None,
            "customer_address": record.customer_address or None,
            "customer_vat_id": record.customer_vat_id or None,
            "wht": record.wht,
            "net_amount_after_wht": record.net_amount_after_wht,
            "vendor_bank_name": record.vendor_bank_name or None,
            "vendor_bank_account_name": record.vendor_bank_account_name or None,
            "vendor_bank_account_number": record.vendor_bank_account_number or None,
            "vendor_bank_swift": record.vendor_bank_swift or None,
            "parse_confidence": record.parse_confidence,
            "duplicate_fingerprint": record.duplicate_fingerprint or None,
            "duplicate_of": record.duplicate_of or None,
            "validation_warnings": json.dumps(record.validation_warnings),
            "field_confidence": json.dumps(record.field_confidence),
            "page_count": page_count,
        },
    )


def upsert_line_items(conn: sqlite3.Connection, record: InvoiceRecord) -> None:
    """Replace all line items for a document (delete-then-insert pattern)."""
    conn.execute("DELETE FROM line_items WHERE document_id = ?", (record.document_id,))
    for index, item in enumerate(record.line_items):
        bbox_x0 = item.bbox_image_px.x0 if item.bbox_image_px else None
        bbox_y0 = item.bbox_image_px.y0 if item.bbox_image_px else None
        bbox_x1 = item.bbox_image_px.x1 if item.bbox_image_px else None
        bbox_y1 = item.bbox_image_px.y1 if item.bbox_image_px else None
        conn.execute(
            """
            INSERT INTO line_items
                (document_id, description, quantity, unit_price, amount,
                 currency_raw, currency_norm, confidence, sort_order,
                 item_code, unit_of_measurement, page_number,
                 bbox_x0, bbox_y0, bbox_x1, bbox_y1)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.document_id,
                item.description or None,
                item.quantity,
                item.unit_price,
                item.amount,
                item.currency_raw or None,
                item.currency_normalized or None,
                item.confidence,
                index,
                item.item_code or None,
                item.unit_of_measurement or None,
                item.page_number,
                bbox_x0,
                bbox_y0,
                bbox_x1,
                bbox_y1,
            ),
        )


def upsert_chunks(conn: sqlite3.Connection, chunks: list[Chunk]) -> None:
    """Upsert chunk rows, serialising full bbox provenance for the future UI."""
    for chunk in chunks:
        meta = chunk.metadata or {}
        # Compute a unified bounding box covering all spans in this chunk
        # (falls back to full-page bbox when spans are absent)
        bbox = _union_bbox(chunk)
        conn.execute(
            """
            INSERT OR REPLACE INTO chunks (
                chunk_id, document_id, source_file, page_number,
                content, content_type, ocr_confidence, language_hints,
                bbox_x0, bbox_y0, bbox_x1, bbox_y1,
                page_image_width_px, page_image_height_px,
                page_width_pts, page_height_pts, dpi,
                metadata_json
            ) VALUES (
                :chunk_id, :document_id, :source_file, :page_number,
                :content, :content_type, :ocr_confidence, :language_hints,
                :bbox_x0, :bbox_y0, :bbox_x1, :bbox_y1,
                :page_image_width_px, :page_image_height_px,
                :page_width_pts, :page_height_pts, :dpi,
                :metadata_json
            )
            """,
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "source_file": chunk.source_file,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "content_type": chunk.content_type,
                "ocr_confidence": chunk.ocr_confidence,
                "language_hints": ",".join(chunk.language_hints),
                "bbox_x0": bbox[0],
                "bbox_y0": bbox[1],
                "bbox_x1": bbox[2],
                "bbox_y1": bbox[3],
                "page_image_width_px": meta.get("page_image_width_px"),
                "page_image_height_px": meta.get("page_image_height_px"),
                "page_width_pts": meta.get("page_width_pts"),
                "page_height_pts": meta.get("page_height_pts"),
                "dpi": meta.get("dpi"),
                "metadata_json": json.dumps(meta, default=str),
            },
        )


def upsert_entity_mentions(conn: sqlite3.Connection, record: InvoiceRecord) -> None:
    """Populate entity_mentions for multi-hop joins on vendor/customer/invoice_number."""
    conn.execute("DELETE FROM entity_mentions WHERE document_id = ?", (record.document_id,))
    entities: list[tuple[str, str, str]] = []
    if record.vendor_name:
        entities.append(("vendor", record.vendor_name, record.vendor_name_normalized))
    if record.customer_name:
        entities.append(("customer", record.customer_name, record.customer_name_normalized))
    if record.invoice_number:
        entities.append(("invoice_number", record.invoice_number, record.invoice_number.upper()))
    if record.currency_normalized:
        entities.append(("currency", record.currency_raw, record.currency_normalized))
    for etype, value, norm in entities:
        conn.execute(
            """
            INSERT INTO entity_mentions (document_id, entity_type, entity_value, norm_value)
            VALUES (?, ?, ?, ?)
            """,
            (record.document_id, etype, value, norm),
        )


def upsert_extracted_fields(conn: sqlite3.Connection, record: InvoiceRecord) -> None:
    """Replace all extracted fields coordinates for a document (delete-then-insert pattern)."""
    conn.execute("DELETE FROM extracted_fields WHERE document_id = ?", (record.document_id,))
    for field_name, f_obj in record.extracted_fields.items():
        bbox_x0 = f_obj.bbox_image_px.x0 if f_obj.bbox_image_px else None
        bbox_y0 = f_obj.bbox_image_px.y0 if f_obj.bbox_image_px else None
        bbox_x1 = f_obj.bbox_image_px.x1 if f_obj.bbox_image_px else None
        bbox_y1 = f_obj.bbox_image_px.y1 if f_obj.bbox_image_px else None
        conn.execute(
            """
            INSERT INTO extracted_fields
                (document_id, field_name, field_value, page_number, confidence,
                 bbox_x0, bbox_y0, bbox_x1, bbox_y1)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.document_id,
                field_name,
                f_obj.value or None,
                f_obj.page_number,
                f_obj.confidence,
                bbox_x0,
                bbox_y0,
                bbox_x1,
                bbox_y1,
            ),
        )


def upsert_full_document(
    conn: sqlite3.Connection,
    record: InvoiceRecord,
    pages: list[OCRPage],
    chunks: list[Chunk],
) -> None:
    """One-shot helper: persist record + line_items + chunks + entities + fields in a single transaction."""
    with conn:
        upsert_invoice(conn, record, page_count=len(pages))
        upsert_line_items(conn, record)
        upsert_extracted_fields(conn, record)
        upsert_chunks(conn, chunks)
        upsert_entity_mentions(conn, record)


# ─────────────────────────────────────────────────────────────────────────────
# Query helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_invoice(conn: sqlite3.Connection, document_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM invoices WHERE document_id = ?", (document_id,)).fetchone()
    return dict(row) if row else None


def list_invoices(
    conn: sqlite3.Connection,
    limit: int = 100,
    offset: int = 0,
    vendor: str | None = None,
    customer: str | None = None,
    currency: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if vendor:
        clauses.append("vendor_name_normalized LIKE ?")
        params.append(f"%{vendor.lower()}%")
    if customer:
        clauses.append("customer_name_normalized LIKE ?")
        params.append(f"%{customer.lower()}%")
    if currency:
        clauses.append("currency_normalized = ?")
        params.append(currency.upper())
    if date_from:
        clauses.append("invoice_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("invoice_date <= ?")
        params.append(date_to)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM invoices {where} ORDER BY invoice_date DESC, ingested_at DESC LIMIT ? OFFSET ?",
        params + [limit, offset],
    ).fetchall()
    return [dict(r) for r in rows]


def get_chunks_for_document(conn: sqlite3.Connection, document_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM chunks WHERE document_id = ? ORDER BY page_number, bbox_y0",
        (document_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_line_items_for_document(conn: sqlite3.Connection, document_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM line_items WHERE document_id = ? ORDER BY sort_order",
        (document_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_extracted_fields_for_document(conn: sqlite3.Connection, document_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM extracted_fields WHERE document_id = ?",
        (document_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_chunk_provenance(conn: sqlite3.Connection, chunk_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
    return dict(row) if row else None


def aggregate_by_vendor(
    conn: sqlite3.Connection,
    metric: str = "total",
    currency: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Multi-hop: aggregate invoice totals/tax/subtotal grouped by vendor."""
    allowed_metrics = {"total", "tax", "subtotal"}
    if metric not in allowed_metrics:
        metric = "total"
    clauses: list[str] = [f"{metric} IS NOT NULL"]
    params: list[Any] = []
    if currency:
        clauses.append("currency_normalized = ?")
        params.append(currency.upper())
    if date_from:
        clauses.append("invoice_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("invoice_date <= ?")
        params.append(date_to)
    where = "WHERE " + " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT vendor_name_normalized,
               COUNT(*) AS invoice_count,
               SUM({metric}) AS sum_value,
               MAX({metric}) AS max_value,
               AVG({metric}) AS avg_value,
               currency_normalized
        FROM invoices
        {where}
        GROUP BY vendor_name_normalized, currency_normalized
        ORDER BY sum_value DESC
        LIMIT ?
        """,
        params + [limit],
    ).fetchall()
    return [dict(r) for r in rows]


def find_duplicates(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return groups of potential duplicate invoices by fingerprint."""
    rows = conn.execute(
        """
        SELECT duplicate_fingerprint, COUNT(*) AS cnt,
               GROUP_CONCAT(document_id, ',') AS document_ids
        FROM invoices
        WHERE duplicate_fingerprint IS NOT NULL AND duplicate_fingerprint != ''
        GROUP BY duplicate_fingerprint
        HAVING cnt > 1
        ORDER BY cnt DESC
        """,
    ).fetchall()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _union_bbox(chunk: Chunk) -> tuple[float, float, float, float]:
    """Return the smallest bounding box that covers all spans in a chunk.

    The result is in image-pixel space (matching bbox_image_px on each span).
    Falls back to the full-page dimensions from chunk.metadata when no spans
    carry explicit coordinates (e.g. the summary chunk or embedded-text spans).
    """
    if chunk.spans:
        x0 = min(s.bbox_image_px.x0 for s in chunk.spans)
        y0 = min(s.bbox_image_px.y0 for s in chunk.spans)
        x1 = max(s.bbox_image_px.x1 for s in chunk.spans)
        y1 = max(s.bbox_image_px.y1 for s in chunk.spans)
        return x0, y0, x1, y1
    meta = chunk.metadata or {}
    return (
        0.0,
        0.0,
        float(meta.get("page_image_width_px") or 0),
        float(meta.get("page_image_height_px") or 0),
    )
