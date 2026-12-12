"""Document listing and detail endpoints.

GET /documents                — paginated list with optional filters
GET /documents/{document_id}  — full invoice record + page list
GET /documents/{document_id}/file — stream the original PDF for UI rendering
"""
from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from invoice_rag.config import PROJECT_ROOT

router = APIRouter()


@router.get("", summary="List ingested invoices")
def list_documents(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    vendor: str | None = None,
    customer: str | None = None,
    currency: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
) -> dict[str, Any]:
    from invoice_rag.db.models import get_connection
    from invoice_rag.db.store import list_invoices

    conn = get_connection(request.app.state.db_path)
    try:
        rows = list_invoices(
            conn,
            limit=limit,
            offset=offset,
            vendor=vendor,
            customer=customer,
            currency=currency,
            date_from=date_from,
            date_to=date_to,
        )
        total = conn.execute("SELECT COUNT(*) FROM invoices").fetchone()[0]
        for r in rows:
            if "source_file" in r:
                r["source_file"] = Path(r["source_file"]).name
    finally:
        conn.close()

    return {"total": total, "limit": limit, "offset": offset, "invoices": rows}


@router.get("/{document_id}", summary="Get full invoice record")
def get_document(document_id: str, request: Request) -> dict[str, Any]:
    from invoice_rag.db.models import get_connection
    from invoice_rag.db.store import (
        get_chunks_for_document,
        get_invoice,
        get_line_items_for_document,
        get_extracted_fields_for_document,
    )

    conn = get_connection(request.app.state.db_path)
    try:
        record = get_invoice(conn, document_id)
        if not record:
            raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")
        if "source_file" in record:
            record["source_file"] = Path(record["source_file"]).name
        
        chunks = get_chunks_for_document(conn, document_id)
        for c in chunks:
            if "source_file" in c:
                c["source_file"] = Path(c["source_file"]).name

        line_items = get_line_items_for_document(conn, document_id)
        for li in line_items:
            li["bbox_image_px"] = {
                "x0": li.get("bbox_x0"),
                "y0": li.get("bbox_y0"),
                "x1": li.get("bbox_x1"),
                "y1": li.get("bbox_y1")
            } if li.get("bbox_x0") is not None else None

            # Add source_file normalization to line items if present
            if "source_file" in li:
                li["source_file"] = Path(li["source_file"]).name

        extracted_fields = get_extracted_fields_for_document(conn, document_id)
        for ef in extracted_fields:
            ef["needs_review"] = True
            ef["calibrated_probability"] = None
            ef["bbox_image_px"] = {
                "x0": ef.get("bbox_x0"),
                "y0": ef.get("bbox_y0"),
                "x1": ef.get("bbox_x1"),
                "y1": ef.get("bbox_y1")
            } if ef.get("bbox_x0") is not None else None

            if "source_file" in ef:
                ef["source_file"] = Path(ef["source_file"]).name

    finally:
        conn.close()

    return {
        "invoice": record,
        "chunks": chunks,
        "line_items": line_items,
        "extracted_fields": extracted_fields
    }


@router.get("/{document_id}/file", summary="Stream original PDF for UI rendering")
def get_document_file(document_id: str, request: Request):
    """Return the original PDF file.

    The UI uses this to render the left panel.  The path is stored in the
    invoices table as source_file at ingest time.
    """
    from invoice_rag.db.models import get_connection
    from invoice_rag.db.store import get_invoice

    conn = get_connection(request.app.state.db_path)
    try:
        record = get_invoice(conn, document_id)
    finally:
        conn.close()

    if not record:
        raise HTTPException(status_code=404, detail=f"Document {document_id!r} not found")

    pdf_path = Path(record["source_file"])
    if not pdf_path.is_absolute():
        pdf_path = PROJECT_ROOT / pdf_path
    if not pdf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Source file not found on disk: {pdf_path}",
        )

    return FileResponse(
        path=str(pdf_path),
        media_type=mimetypes.guess_type(pdf_path.name)[0] or "application/octet-stream",
        filename=pdf_path.name,
        headers={
            # Allow the browser to cache the PDF for the UI session
            "Cache-Control": "private, max-age=3600",
        },
    )
