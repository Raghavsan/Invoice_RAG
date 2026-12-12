"""Chunk provenance endpoint.

GET /chunks/{chunk_id}/provenance

Returns the full bbox provenance for a single chunk: both image-pixel and
PDF-point coordinate spaces, plus the page geometry.  The future UI uses
this to highlight the correct region in the original PDF when the user
selects text from a retrieved chunk.

Response schema:
    chunk_id            str
    document_id         str
    source_file         str
    page_number         int
    content             str
    content_type        str
    ocr_confidence      float

    # Image-pixel bbox (for canvas/image overlays in the UI)
    bbox_image_px:
        x0, y0, x1, y1   float

    # PDF-point bbox (for PDF.js annotation overlays)
    bbox_pdf_pts:
        x0, y0, x1, y1   float   (derived from image bbox + page scales)

    # Page geometry
    page_image_width_px   int
    page_image_height_px  int
    page_width_pts        float
    page_height_pts       float
    dpi                   int

    # Extra
    language_hints        list[str]
    metadata              dict     (raw metadata_json)
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()


@router.get("/{chunk_id}/provenance", summary="Chunk bbox provenance for UI highlighting")
def chunk_provenance(chunk_id: str, request: Request) -> dict[str, Any]:
    from invoice_rag.db.models import get_connection
    from invoice_rag.db.store import get_chunk_provenance
    import json

    conn = get_connection(request.app.state.db_path)
    try:
        row = get_chunk_provenance(conn, chunk_id)
    finally:
        conn.close()

    if not row:
        raise HTTPException(status_code=404, detail=f"Chunk {chunk_id!r} not found")

    # Derive PDF-point bbox from image-pixel bbox using stored page scales
    w_px = float(row.get("page_image_width_px") or 1)
    h_px = float(row.get("page_image_height_px") or 1)
    w_pts = float(row.get("page_width_pts") or w_px)
    h_pts = float(row.get("page_height_pts") or h_px)
    x_scale = w_pts / max(w_px, 1)
    y_scale = h_pts / max(h_px, 1)

    bbox_px = {
        "x0": row.get("bbox_x0") or 0.0,
        "y0": row.get("bbox_y0") or 0.0,
        "x1": row.get("bbox_x1") or 0.0,
        "y1": row.get("bbox_y1") or 0.0,
    }
    bbox_pts = {
        "x0": bbox_px["x0"] * x_scale,
        "y0": bbox_px["y0"] * y_scale,
        "x1": bbox_px["x1"] * x_scale,
        "y1": bbox_px["y1"] * y_scale,
    }

    metadata_raw = row.get("metadata_json") or "{}"
    try:
        metadata = json.loads(metadata_raw)
    except Exception:
        metadata = {}

    language_hints_raw = row.get("language_hints") or ""
    language_hints = [h for h in language_hints_raw.split(",") if h]

    from pathlib import Path

    return {
        "chunk_id": row["chunk_id"],
        "document_id": row["document_id"],
        "source_file": Path(row["source_file"]).name,
        "page_number": row["page_number"],
        "content": row["content"],
        "content_type": row["content_type"],
        "ocr_confidence": row["ocr_confidence"],
        "bbox_image_px": bbox_px,
        "bbox_pdf_pts": bbox_pts,
        "page_image_width_px": row.get("page_image_width_px"),
        "page_image_height_px": row.get("page_image_height_px"),
        "page_width_pts": row.get("page_width_pts"),
        "page_height_pts": row.get("page_height_pts"),
        "dpi": row.get("dpi"),
        "language_hints": language_hints,
        "metadata": metadata,
    }
