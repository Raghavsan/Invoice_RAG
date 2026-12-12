"""POST /search — semantic + multi-hop invoice search.

Request body:
    query       str   — natural-language question
    top_k       int   — max results to return (default 8)
    no_reranker bool  — skip cross-encoder reranker (faster, lower quality)

Response:
    intent          — "aggregation" | "duplicate" | "document_qa"
    query           — echoed back
    sql_result      — structured aggregation rows (for aggregation / duplicate intents)
    chunks          — list of retrieved chunk objects with:
                        chunk_id, document_id, source_file, page_number,
                        content, content_type, ocr_confidence,
                        bbox_x0/y0/x1/y1 (image pixels),
                        page_image_width_px, page_image_height_px,
                        page_width_pts, page_height_pts, dpi,
                        retrieval_confidence (for document_qa)
"""
from __future__ import annotations

from time import perf_counter
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(8, ge=1, le=50)
    no_reranker: bool = False
    force_doc_qa: bool = False


@router.post("", summary="Multi-hop invoice search")
def search(body: SearchRequest, request: Request) -> dict[str, Any]:
    from invoice_rag.db.models import get_connection
    from invoice_rag.retrieval.multihop import plan_and_retrieve

    db_path = request.app.state.db_path
    chroma_path = request.app.state.chroma_path
    collection_name = request.app.state.collection_name
    embedding_model = request.app.state.embedding_model

    if not db_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Database not initialised. Run ingest first.",
        )

    started = perf_counter()
    conn = get_connection(db_path)
    try:
        result = plan_and_retrieve(
            query=body.query,
            conn=conn,
            chroma_path=chroma_path,
            collection_name=collection_name,
            embedding_model=embedding_model,
            top_k=body.top_k,
            use_reranker=not body.no_reranker,
            force_doc_qa=body.force_doc_qa,
        )
    finally:
        conn.close()

    result["latency_ms"] = round((perf_counter() - started) * 1000, 2)
    return result
