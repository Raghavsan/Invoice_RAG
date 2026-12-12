"""FastAPI application factory for the Invoice RAG backend."""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from invoice_rag.config import DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION, DEFAULT_WORK_DIR, BGE_M3_MODEL
from invoice_rag.db.models import get_connection
from invoice_rag.ingestion.ocr import OCRConfig, OCRPipeline


def create_app(
    db_path: Path | None = None,
    chroma_path: Path = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = BGE_M3_MODEL,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    _db_path = db_path or (DEFAULT_WORK_DIR / "invoices.db")
    engine = os.getenv("INVOICE_RAG_OCR_ENGINE", "paddle").lower()
    if engine not in {"paddle", "surya", "both", "none"}:
        raise ValueError("INVOICE_RAG_OCR_ENGINE must be paddle, surya, both, or none")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.ocr_pipeline = OCRPipeline(OCRConfig(
            low_confidence_threshold=0.72,
            use_surya=engine in {"surya", "both"},
            use_paddle=engine in {"paddle", "both"},
            prefer_embedded_text=True,
            paddle_lang=os.getenv("INVOICE_RAG_PADDLE_LANG", "en"),
        ))
        await asyncio.to_thread(app.state.ocr_pipeline.initialize)
        get_connection(_db_path).close()
        yield

    app = FastAPI(
        title="Invoice RAG API",
        description=(
            "Multilingual invoice search and retrieval API. "
            "Supports semantic search, multi-hop analytical queries, "
            "and full bbox provenance for UI PDF highlighting."
        ),
        version="0.3.0",
        lifespan=lifespan,
    )

    # Allow the future UI served from any origin (Tailscale peer, local dev)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Attach shared resources to app.state so routes can access them
    app.state.db_path = _db_path
    app.state.chroma_path = chroma_path
    app.state.collection_name = collection_name
    app.state.embedding_model = embedding_model

    # Register route modules
    from invoice_rag.api.routes import (
        chunks,
        documents,
        health,
        ingest,
        search,
    )
    app.include_router(health.router, prefix="/health", tags=["health"])
    app.include_router(search.router, prefix="/search", tags=["search"])
    app.include_router(documents.router, prefix="/documents", tags=["documents"])
    app.include_router(chunks.router, prefix="/chunks", tags=["chunks"])
    app.include_router(ingest.router, prefix="/ingest", tags=["ingest"])

    # Serve rendered page images (used by the UI highlight overlay)
    rendered_dir = DEFAULT_WORK_DIR / "rendered_pages"
    rendered_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/rendered", StaticFiles(directory=str(rendered_dir)), name="rendered")

    # Serve the UI — must come last so API routes take priority
    static_dir = Path(__file__).parent / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_ui():
        return FileResponse(
            str(static_dir / "index.html"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"},
        )

    return app


# Allow: uvicorn invoice_rag.api.main:app --reload
app = create_app()
