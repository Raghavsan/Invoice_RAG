"""GET /health — environment and dependency status."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

from fastapi import APIRouter, Request

router = APIRouter()


@router.get("", summary="Environment health check")
def health(request: Request):
    modules = {
        "fitz": "PyMuPDF (PDF rendering)",
        "surya": "Surya OCR",
        "paddleocr": "PaddleOCR",
        "sentence_transformers": "Sentence Transformers (BGE-M3)",
        "chromadb": "ChromaDB (vector store)",
        "cv2": "OpenCV (preprocessing)",
        "PIL": "Pillow (image handling)",
        "fastapi": "FastAPI",
    }
    module_status = {
        name: "ok" if importlib.util.find_spec(name) else "missing"
        for name in modules
    }

    ollama_status = "ok" if shutil.which("ollama") else "missing"

    hf_model_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3"
    bge_m3_status = "ok" if hf_model_dir.exists() else "missing"

    db_path: Path = request.app.state.db_path
    db_status = "ok" if db_path.exists() else "not_initialised"

    all_ok = (
        all(v == "ok" for v in module_status.values())
        and bge_m3_status == "ok"
        and db_status == "ok"
    )

    return {
        "status": "ok" if all_ok else "degraded",
        "modules": module_status,
        "ollama": ollama_status,
        "bge_m3_cached": bge_m3_status,
        "database": db_status,
        "db_path": str(db_path),
        "chroma_path": str(request.app.state.chroma_path),
    }
