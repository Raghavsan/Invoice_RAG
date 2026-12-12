from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invoice_rag.config import BGE_M3_MODEL, FALLBACK_VLM_MODEL, PRIMARY_VLM_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Check local/free invoice RAG runtime dependencies.")
    parser.parse_args()

    modules = [
        "fitz",
        "surya",
        "paddleocr",
        "sentence_transformers",
        "chromadb",
        "cv2",
        "PIL",
        "requests",
        "fastapi",
    ]
    for module in modules:
        print(f"{module}: {'ok' if importlib.util.find_spec(module) else 'missing'}")

    print(f"ollama_cli: {'ok' if shutil.which('ollama') else 'missing'}")
    print(f"primary_vlm_model: {PRIMARY_VLM_MODEL}")
    print(f"fallback_vlm_model: {FALLBACK_VLM_MODEL}")
    print(f"embedding_model: {BGE_M3_MODEL}")

    hf_model_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3"
    print(f"bge_m3_cached: {'ok' if hf_model_dir.exists() else 'missing'}")


if __name__ == "__main__":
    main()

