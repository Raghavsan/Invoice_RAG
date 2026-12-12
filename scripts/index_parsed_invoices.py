from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invoice_rag.config import DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION, DEFAULT_WORK_DIR
from invoice_rag.retrieval.index import index_chunks
from invoice_rag.schemas import Chunk
from invoice_rag.utils import read_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Index parsed invoice chunks into Chroma with BGE-M3.")
    parser.add_argument("--parsed-dir", type=Path, default=DEFAULT_WORK_DIR / "parsed")
    parser.add_argument("--chroma-path", type=Path, default=DEFAULT_CHROMA_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    chunks = []
    for path in sorted(args.parsed_dir.glob("*/chunks.json")):
        for row in read_json(path, []):
            chunks.append(
                Chunk(
                    chunk_id=row["chunk_id"],
                    document_id=row["document_id"],
                    source_file=row["source_file"],
                    page_number=row["page_number"],
                    content=row["content"],
                    content_type=row["content_type"],
                    spans=[],
                    ocr_confidence=float(row.get("ocr_confidence") or 0.0),
                    language_hints=row.get("language_hints") or [],
                    metadata=row.get("metadata") or {},
                )
            )
    index_chunks(chunks, args.chroma_path, args.collection, reset=args.reset)
    print(f"indexed_chunks={len(chunks)} collection={args.collection}")


if __name__ == "__main__":
    main()
