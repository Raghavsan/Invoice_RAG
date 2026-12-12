from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from invoice_rag.config import DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION
from invoice_rag.retrieval.hybrid import InvoiceHybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Search indexed invoices.")
    parser.add_argument("query")
    parser.add_argument("--chroma-path", type=Path, default=DEFAULT_CHROMA_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args()

    retriever = InvoiceHybridRetriever(args.chroma_path, args.collection, use_reranker=not args.no_reranker)
    for index, item in enumerate(retriever.retrieve(args.query, top_k=args.top_k), start=1):
        meta = item["metadata"]
        print(
            f"{index}. confidence={item['retrieval_confidence']:.3f} "
            f"vector={item.get('vector_similarity', 0):.3f} "
            f"bm25={item.get('bm25_score_normalized', 0):.3f} "
            f"rerank={item.get('reranker_score', 0):.3f} "
            f"ocr={float(meta.get('ocr_confidence') or 0):.3f} "
            f"page={meta.get('page_number') or meta.get('page')}"
        )
        print(item["content"][:900])
        print()


if __name__ == "__main__":
    main()
