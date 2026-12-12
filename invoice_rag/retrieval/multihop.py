"""Multi-hop query planner that routes questions to the right retrieval path.

Routing logic
─────────────
1. Classify query intent (aggregation / duplicate / document QA)
2. If aggregation or duplicate → hit structured SQLite tables, attach
   supporting chunk provenance (document_ids, bboxes) for UI citations
3. If document QA → fall through to the hybrid vector+BM25 retriever

The planner always returns a unified response envelope so the API layer
(and the future UI) have a single, consistent schema to handle.
"""
from __future__ import annotations

import os
# Force offline mode for HuggingFace to prevent slow network requests and update check timeouts
os.environ["HF_HUB_OFFLINE"] = "1"

import sqlite3
from pathlib import Path
from typing import Any

from invoice_rag.config import DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION, BGE_M3_MODEL
from invoice_rag.retrieval.sql_retriever import (
    QueryIntent,
    classify_query,
    get_supporting_chunks,
    run_aggregation_query,
    run_duplicate_query,
)
from invoice_rag.retrieval.hybrid import InvoiceHybridRetriever

# In-memory cache to avoid re-instantiating model loaders on every request
_RETRIEVER_CACHE: dict[tuple[str, str, str, bool], InvoiceHybridRetriever] = {}


def clear_retriever_cache() -> None:
    _RETRIEVER_CACHE.clear()


import re

def clean_chunk_content(content: str | None) -> str:
    if not content:
        return ""
    # Strip HTML tags injected by OCR engines (e.g. <b>text</b>)
    content = re.sub(r"<[^>]+>", "", content)
    # Replace absolute local file paths in text (like "Source file: /Users/username/.../filename.pdf")
    # with just the filename ("Source file: filename.pdf")
    content = re.sub(
        r"(Source file:\s*)(?:[^\n]*/)?([^/\n]+\.(?:pdf|PDF|jpg|jpeg|JPG|JPEG|png|PNG|gif|GIF))",
        r"\1\2",
        content,
        flags=re.I
    )
    return content


def get_cached_retriever(
    chroma_path: Path,
    collection_name: str,
    embedding_model: str,
    use_reranker: bool,
) -> InvoiceHybridRetriever:
    key = (str(chroma_path), collection_name, embedding_model, use_reranker)
    if key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[key] = InvoiceHybridRetriever(
            chroma_path=chroma_path,
            collection_name=collection_name,
            embedding_model_name=embedding_model,
            use_reranker=use_reranker,
        )
    return _RETRIEVER_CACHE[key]


def plan_and_retrieve(
    query: str,
    conn: sqlite3.Connection,
    chroma_path: Path = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = BGE_M3_MODEL,
    top_k: int = 8,
    use_reranker: bool = True,
    force_doc_qa: bool = False,
) -> dict[str, Any]:
    """Top-level multi-hop retrieval entry point.

    Returns a response dict with:
        intent          — query type ("aggregation" | "duplicate" | "document_qa")
        sql_result      — structured rows for aggregation / duplicate intents (may be None)
        chunks          — retrieved chunk dicts (for hybrid intent) or supporting provenance
        query           — the original query string
    """
    if force_doc_qa:
        intent = QueryIntent.DOCUMENT_QA
    else:
        intent = classify_query(query, conn)

    if intent == QueryIntent.AGGREGATION:
        sql_result = run_aggregation_query(conn, query)
        # Pull document IDs from the top-5 rows to load supporting chunks
        doc_ids = [
            r.get("document_id") or ""
            for r in (sql_result.get("rows") or [])[:5]
            if r.get("document_id")
        ]
        supporting = get_supporting_chunks(conn, doc_ids)
        for c in supporting:
            c["content"] = clean_chunk_content(c.get("content"))
            if "source_file" in c:
                c["source_file"] = Path(c["source_file"]).name
        return {
            "intent": intent,
            "sql_result": sql_result,
            "chunks": supporting,
            "query": query,
        }

    if intent == QueryIntent.DUPLICATE:
        sql_result = run_duplicate_query(conn)
        # Load a sample chunk per duplicate group for UI citation
        group_ids: list[str] = []
        for group in (sql_result.get("duplicate_groups") or [])[:5]:
            doc_ids_str = group.get("document_ids") or ""
            group_ids.extend(doc_ids_str.split(",")[:2])
        supporting = get_supporting_chunks(conn, group_ids[:10])
        for c in supporting:
            c["content"] = clean_chunk_content(c.get("content"))
            if "source_file" in c:
                c["source_file"] = Path(c["source_file"]).name
        return {
            "intent": intent,
            "sql_result": sql_result,
            "chunks": supporting,
            "query": query,
        }

    # Document QA — use the hybrid vector+BM25 retriever
    try:
        retriever = get_cached_retriever(
            chroma_path=chroma_path,
            collection_name=collection_name,
            embedding_model=embedding_model,
            use_reranker=use_reranker,
        )
        raw_chunks = retriever.retrieve(query, top_k=top_k)
        
        # Flatten raw chunks to make all metadata fields accessible on the top level
        # (matching aggregation/duplicate flat SQL schemas and index.html UI expectations)
        chunks = []
        for rc in raw_chunks:
            meta = rc.get("metadata") or {}
            flat = dict(meta)
            flat["chunk_id"] = rc["chunk_id"]
            flat["content"] = clean_chunk_content(rc["content"])
            if "source_file" in flat:
                flat["source_file"] = Path(flat["source_file"]).name
            flat["retrieval_confidence"] = rc.get("retrieval_confidence", 0.0)
            chunks.append(flat)
            
    except Exception as exc:
        return {
            "intent": intent,
            "sql_result": None,
            "chunks": [],
            "query": query,
            "error": str(exc),
        }

    return {
        "intent": intent,
        "sql_result": None,
        "chunks": chunks,
        "query": query,
    }

