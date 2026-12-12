"""Ablate retrieval methods on the isolated 15-invoice annotated subset."""
from __future__ import annotations

import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "data" / "invoice_rag_eval"
EMBEDDING_PATH = ROOT / "models" / "all-MiniLM-L6-v2"
RERANKER_PATH = ROOT / "models" / "ms-marco-MiniLM-L-6-v2"
COLLECTION_NAME = "zalora_eval_minilm_v1"


def load_corpus() -> tuple[list[str], list[str], list[str], str]:
    real_chunks = EVAL_DIR / "ocr_retrieval_corpus.json"
    if real_chunks.exists():
        rows = json.loads(real_chunks.read_text(encoding="utf-8"))
        if rows:
            return (
                [row["chunk_id"] for row in rows],
                [row["content"] for row in rows],
                [row["document_id"] for row in rows],
                "real OCR row chunks",
            )
    ids, documents = [], []
    for path in sorted((EVAL_DIR / "ground_truth").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        fields = [f"{item['field']}: {item['value']}" for item in record.get("metadata", []) if item.get("value")]
        items = [" ".join(str(item.get(key, "")) for key in ("item_code", "item_description", "unit_of_measurement", "quantity", "unit_price", "total_price_before_vat")) for item in record.get("line_items", [])]
        ids.append(path.stem)
        documents.append("\n".join(fields + items))
    if len(ids) != 15:
        raise RuntimeError(f"Expected exactly 15 annotated invoices; found {len(ids)}")
    return ids, documents, ids.copy(), "ground-truth synthesized invoice documents"


def tokenize(text: str) -> list[str]:
    import re
    return re.findall(r"[\w./-]+", text.casefold())


def bm25_rank(query: str, ids: list[str], docs: list[str], limit: int = 15) -> list[str]:
    query_terms = tokenize(query)
    doc_terms = [tokenize(doc) for doc in docs]
    doc_freq = Counter(term for terms in doc_terms for term in set(terms))
    avg_len = sum(map(len, doc_terms)) / max(len(doc_terms), 1)
    scores = []
    for doc_id, terms in zip(ids, doc_terms):
        freq = Counter(terms)
        score = 0.0
        for term in query_terms:
            tf = freq[term]
            if tf:
                idf = math.log(1 + (len(docs) - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(terms) / max(avg_len, 1)))
        scores.append((score, doc_id))
    return [doc_id for _, doc_id in sorted(scores, reverse=True)[:limit]]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def metrics(ranking: list[str], relevant: set[str]) -> tuple[float, float]:
    top = ranking[:5]
    recall = len(set(top) & relevant) / len(relevant) if relevant else 0.0
    reciprocal_rank = next((1.0 / rank for rank, doc_id in enumerate(top, 1) if doc_id in relevant), 0.0)
    return recall, reciprocal_rank


def collapse_to_documents(ranking: list[str], chunk_to_doc: dict[str, str]) -> list[str]:
    output, seen = [], set()
    for chunk_id in ranking:
        doc_id = chunk_to_doc[chunk_id]
        if doc_id not in seen:
            seen.add(doc_id)
            output.append(doc_id)
    return output


def percentile(values: list[float], fraction: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, math.ceil(fraction * len(values)) - 1)]


def main() -> None:
    queries = json.loads((EVAL_DIR / "eval_queries.json").read_text(encoding="utf-8"))
    ids, docs, doc_ids, corpus_kind = load_corpus()
    unknown = {doc for item in queries for doc in item["relevant_doc_ids"]} - set(doc_ids)
    if unknown:
        raise RuntimeError(f"Query relevance IDs absent from corpus: {sorted(unknown)}")

    embedder = SentenceTransformer(str(EMBEDDING_PATH), local_files_only=True)
    reranker = CrossEncoder(str(RERANKER_PATH), local_files_only=True)
    client = chromadb.PersistentClient(path=str(EVAL_DIR / "chroma_minilm"))
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    vectors = embedder.encode(docs, normalize_embeddings=True, show_progress_bar=False).tolist()
    batch_size = 1000
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=docs[start:end],
            embeddings=vectors[start:end],
        )

    def dense(query: str) -> list[str]:
        query_vector = embedder.encode(query, normalize_embeddings=True).tolist()
        return collection.query(query_embeddings=[query_vector], n_results=min(40, len(ids)), include=["distances"])["ids"][0]

    # Warm model kernels and Chroma before timing. Startup and corpus indexing are excluded.
    warm_query = queries[0]["query"]
    embedder.encode(warm_query, normalize_embeddings=True)
    collection.query(query_embeddings=[embedder.encode(warm_query, normalize_embeddings=True).tolist()], n_results=5)
    reranker.predict([[warm_query, docs[0]]])

    arms = {"BM25 only": [], "Dense only": [], "BM25 + Dense RRF": [], "RRF + Cross-Encoder@20": []}
    latency = {name: [] for name in arms}
    for item in queries:
        query = item["query"]
        relevant = set(item["relevant_doc_ids"])
        query_started = time.perf_counter()

        started = time.perf_counter(); bm25 = bm25_rank(query, ids, docs, limit=40); bm25_docs = collapse_to_documents(bm25, dict(zip(ids, doc_ids))); latency["BM25 only"].append((time.perf_counter() - started) * 1000)
        arms["BM25 only"].append((bm25_docs, relevant))

        started = time.perf_counter(); dense_order = dense(query); dense_docs = collapse_to_documents(dense_order, dict(zip(ids, doc_ids))); latency["Dense only"].append((time.perf_counter() - started) * 1000)
        arms["Dense only"].append((dense_docs, relevant))

        fused = rrf([bm25, dense_order]); latency["BM25 + Dense RRF"].append((time.perf_counter() - query_started) * 1000)
        fused_docs = collapse_to_documents(fused, dict(zip(ids, doc_ids)))
        arms["BM25 + Dense RRF"].append((fused_docs, relevant))

        top20 = fused[:20]
        id_to_doc = dict(zip(ids, docs))
        scores = reranker.predict([[query, id_to_doc[doc_id]] for doc_id in top20])
        reranked = [chunk_id for _, chunk_id in sorted(zip(scores, top20), reverse=True)]
        latency["RRF + Cross-Encoder@20"].append((time.perf_counter() - query_started) * 1000)
        reranked_chunks = reranked + [x for x in fused if x not in top20]
        arms["RRF + Cross-Encoder@20"].append((collapse_to_documents(reranked_chunks, dict(zip(ids, doc_ids))), relevant))

    print(f"corpus={len(ids)} chunks/documents queries={len(queries)} kind={corpus_kind} model=all-MiniLM-L6-v2 reranker=ms-marco-MiniLM-L-6-v2")
    print("Warm model/index; query-path only; local process, no HTTP/API overhead.")
    print(f"{'Configuration':30} {'Recall@5':>9} {'MRR@5':>9} {'p50 ms':>10} {'p95 ms':>10}")
    for name, rows in arms.items():
        values = [metrics(ranking, relevant) for ranking, relevant in rows]
        recall = statistics.mean(v[0] for v in values)
        mrr = statistics.mean(v[1] for v in values)
        print(f"{name:30} {recall:9.3f} {mrr:9.3f} {percentile(latency[name], .50):10.2f} {percentile(latency[name], .95):10.2f}")

    from invoice_rag.retrieval.sql_retriever import classify_query
    intent_rows = [item for item in queries if item.get("expected_intent")]
    intent_correct = sum(classify_query(item["query"]) == item["expected_intent"] for item in intent_rows)
    print(f"Intent classifier (10 structured probes): {intent_correct}/{len(intent_rows)} correct; classification only, SQL results not scored.")

    report = {name: {"recall_at_5": statistics.mean(metrics(r, rel)[0] for r, rel in rows), "mrr_at_5": statistics.mean(metrics(r, rel)[1] for r, rel in rows), "p50_ms": percentile(latency[name], .50), "p95_ms": percentile(latency[name], .95)} for name, rows in arms.items()}
    (EVAL_DIR / "retrieval_benchmark_results.json").write_text(json.dumps({"queries": len(queries), "documents": len(set(doc_ids)), "chunks": len(ids), "corpus_kind": corpus_kind, "intent_probe_correct": intent_correct, "intent_probe_total": len(intent_rows), "results": report}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
