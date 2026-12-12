from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

from invoice_rag.config import BGE_M3_MODEL, DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION
from invoice_rag.retrieval.confidence import retrieval_confidence


TOKEN_RE = re.compile(r"[\w.%/-]+", re.UNICODE)


class InvoiceHybridRetriever:
    def __init__(
        self,
        chroma_path: Path = DEFAULT_CHROMA_PATH,
        collection_name: str = DEFAULT_COLLECTION,
        embedding_model_name: str = BGE_M3_MODEL,
        reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_reranker: bool = True,
    ):
        self.client = chromadb.PersistentClient(path=str(chroma_path))
        self.collection = self.client.get_collection(collection_name)
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.use_reranker = use_reranker
        self.reranker = CrossEncoder(reranker_model_name) if use_reranker else None
        self._load_lexical_index()

    def _load_lexical_index(self) -> None:
        rows = self.collection.get(include=["documents", "metadatas"])
        self._lexical_rows = list(zip(
            rows.get("ids", []), rows.get("documents", []), rows.get("metadatas", [])
        ))
        self._term_freqs: list[Counter[str]] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        self._doc_lengths: list[int] = []
        for index, (_, document, metadata) in enumerate(self._lexical_rows):
            terms = tokenize(f"{document} {metadata}")
            frequencies = Counter(terms)
            self._term_freqs.append(frequencies)
            self._doc_lengths.append(len(terms))
            for term in frequencies:
                self._postings[term].append(index)
        self._average_doc_length = sum(self._doc_lengths) / max(len(self._doc_lengths), 1)

    def retrieve(self, query: str, top_k: int = 8, vector_k: int = 40, bm25_k: int = 40) -> list[dict[str, Any]]:
        vector = self._vector(query, vector_k)
        lexical = self._bm25(query, bm25_k)
        merged = merge_candidates(vector, lexical)
        candidates = sorted(merged.values(), key=lambda item: item["pre_score"], reverse=True)[: max(top_k * 4, top_k)]

        if self.reranker and candidates:
            scores = self.reranker.predict([[query, item["content"]] for item in candidates])
            normalized = normalize_scores([float(score) for score in scores])
            for item, score in zip(candidates, normalized):
                item["reranker_score"] = score
        else:
            for item in candidates:
                item["reranker_score"] = item["pre_score"]

        for item in candidates:
            meta = item["metadata"]
            exact_bonus = exact_field_match_bonus(query, meta)
            item["retrieval_confidence"] = retrieval_confidence(
                item.get("vector_similarity", 0.0),
                item.get("bm25_score_normalized", 0.0),
                item.get("reranker_score", 0.0),
                float(meta.get("ocr_confidence") or 0.0),
                exact_bonus,
            )
            item["exact_field_match_bonus"] = exact_bonus

        return sorted(candidates, key=lambda item: item["retrieval_confidence"], reverse=True)[:top_k]

    def _vector(self, query: str, top_k: int) -> list[dict[str, Any]]:
        embedding = self.embedding_model.encode(query, normalize_embeddings=True).tolist()
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        rows = []
        for chunk_id, doc, meta, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "content": doc,
                    "metadata": meta,
                    "vector_similarity": max(0.0, 1.0 - float(distance)),
                }
            )
        return rows

    def _bm25(self, query: str, top_k: int) -> list[dict[str, Any]]:
        terms = tokenize(query)
        candidate_ids = {index for term in terms for index in self._postings.get(term, [])}
        if not candidate_ids:
            return []
        total_docs = len(self._lexical_rows)
        scores = []
        for index in candidate_ids:
            frequencies = self._term_freqs[index]
            length = self._doc_lengths[index] or 1
            score = 0.0
            for term in terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                doc_freq = len(self._postings[term])
                idf = math.log(1 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                denom = tf + 1.5 * (1 - 0.75 + 0.75 * length / max(self._average_doc_length, 1))
                score += idf * (tf * 2.5) / denom
            if score > 0:
                chunk_id, document, metadata = self._lexical_rows[index]
                scores.append((chunk_id, document, metadata, score))
        max_score = max((row[3] for row in scores), default=0.0)
        ranked = sorted(scores, key=lambda row: row[3], reverse=True)
        out = []
        for chunk_id, doc, meta, score in ranked[:top_k]:
            out.append(
                {
                    "chunk_id": chunk_id,
                    "content": doc,
                    "metadata": meta,
                    "bm25_score_normalized": score / max_score if max_score else 0.0,
                }
            )
        return out


def merge_candidates(vector: list[dict[str, Any]], lexical: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for row in vector + lexical:
        chunk_id = row["chunk_id"]
        item = merged.setdefault(
            chunk_id,
            {
                "chunk_id": chunk_id,
                "content": row["content"],
                "metadata": row["metadata"],
                "vector_similarity": 0.0,
                "bm25_score_normalized": 0.0,
            },
        )
        item["vector_similarity"] = max(item["vector_similarity"], row.get("vector_similarity", 0.0))
        item["bm25_score_normalized"] = max(item["bm25_score_normalized"], row.get("bm25_score_normalized", 0.0))
    for item in merged.values():
        item["pre_score"] = 0.65 * item["vector_similarity"] + 0.35 * item["bm25_score_normalized"]
    return merged


def bm25_scores(query: str, docs: list[str], metadatas: list[dict[str, Any]]) -> list[float]:
    query_terms = tokenize(query)
    doc_terms = [tokenize(f"{doc} {meta}") for doc, meta in zip(docs, metadatas)]
    if not query_terms:
        return [0.0] * len(docs)
    doc_freq = Counter()
    for terms in doc_terms:
        doc_freq.update(set(terms))
    avg_len = sum(len(terms) for terms in doc_terms) / max(len(doc_terms), 1)
    total_docs = len(doc_terms)
    scores = []
    for terms in doc_terms:
        freqs = Counter(terms)
        score = 0.0
        for term in query_terms:
            if term not in freqs:
                continue
            idf = math.log(1 + (total_docs - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            tf = freqs[term]
            denom = tf + 1.5 * (1 - 0.75 + 0.75 * len(terms) / max(avg_len, 1))
            score += idf * (tf * 2.5) / denom
        scores.append(score)
    return scores


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text or "")]


def normalize_scores(scores: list[float]) -> list[float]:
    if not scores:
        return []
    low, high = min(scores), max(scores)
    if high == low:
        return [0.5 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def exact_field_match_bonus(query: str, metadata: dict[str, Any]) -> float:
    q = query.lower()
    fields = [
        "invoice_number",
        "invoice_date",
        "vendor_name_normalized",
        "customer_name_normalized",
        "currency_normalized",
        "total",
    ]
    for field in fields:
        value = str(metadata.get(field) or "").lower()
        if value and value in q:
            return 1.0
    return 0.0

