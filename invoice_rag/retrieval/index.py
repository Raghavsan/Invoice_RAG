from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import chromadb
from sentence_transformers import SentenceTransformer

from invoice_rag.config import BGE_M3_MODEL, DEFAULT_CHROMA_PATH, DEFAULT_COLLECTION
from invoice_rag.schemas import Chunk


def load_bge_m3(model_name: str = BGE_M3_MODEL) -> SentenceTransformer:
    return _cached_embedding_model(model_name)


@lru_cache(maxsize=2)
def _cached_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def index_chunks(
    chunks: Iterable[Chunk],
    chroma_path: Path = DEFAULT_CHROMA_PATH,
    collection_name: str = DEFAULT_COLLECTION,
    model_name: str = BGE_M3_MODEL,
    reset: bool = False,
):
    chunk_list = list(chunks)
    client = chromadb.PersistentClient(path=str(chroma_path))
    if reset:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass
    collection = client.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})
    if not chunk_list:
        return collection

    model = load_bge_m3(model_name)
    texts = [chunk.content for chunk in chunk_list]
    embeddings = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True).tolist()
    collection.upsert(
        ids=[chunk.chunk_id for chunk in chunk_list],
        embeddings=embeddings,
        documents=texts,
        metadatas=[chunk.chroma_metadata() for chunk in chunk_list],
    )
    return collection

