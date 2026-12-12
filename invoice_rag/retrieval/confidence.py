from __future__ import annotations


def retrieval_confidence(
    vector_similarity: float,
    bm25_score_normalized: float,
    reranker_score: float,
    chunk_ocr_confidence: float,
    exact_field_match_bonus: float,
) -> float:
    score = (
        0.35 * clamp(vector_similarity)
        + 0.20 * clamp(bm25_score_normalized)
        + 0.25 * clamp(reranker_score)
        + 0.10 * clamp(chunk_ocr_confidence)
        + 0.10 * clamp(exact_field_match_bonus)
    )
    return round(clamp(score), 4)


def clamp(value: float | int | None) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    return max(0.0, min(1.0, numeric))

