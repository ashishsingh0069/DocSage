"""
Phase 3 — Retrieval Pipeline
k-NN search in FAISS + optional cross-encoder re-ranking + confidence scoring.
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field

import numpy as np

from embedding.indexer import embed_query, load_index

# ── Config ───────────────────────────────────────────────────────────────────
DEFAULT_TOP_K = 5
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Confidence thresholds (cosine similarity, after L2-normalisation → IP)
THRESH_HIGH   = 0.85
THRESH_MEDIUM = 0.65


# ── Data model ───────────────────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_name: str
    page: int
    text: str
    score: float           # cosine similarity ∈ [0, 1]
    confidence: str = ""   # filled in by score_confidence()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_name": self.doc_name,
            "page": self.page,
            "text": self.text,
            "score": round(self.score, 4),
            "confidence": self.confidence,
        }


# ── Confidence scoring ───────────────────────────────────────────────────────

def score_confidence(score: float) -> str:
    if score >= THRESH_HIGH:
        return "High"
    elif score >= THRESH_MEDIUM:
        return "Medium"
    else:
        return "Low"


# ── FAISS k-NN retrieval ──────────────────────────────────────────────────────

def retrieve(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    doc_filter: str | None = None,
) -> List[RetrievedChunk]:
    """
    Encode query, search FAISS, return top-k chunks with confidence labels.

    Args:
        query:      Natural-language question or summary request.
        top_k:      Number of results to retrieve.
        doc_filter: Optional document name to restrict search to.

    Returns:
        List of RetrievedChunk ordered by descending similarity.
    """
    query_vec = embed_query(query)                # shape (1, D)
    index, metadata = load_index()

    # Fetch more than needed when filtering, to compensate for removals
    fetch_k = top_k * 4 if doc_filter else top_k
    fetch_k = min(fetch_k, index.ntotal)

    scores, indices = index.search(query_vec, fetch_k)
    scores = scores[0]    # shape (fetch_k,)
    indices = indices[0]

    results: List[RetrievedChunk] = []
    for score, idx in zip(scores, indices):
        if idx == -1:     # FAISS signals missing
            continue
        meta = metadata[idx]
        if doc_filter and meta["doc_name"] != doc_filter:
            continue

        chunk = RetrievedChunk(
            chunk_id=meta["chunk_id"],
            doc_name=meta["doc_name"],
            page=meta["page"],
            text=meta["text"],
            score=float(score),
            confidence=score_confidence(float(score)),
        )
        results.append(chunk)
        if len(results) >= top_k:
            break

    return results


# ── Optional cross-encoder re-ranking ────────────────────────────────────────

_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rerank(query: str, chunks: List[RetrievedChunk]) -> List[RetrievedChunk]:
    """
    Re-score retrieved chunks with a cross-encoder for higher precision.
    Mutates chunk.score in place and re-sorts. Confidence is also updated.
    """
    if not chunks:
        return chunks

    reranker = _get_reranker()
    pairs = [(query, c.text) for c in chunks]
    ce_scores = reranker.predict(pairs)

    # Normalise cross-encoder scores (logits) to [0, 1] via sigmoid
    import math
    def sigmoid(x):
        return 1 / (1 + math.exp(-x))

    for chunk, raw_score in zip(chunks, ce_scores):
        chunk.score = sigmoid(float(raw_score))
        chunk.confidence = score_confidence(chunk.score)

    chunks.sort(key=lambda c: c.score, reverse=True)
    return chunks


# ── Aggregate confidence for a result set ───────────────────────────────────

def aggregate_confidence(chunks: List[RetrievedChunk]) -> str:
    """
    Derive a single confidence label for the entire answer
    based on the top retrieved chunk's score.
    """
    if not chunks:
        return "No Relevant Data Found"
    top_score = chunks[0].score
    return score_confidence(top_score)
