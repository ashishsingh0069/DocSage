"""
Phase 5 — Summarization Pipeline
Full-document or section-level summarization using top information-dense chunks.
"""

from typing import List, Dict, Any, Optional

from ingestion.ingestor import ingest_pdf
from embedding.indexer import embed_chunks, load_index, add_chunks_to_index
from retrieval.retriever import RetrievedChunk, retrieve
from generation.generator import generate_summary


# ── Density-based chunk selection ────────────────────────────────────────────

def _score_information_density(chunk: Dict[str, Any]) -> float:
    """
    Heuristic density score:
    - Penalise very short chunks (likely headers/whitespace)
    - Reward chunks with numbers and capitalised terms (facts / named entities)
    """
    import re
    text = chunk["text"]
    word_count = len(text.split())
    if word_count < 20:
        return 0.0

    num_count = len(re.findall(r"\d+\.?\d*", text))
    cap_count  = len(re.findall(r"\b[A-Z][a-z]+", text))
    sentence_count = text.count(".") + text.count("!") + text.count("?")

    density = (
        0.5 * min(word_count / 300, 1.0)   # length component (capped)
        + 0.2 * min(num_count / 10, 1.0)   # numerical richness
        + 0.2 * min(cap_count / 20, 1.0)   # named entities
        + 0.1 * min(sentence_count / 10, 1.0)  # sentence structure
    )
    return density


def select_dense_chunks(
    chunks: List[Dict[str, Any]],
    max_chunks: int = 30,
) -> List[RetrievedChunk]:
    """
    Score all chunks by information density, return the top-N as RetrievedChunk.
    Used for document summarization when we want breadth over query relevance.
    """
    scored = sorted(chunks, key=_score_information_density, reverse=True)
    selected = scored[:max_chunks]

    return [
        RetrievedChunk(
            chunk_id=c["chunk_id"],
            doc_name=c["doc_name"],
            page=c["page"],
            text=c["text"],
            score=_score_information_density(c),
            confidence="High",  # Internal selection; confidence N/A here
        )
        for c in selected
    ]


# ── Public summarization API ─────────────────────────────────────────────────

def summarize_document(pdf_path: str, max_chunks: int = 30) -> dict:
    """
    Ingest a PDF, select information-dense chunks, and generate a structured summary.
    Does NOT add chunks to the main FAISS index (ephemeral operation).
    """
    from ingestion.ingestor import ingest_pdf as _ingest

    all_chunks = _ingest(pdf_path)
    if not all_chunks:
        return {"summary": "Could not extract any content from the PDF.", "doc_name": None, "chunk_count": 0}

    selected = select_dense_chunks(all_chunks, max_chunks=max_chunks)
    doc_name = all_chunks[0]["doc_name"] if all_chunks else None

    return generate_summary(selected, doc_name=doc_name)


def summarize_indexed_document(
    doc_name: str,
    max_chunks: int = 30,
) -> dict:
    """
    Summarize an already-indexed document by pulling chunks from the metadata store.
    """
    _, metadata = load_index()
    doc_chunks = [m for m in metadata if m["doc_name"] == doc_name]

    if not doc_chunks:
        return {
            "summary": f"No indexed content found for document '{doc_name}'.",
            "doc_name": doc_name,
            "chunk_count": 0,
        }

    selected = select_dense_chunks(doc_chunks, max_chunks=max_chunks)
    return generate_summary(selected, doc_name=doc_name)


def query_focused_summary(
    query: str,
    doc_name: Optional[str] = None,
    top_k: int = 20,
) -> dict:
    """
    Generate a summary focused on a specific query/topic
    by retrieving the most relevant chunks first.
    """
    chunks = retrieve(query=query, top_k=top_k, doc_filter=doc_name)

    if not chunks:
        return {
            "summary": "No relevant content found for the requested topic.",
            "doc_name": doc_name,
            "chunk_count": 0,
        }

    return generate_summary(chunks, doc_name=doc_name)
