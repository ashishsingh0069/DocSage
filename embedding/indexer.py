"""
Phase 2 — Embedding & Indexing
Encodes chunks with Sentence Transformers and stores them in a FAISS index
alongside a JSON metadata store.
"""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME = "all-MiniLM-L6-v2"
DATA_DIR = Path(__file__).parent.parent / "data"
INDEX_PATH = DATA_DIR / "docsage.faiss"
META_PATH = DATA_DIR / "docsage_meta.pkl"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# Module-level singletons (lazy-loaded)
_model: Optional[SentenceTransformer] = None
_index: Optional[faiss.Index] = None
_metadata: Optional[List[Dict[str, Any]]] = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


# ── Embedding ────────────────────────────────────────────────────────────────

def embed_chunks(chunks: List[Dict[str, Any]], batch_size: int = 64) -> np.ndarray:
    """
    Encode a list of chunk dicts into dense float32 vectors.
    Returns shape (N, D) numpy array.
    """
    model = _get_model()
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,   # cosine similarity via inner product
        convert_to_numpy=True,
    )
    return embeddings.astype("float32")


# ── FAISS Index Management ───────────────────────────────────────────────────

def _build_flat_index(dim: int) -> faiss.Index:
    """Inner-product index (works as cosine after L2-normalisation)."""
    return faiss.IndexFlatIP(dim)


def load_index() -> tuple[faiss.Index, List[Dict[str, Any]]]:
    """Load the FAISS index and metadata from disk."""
    global _index, _metadata
    if _index is None or _metadata is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError("No FAISS index found. Ingest a PDF first.")
        _index = faiss.read_index(str(INDEX_PATH))
        with open(META_PATH, "rb") as f:
            _metadata = pickle.load(f)
    return _index, _metadata


def save_index(index: faiss.Index, metadata: List[Dict[str, Any]]) -> None:
    """Persist the FAISS index and metadata to disk."""
    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)


def add_chunks_to_index(chunks: List[Dict[str, Any]]) -> int:
    """
    Embed chunks and add them to the (possibly existing) FAISS index.
    Returns total number of vectors now in the index.
    """
    global _index, _metadata

    vectors = embed_chunks(chunks)
    dim = vectors.shape[1]

    # Load or create
    if INDEX_PATH.exists():
        idx, meta = load_index()
    else:
        idx = _build_flat_index(dim)
        meta = []

    idx.add(vectors)
    meta.extend(chunks)

    _index = idx
    _metadata = meta
    save_index(idx, meta)

    return idx.ntotal


def clear_index() -> None:
    """Delete the on-disk index (used when re-ingesting from scratch)."""
    global _index, _metadata
    _index = None
    _metadata = None
    INDEX_PATH.unlink(missing_ok=True)
    META_PATH.unlink(missing_ok=True)


# ── Query embedding ──────────────────────────────────────────────────────────

def embed_query(query: str) -> np.ndarray:
    """Encode a single query string to a normalised float32 vector."""
    model = _get_model()
    vec = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return vec.astype("float32")
