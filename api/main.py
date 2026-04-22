"""
FastAPI Backend — DocSage
Endpoints: upload, ask, summarize, list documents, delete document
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Project imports ───────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from ingestion.ingestor import ingest_pdf
from embedding.indexer import add_chunks_to_index, load_index, clear_index, DATA_DIR
from retrieval.retriever import retrieve, rerank, aggregate_confidence
from generation.generator import answer_question
from summarization.summarizer import summarize_indexed_document, query_focused_summary

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DocSage API",
    description="Hallucination-safe PDF intelligence — grounded answers with confidence labels.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(__file__).parent.parent / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ── Request / Response models ─────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    doc_name: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = False


class SummarizeRequest(BaseModel):
    doc_name: str
    query: Optional[str] = None   # if provided, query-focused summary
    max_chunks: int = Field(default=30, ge=5, le=100)


class SourceCitation(BaseModel):
    doc_name: str
    page: int
    score: float


class AskResponse(BaseModel):
    answer: str
    confidence: str
    sources: List[SourceCitation]


class SummarizeResponse(BaseModel):
    summary: str
    doc_name: Optional[str]
    chunk_count: int


class DocumentInfo(BaseModel):
    doc_name: str
    chunk_count: int


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    return {"status": "ok", "service": "DocSage API v1.0"}


@app.post("/upload", tags=["Documents"])
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF, ingest it (extract → normalize → chunk → embed → index).
    Returns the document name and number of chunks indexed.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save to upload dir
    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        chunks = ingest_pdf(str(save_path))
        if not chunks:
            raise HTTPException(status_code=422, detail="Could not extract text from PDF.")
        total = add_chunks_to_index(chunks)
        doc_name = chunks[0]["doc_name"]
        return {
            "message": "PDF ingested successfully.",
            "doc_name": doc_name,
            "chunks_added": len(chunks),
            "total_indexed": total,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=AskResponse, tags=["Intelligence"])
async def ask(req: AskRequest):
    """Ask a question grounded in the indexed documents."""
    try:
        chunks = retrieve(query=req.question, top_k=req.top_k, doc_filter=req.doc_name)
        if req.use_reranker and chunks:
            chunks = rerank(req.question, chunks)
        result = answer_question(req.question, chunks)
        return AskResponse(
            answer=result["answer"],
            confidence=result["confidence"],
            sources=[SourceCitation(**s) for s in result["sources"]],
        )
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No documents indexed yet. Upload a PDF first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/summarize", response_model=SummarizeResponse, tags=["Intelligence"])
async def summarize(req: SummarizeRequest):
    """Generate a structured summary for an indexed document."""
    try:
        if req.query:
            result = query_focused_summary(
                query=req.query,
                doc_name=req.doc_name,
                top_k=req.max_chunks,
            )
        else:
            result = summarize_indexed_document(
                doc_name=req.doc_name,
                max_chunks=req.max_chunks,
            )
        return SummarizeResponse(**result)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No documents indexed yet. Upload a PDF first.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents", response_model=List[DocumentInfo], tags=["Documents"])
async def list_documents():
    """List all indexed documents and their chunk counts."""
    try:
        _, metadata = load_index()
        counts: dict[str, int] = {}
        for m in metadata:
            counts[m["doc_name"]] = counts.get(m["doc_name"], 0) + 1
        return [DocumentInfo(doc_name=k, chunk_count=v) for k, v in counts.items()]
    except FileNotFoundError:
        return []


@app.delete("/documents/{doc_name}", tags=["Documents"])
async def delete_document(doc_name: str):
    """
    Remove a document from the index.
    Note: FAISS flat index doesn't support in-place deletion, so we rebuild.
    """
    try:
        _, metadata = load_index()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No index found.")

    remaining = [m for m in metadata if m["doc_name"] != doc_name]
    if len(remaining) == len(metadata):
        raise HTTPException(status_code=404, detail=f"Document '{doc_name}' not found in index.")

    # Rebuild index without the deleted doc
    clear_index()
    if remaining:
        add_chunks_to_index(remaining)

    # Remove uploaded file if it exists
    for ext in [".pdf"]:
        fp = UPLOAD_DIR / f"{doc_name}{ext}"
        if fp.exists():
            fp.unlink()

    return {"message": f"Document '{doc_name}' removed.", "remaining_docs": len(set(m["doc_name"] for m in remaining))}
