"""
Phase 4 — Hallucination-Safe Generation
Builds grounded prompts and calls Gemini, returning answers with confidence labels.
"""

import os
from typing import List, Optional

from google import genai
from google.genai import types
from dotenv import load_dotenv

from retrieval.retriever import RetrievedChunk, aggregate_confidence

load_dotenv()

# ── Gemini setup ─────────────────────────────────────────────────────────────
# Model priority — try newest first, fall back to stable free-tier models
_MODEL_PRIORITY = [
    "models/gemini-2.5-flash",       # Working well on your key
    "models/gemini-flash-latest",    # Stable 1.5 Flash
    "models/gemini-2.0-flash-lite",  # High speed, lower quota cost
    "models/gemini-pro-latest",     # High reasoning capability
]
_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not set. Add it to your .env file."
            )
        _client = genai.Client(api_key=api_key)
    return _client


# ── Prompt templates ─────────────────────────────────────────────────────────

_QA_SYSTEM_PROMPT = """You are DocSage, a precise document intelligence assistant.

RULES — you MUST follow these without exception:
1. Answer ONLY using the provided context passages. Do not use any external knowledge.
2. If the context does not contain enough information to answer, respond with exactly:
   "I could not find relevant information in the provided documents."
3. Cite the document name and page number for every key claim, like [DocName, p.N].
4. Be concise, factual, and direct. Avoid filler phrases.
5. Do not speculate or infer beyond what the text explicitly states."""

_QA_USER_TEMPLATE = """CONTEXT PASSAGES:
{context}

USER QUESTION:
{question}

Answer based strictly on the context above:"""

_SUMMARY_SYSTEM_PROMPT = """You are DocSage, a structured document summarizer.

RULES:
1. Summarize ONLY based on the provided context passages.
2. Structure your summary with clear headings (##) for each major topic found.
3. Include key facts, figures, and findings. Omit filler.
4. End with a "Key Takeaways" section with 3–5 bullet points.
5. Do not add information not present in the source text."""

_SUMMARY_USER_TEMPLATE = """DOCUMENT PASSAGES TO SUMMARIZE:
{context}

Generate a structured summary:"""


# ── Context builder ──────────────────────────────────────────────────────────

def _build_context(chunks: List[RetrievedChunk]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[{i}] Source: {chunk.doc_name}, Page {chunk.page} "
            f"(relevance: {chunk.score:.2f})\n{chunk.text}"
        )
    return "\n\n---\n\n".join(parts)


# ── Generation ───────────────────────────────────────────────────────────────

def _call_gemini(system_prompt: str, user_message: str) -> str:
    """
    Try each model in priority order; on 429 quota errors move to the next.
    Raises a user-friendly RuntimeError if all models are exhausted.
    """
    import time
    from google.genai.errors import ClientError

    client = _get_client()
    last_error: Exception | None = None

    for model in _MODEL_PRIORITY:
        try:
            response = client.models.generate_content(
                model=model,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    max_output_tokens=1024,
                ),
            )
            return response.text.strip()
        except ClientError as e:
            http_code = getattr(e, 'code', 0)
            if http_code == 429:
                last_error = e
                time.sleep(2)
                continue
            raise

    # All models rate-limited — surface a clean message
    raise RuntimeError(
        "Gemini API quota exhausted on all models. "
        "Please wait a minute and try again, or enable billing on your Google Cloud project "
        "at https://console.cloud.google.com/billing"
    )


def answer_question(
    question: str,
    chunks: List[RetrievedChunk],
    use_reranker: bool = False,
) -> dict:
    """
    Build a grounded prompt and generate a hallucination-safe answer.

    Returns:
        {
            "answer": str,
            "confidence": "High" | "Medium" | "Low" | "No Relevant Data Found",
            "sources": [{"doc_name": ..., "page": ..., "score": ...}, ...],
        }
    """
    confidence = aggregate_confidence(chunks)

    if confidence == "No Relevant Data Found":
        return {
            "answer": "I could not find relevant information in the provided documents.",
            "confidence": "No Relevant Data Found",
            "sources": [],
        }

    context = _build_context(chunks)
    user_msg = _QA_USER_TEMPLATE.format(context=context, question=question)

    answer = _call_gemini(_QA_SYSTEM_PROMPT, user_msg)

    sources = [
        {"doc_name": c.doc_name, "page": c.page, "score": round(c.score, 4)}
        for c in chunks
    ]

    return {
        "answer": answer,
        "confidence": confidence,
        "sources": sources,
    }


def generate_summary(
    chunks: List[RetrievedChunk],
    doc_name: Optional[str] = None,
) -> dict:
    """
    Generate a structured summary from the provided chunks.

    Returns:
        {
            "summary": str,
            "doc_name": str | None,
            "chunk_count": int,
        }
    """
    if not chunks:
        return {
            "summary": "No content found to summarize.",
            "doc_name": doc_name,
            "chunk_count": 0,
        }

    context = _build_context(chunks)
    user_msg = _SUMMARY_USER_TEMPLATE.format(context=context)

    summary = _call_gemini(_SUMMARY_SYSTEM_PROMPT, user_msg)

    return {
        "summary": summary,
        "doc_name": doc_name,
        "chunk_count": len(chunks),
    }
