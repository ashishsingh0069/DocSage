"""
DocSage — Streamlit Frontend
A premium, dark-mode PDF intelligence UI with real-time confidence badges.
"""

import time
import requests
import streamlit as st

# ── API config ────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocSage — PDF Intelligence",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #0a0a0f 0%, #0f0f1a 50%, #0a0f1a 100%);
    min-height: 100vh;
}

/* ── Header ── */
.docsage-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    background: linear-gradient(135deg, rgba(99,102,241,0.15) 0%, rgba(139,92,246,0.10) 100%);
    border-radius: 20px;
    border: 1px solid rgba(99,102,241,0.2);
    margin-bottom: 2rem;
    backdrop-filter: blur(10px);
}
.docsage-header h1 {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #c084fc, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -0.5px;
}
.docsage-header p {
    color: rgba(255,255,255,0.55);
    font-size: 1rem;
    margin-top: 0.5rem;
    letter-spacing: 0.02em;
}

/* ── Confidence badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-high    { background: rgba(34,197,94,0.15);  color: #4ade80; border: 1px solid rgba(34,197,94,0.3); }
.badge-medium  { background: rgba(234,179,8,0.15);  color: #fbbf24; border: 1px solid rgba(234,179,8,0.3); }
.badge-low     { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid rgba(239,68,68,0.3); }
.badge-nodata  { background: rgba(100,116,139,0.15);color: #94a3b8; border: 1px solid rgba(100,116,139,0.3); }

/* ── Answer card ── */
.answer-card {
    background: rgba(15,15,30,0.8);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 1rem 0;
    backdrop-filter: blur(10px);
    line-height: 1.7;
    color: rgba(255,255,255,0.9);
}

/* ── Source pill ── */
.source-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 999px;
    font-size: 0.75rem;
    color: #a5b4fc;
    margin: 2px;
}

/* ── Stat cards ── */
.stat-card {
    background: rgba(15,15,30,0.6);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 1.2rem;
    text-align: center;
    backdrop-filter: blur(8px);
}
.stat-card .number {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.stat-card .label {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.4);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 4px;
}

/* ── Summary card ── */
.summary-card {
    background: rgba(15,15,30,0.8);
    border: 1px solid rgba(139,92,246,0.25);
    border-radius: 16px;
    padding: 1.8rem;
    margin-top: 1rem;
    line-height: 1.8;
    color: rgba(255,255,255,0.88);
}
.summary-card h2, .summary-card h3 {
    color: #c084fc;
    font-weight: 600;
}

/* ── Sidebar doc chip ── */
.doc-chip {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 10px;
    padding: 0.6rem 1rem;
    margin: 0.3rem 0;
    font-size: 0.85rem;
    color: rgba(255,255,255,0.8);
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.doc-chip .chunks {
    font-size: 0.72rem;
    color: rgba(165,180,252,0.7);
}

/* ── Streamlit element overrides ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 10px;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    padding: 0.55rem 1.4rem;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.4);
}
div[data-testid="stFileUploader"] {
    border: 2px dashed rgba(99,102,241,0.35) !important;
    border-radius: 14px !important;
    padding: 1rem !important;
    background: rgba(99,102,241,0.04) !important;
    transition: border-color 0.2s;
}
div[data-testid="stFileUploader"]:hover {
    border-color: rgba(99,102,241,0.65) !important;
}
.stTextArea textarea, .stTextInput input {
    background: rgba(15,15,30,0.8) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: white !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
}
.stSelectbox > div > div {
    background: rgba(15,15,30,0.8) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    color: white !important;
    border-radius: 10px !important;
}
.stRadio > label { color: rgba(255,255,255,0.7) !important; }
[data-testid="stSidebar"] {
    background: rgba(7,7,15,0.95) !important;
    border-right: 1px solid rgba(99,102,241,0.15) !important;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def api_get(path: str):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot reach DocSage API. Make sure the backend is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, **kwargs):
    try:
        r = requests.post(f"{API_BASE}{path}", timeout=120, **kwargs)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("⚠️ Cannot reach DocSage API. Make sure the backend is running on port 8000.")
        return None
    except requests.HTTPError as e:
        detail = e.response.json().get("detail", str(e)) if e.response else str(e)
        st.error(f"API error: {detail}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def confidence_badge(label: str) -> str:
    mapping = {
        "High": ("badge-high", "●"),
        "Medium": ("badge-medium", "●"),
        "Low": ("badge-low", "●"),
        "No Relevant Data Found": ("badge-nodata", "○"),
    }
    cls, icon = mapping.get(label, ("badge-nodata", "○"))
    return f'<span class="badge {cls}">{icon} {label}</span>'


def get_documents():
    return api_get("/documents") or []


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='font-size:2.5rem'>🔮</div>
        <div style='font-weight:700; font-size:1.2rem; color:#818cf8; letter-spacing:-0.3px'>DocSage</div>
        <div style='font-size:0.75rem; color:rgba(255,255,255,0.35); margin-top:2px'>PDF Intelligence Engine</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Mode selector
    mode = st.radio(
        "Mode",
        ["💬 Ask Questions", "📝 Summarize", "📂 Manage Documents"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    # Document list
    st.markdown("<div style='font-size:0.75rem; color:rgba(255,255,255,0.4); text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem'>Indexed Documents</div>", unsafe_allow_html=True)
    docs = get_documents()
    if docs:
        for d in docs:
            st.markdown(
                f'<div class="doc-chip">📄 {d["doc_name"]}<span class="chunks">{d["chunk_count"]} chunks</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown("<div style='color:rgba(255,255,255,0.25); font-size:0.82rem; text-align:center; padding:1rem'>No documents yet.<br>Upload a PDF to start.</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.7rem; color:rgba(255,255,255,0.2); text-align:center'>Powered by Gemini + FAISS + Sentence Transformers</div>",
        unsafe_allow_html=True,
    )


# ── Main header ───────────────────────────────────────────────────────────────

st.markdown("""
<div class="docsage-header">
    <h1>🔮 DocSage</h1>
    <p>Hallucination-safe PDF intelligence — grounded answers with confidence labels</p>
</div>
""", unsafe_allow_html=True)


# ── STATS ROW ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
total_chunks = sum(d["chunk_count"] for d in docs)
with c1:
    st.markdown(f'<div class="stat-card"><div class="number">{len(docs)}</div><div class="label">Documents</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="stat-card"><div class="number">{total_chunks:,}</div><div class="label">Chunks Indexed</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="stat-card"><div class="number">MiniLM</div><div class="label">Embedding Model</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="stat-card"><div class="number">Gemini</div><div class="label">LLM Backend</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ── MODE: ASK QUESTIONS ───────────────────────────────────────────────────────

if "💬" in mode:
    st.markdown("### 💬 Ask a Question")

    with st.expander("⚙️ Advanced Options", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            doc_names = [d["doc_name"] for d in docs]
            doc_filter = st.selectbox("Filter by document", ["All documents"] + doc_names)
        with col_b:
            top_k = st.slider("Passages to retrieve (k)", 1, 15, 5)
        with col_c:
            use_reranker = st.checkbox("Use cross-encoder re-ranker", value=False,
                help="More precise ranking but slower (~2–5s extra)")

    question = st.text_area(
        "Your question",
        placeholder="e.g. What are the key findings of this paper?",
        height=100,
        label_visibility="collapsed",
    )

    ask_btn = st.button("🔍 Ask DocSage", use_container_width=True)

    if ask_btn:
        if not question.strip():
            st.warning("Please enter a question.")
        elif not docs:
            st.warning("Upload at least one PDF before asking questions.")
        else:
            with st.spinner("Retrieving passages and generating grounded answer…"):
                payload = {
                    "question": question,
                    "top_k": top_k,
                    "use_reranker": use_reranker,
                    "doc_name": None if doc_filter == "All documents" else doc_filter,
                }
                result = api_post("/ask", json=payload)

            if result:
                badge_html = confidence_badge(result["confidence"])
                st.markdown(f"**Confidence:** {badge_html}", unsafe_allow_html=True)

                st.markdown(f'<div class="answer-card">{result["answer"]}</div>', unsafe_allow_html=True)

                if result.get("sources"):
                    st.markdown("**Sources:**")
                    pills = " ".join(
                        f'<span class="source-pill">📄 {s["doc_name"]} · p.{s["page"]} · {s["score"]:.2f}</span>'
                        for s in result["sources"]
                    )
                    st.markdown(pills, unsafe_allow_html=True)


# ── MODE: SUMMARIZE ───────────────────────────────────────────────────────────

elif "📝" in mode:
    st.markdown("### 📝 Summarize a Document")

    if not docs:
        st.info("Upload at least one PDF to use summarization.")
    else:
        doc_names = [d["doc_name"] for d in docs]
        selected_doc = st.selectbox("Select document", doc_names)

        summary_type = st.radio(
            "Summary type",
            ["Full document summary", "Query-focused summary"],
            horizontal=True,
        )
        focused_query = ""
        if summary_type == "Query-focused summary":
            focused_query = st.text_input(
                "What aspect to focus on?",
                placeholder="e.g. methodology, results, limitations…",
            )

        max_chunks = st.slider("Max passages to use", 10, 80, 30)

        sum_btn = st.button("📝 Generate Summary", use_container_width=True)

        if sum_btn:
            with st.spinner("Selecting information-dense passages and generating summary…"):
                payload = {
                    "doc_name": selected_doc,
                    "max_chunks": max_chunks,
                    "query": focused_query if focused_query else None,
                }
                result = api_post("/summarize", json=payload)

            if result:
                st.markdown(f"<div style='color:rgba(255,255,255,0.45); font-size:0.82rem; margin-bottom:0.5rem'>📄 {result['doc_name']} · {result['chunk_count']} passages used</div>", unsafe_allow_html=True)
                st.markdown(f'<div class="summary-card">{result["summary"]}</div>', unsafe_allow_html=True)


# ── MODE: MANAGE DOCUMENTS ───────────────────────────────────────────────────

elif "📂" in mode:
    st.markdown("### 📂 Manage Documents")

    # Upload section
    st.markdown("#### Upload New PDF")
    uploaded_files = st.file_uploader(
        "Drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    upload_btn = st.button("⬆️ Ingest PDFs", use_container_width=True)

    if upload_btn and uploaded_files:
        for uf in uploaded_files:
            with st.spinner(f"Ingesting **{uf.name}**…"):
                result = api_post(
                    "/upload",
                    files={"file": (uf.name, uf.getvalue(), "application/pdf")},
                )
            if result:
                st.success(
                    f"✅ **{result['doc_name']}** — {result['chunks_added']} chunks added "
                    f"(total index size: {result['total_indexed']})"
                )
        st.rerun()

    st.markdown("---")
    st.markdown("#### Indexed Documents")

    if not docs:
        st.info("No documents indexed yet.")
    else:
        for d in docs:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.markdown(f"📄 **{d['doc_name']}**")
            with col2:
                st.markdown(f"<span style='color:rgba(165,180,252,0.7); font-size:0.82rem'>{d['chunk_count']} chunks</span>", unsafe_allow_html=True)
            with col3:
                if st.button(f"🗑️ Delete", key=f"del_{d['doc_name']}"):
                    r = requests.delete(f"{API_BASE}/documents/{d['doc_name']}", timeout=60)
                    if r.ok:
                        st.success(f"Deleted {d['doc_name']}")
                        st.rerun()
                    else:
                        st.error(r.json().get("detail", "Delete failed"))
