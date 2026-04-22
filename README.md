# 🔮 DocSage — Hallucination-Safe PDF Intelligence

DocSage is an advanced Retrieval-Augmented Generation (RAG) system that lets you upload PDFs and ask questions or request summaries. Instead of blindly generating answers, it retrieves the most relevant passages from your documents first, then answers *only* using that grounded evidence — with a confidence label so you always know how sure the system is.

![DocSage Interface](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit)
![Backend](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi)
![LLM](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-4285F4?style=flat-square&logo=google)
![Vector Store](https://img.shields.io/badge/Vector_Store-FAISS-blue?style=flat-square)

## ✨ Features

- 🔍 **Grounded Answers:** Every response is backed by retrieved document passages.
- 📊 **Confidence Labels:** High / Medium / Low / No Data Found scoring on every answer.
- 📝 **Summarization Mode:** Full-document or section-level structured summaries based on information density.
- 🧹 **Robust PDF Parsing:** Handles noisy, scanned, and multi-column PDFs using a hybrid `pdfplumber` + `PyMuPDF` approach.
- 🗂️ **Multi-Document Support:** Ask questions across multiple PDFs simultaneously via a local FAISS index.
- 🛡️ **Failover LLM Logic:** Automatically falls back across Gemini models (2.5 Flash → 1.5 Flash → 2.0 Flash Lite) to handle free-tier quota limits gracefully.
- 🚫 **Anti-Hallucination:** Strictly returns "No relevant data found" instead of fabricating answers.

## 🏗️ Architecture

```
docsage/
├── api/             # FastAPI backend (upload, ask, summarize endpoints)
├── embedding/       # Sentence Transformer encoding + FAISS indexing
├── frontend/        # Streamlit UI (dark glassmorphism design)
├── generation/      # LLM prompt builder & hallucination-safe Gemini generation
├── ingestion/       # PDF parsing, normalization, and token-aware chunking
├── retrieval/       # k-NN search, re-ranking, and confidence scoring
├── summarization/   # Density-based and query-focused summarization
└── data/            # Local FAISS index & metadata store (auto-generated)
```

## 🚀 Setup & Installation

**1. Clone the repository and install dependencies**
```bash
git clone <your-repo-url>
cd docsage
pip install -r requirements.txt
```

**2. Configure your environment**
Copy the example environment file and add your Google Gemini API key:
```bash
cp .env.example .env
```
Open `.env` and add: `GEMINI_API_KEY=your_actual_key_here`

**3. Run the application**
You can run both the API and Frontend automatically using the provided batch script on Windows:
```cmd
start.bat
```
*(Or run them manually in separate terminals)*:
```bash
uvicorn api.main:app --reload --port 8000
streamlit run frontend/app.py --server.port 8501
```

## 💡 Usage

1. Open **http://localhost:8501** in your browser.
2. Navigate to **📂 Manage Documents** in the sidebar to upload your PDFs.
3. Switch to **💬 Ask Questions** to query your documents.
4. Switch to **📝 Summarize** to generate structured document summaries.

## 🛠️ Technology Stack
- **Frontend:** Streamlit
- **Backend:** FastAPI, Python 3.10+
- **LLM:** Google Gemini (`google-genai` SDK)
- **Embeddings:** `all-MiniLM-L6-v2` (Sentence Transformers)
- **Vector Database:** FAISS (CPU)
- **PDF Extraction:** PyMuPDF, pdfplumber
