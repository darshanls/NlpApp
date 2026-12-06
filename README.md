# VeritasRAG — Self-Corrective Agentic RAG for News & Media Verification

Assignment 1 (GS-5) implementation of a **CRAG & Self-RAG inspired Self-Corrective Agentic RAG** system using **LangGraph**, **ChromaDB**, **FastAPI**, **RapidOCR**, **BGE embeddings**, and **DeBERTa NLI** (plus optional Gemini / OpenAI / Groq Cloud LLM integration).

## Architecture Overview

1. **Multi-Format Ingestion (`app/ingestion.py`)**:
   - **Long PDFs** ($\ge 12$ pages) & **Short PDFs** ($< 12$ pages) via PyMuPDF with automatic RapidOCR fallback on scanned pages.
   - **Plain Text (`.txt`)** press releases, advisories, and transcripts with source metadata extraction.
   - **Image Files (`.png`, `.jpg`)** infographics, charts, and scanned bulletins via Pillow preprocessing + RapidOCR (plus optional multimodal Vision LLM summary when Cloud API key is configured).
   - **Chunking Strategy**: Recursive hierarchical paragraph/sentence-aware splitter (`CHUNK_SIZE=750`, `CHUNK_OVERLAP=120`, word-aligned).
2. **Vector Store (`app/vector_store.py`)**:
   - Persistent **ChromaDB** cosine index with `BAAI/bge-small-en-v1.5` embeddings, lexical overlap boost, and Maximal Marginal Relevance (MMR) diversification.
3. **LangGraph Self-Correction State Machine (`app/rag_graph.py`)**:
   - **Node 1 (`grade_documents`)**: Grades every retrieved chunk as `Relevant` or `Irrelevant` and filters out noise.
   - **Node 2 (`rewrite_query`)**: Triggers if insufficient relevant chunks survive grading, rewrites the query for better semantic alignment (up to `max_retries` 1–3), and loops back to `retrieve`, or routes to `safe_fallback`.
   - **Node 3 (`check_hallucinations`)**: Verifies claim-level groundedness of the generated draft against graded evidence before releasing the final answer with a calibrated **Confidence Badge** (`High` / `Medium` / `Low`).
4. **Two-Column Interactive UI & Audit Export (`frontend/`, `app/audit_export.py`)**:
   - Live SSE state-transition visualizer, bulk drag-and-drop upload, retry controls (1–3), Verified Final Answer (left) & Self-Correction Audit Log (right), and JSON / Markdown / HTML audit export.

## Local Setup & Running

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment (Optional Cloud LLM Keys)
Copy `.env.example` to `.env`. If no API key is configured, the system runs cleanly in **Local Offline Hybrid NLI Mode** (`DeBERTa-v3-small` + `BGE-small-en-v1.5`):
```powershell
Copy-Item .env.example .env
```

### 3. Curate the News & Media Verification Dataset
```powershell
python scripts/curate_dataset.py
```
This downloads authentic public investigative reports, short advisories, press releases, and media-literacy infographics into `data/curated/` and writes `data/curated/manifest.json`.

### 4. Start the Web Application
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000` in your browser, click **Load Curated Dataset** (or drag-and-drop your own `.pdf`, `.txt`, `.png`, `.jpg` files), and run queries.

### 5. Run Automated Tests & Evaluation
```powershell
pytest -v
python scripts/red_team_eval.py
```
