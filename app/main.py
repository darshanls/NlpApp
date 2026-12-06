"""FastAPI backend exposing multi-format ingestion, LangGraph SSE streaming, and Audit Export."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from app.audit_export import (
    build_session_summary,
    export_html_report,
    export_markdown_report,
)
from app.config import (
    CURATED_DIR,
    DATA_DIR,
    DEFAULT_MODELS,
    GEMINI_API_KEY,
    GROQ_API_KEY,
    OPENAI_API_KEY,
    PROJECT_ROOT,
    UPLOADS_DIR,
)
from app.ingestion import parse_document
from app.llm_client import HybridAgentEngine
from app.rag_graph import execute_rag_query, stream_rag_query
from app.schemas import (
    BulkUploadResponse,
    CorpusStatsResponse,
    QueryRequest,
    QueryResponse,
    UploadResultItem,
)
from app.vector_store import VectorStoreManager

FRONTEND_DIR = PROJECT_ROOT / "frontend"
SESSIONS_FILE = DATA_DIR / "audit_sessions.json"
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp", ".bmp"}

app = FastAPI(
    title="VeritasRAG — Self-Corrective Agentic RAG",
    description="CRAG / Self-RAG inspired multi-format RAG for News & Media Verification.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_vector_store: VectorStoreManager | None = None
_session_history: list[QueryResponse] = []


def get_vector_store() -> VectorStoreManager:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStoreManager()
    return _vector_store


def _load_sessions_from_disk() -> None:
    global _session_history
    if SESSIONS_FILE.exists():
        try:
            raw = json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
            _session_history = [QueryResponse(**item) for item in raw[-50:]]
        except Exception:
            _session_history = []


def _save_session(resp: QueryResponse) -> None:
    _session_history.append(resp)
    if len(_session_history) > 50:
        del _session_history[:-50]
    try:
        SESSIONS_FILE.write_text(
            json.dumps([s.model_dump() for s in _session_history], indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


_load_sessions_from_disk()


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the primary HTML/CSS/JS two-column web interface."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>VeritasRAG Frontend Not Found</h1>", status_code=404)
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check():
    """Return runtime status, configured provider flags, and corpus overview."""
    vs = get_vector_store()
    stats = vs.get_corpus_stats()
    return {
        "status": "ok",
        "providers": {
            "gemini": {"configured": bool(GEMINI_API_KEY), "default_model": DEFAULT_MODELS["gemini"]},
            "openai": {"configured": bool(OPENAI_API_KEY), "default_model": DEFAULT_MODELS["openai"]},
            "groq": {"configured": bool(GROQ_API_KEY), "default_model": DEFAULT_MODELS["groq"]},
        },
        "corpus": stats.model_dump(),
    }


@app.get("/api/corpus", response_model=CorpusStatsResponse)
async def get_corpus():
    """List all indexed documents and category counts."""
    return get_vector_store().get_corpus_stats()


@app.post("/api/upload", response_model=BulkUploadResponse)
async def upload_documents(
    files: list[UploadFile] = File(...),
    mode: str = Form("auto"),
    provider: str = Form("gemini"),
    model: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
):
    """Bulk-upload and index .pdf, .txt, and image files into ChromaDB."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    vs = get_vector_store()
    engine = HybridAgentEngine(mode=mode, provider=provider, model=model, api_key=api_key)
    results: list[UploadResultItem] = []
    indexed = 0
    errors = 0

    for uf in files:
        fname = Path(uf.filename or "unnamed").name
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            errors += 1
            results.append(
                UploadResultItem(
                    filename=fname,
                    status="error",
                    message=f"Unsupported extension '{ext}'. Allowed: .pdf, .txt, .png, .jpg, .jpeg",
                )
            )
            continue

        dest = UPLOADS_DIR / fname
        try:
            with dest.open("wb") as out_f:
                shutil.copyfileobj(uf.file, out_f)

            vision_summary = None
            if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"} and engine.active_mode == "cloud":
                vision_summary = await engine.analyze_image_with_vision(dest)

            doc_meta, chunks = parse_document(dest, vision_summary=vision_summary)
            added = vs.add_document_chunks(doc_meta, chunks)
            indexed += 1
            results.append(
                UploadResultItem(
                    filename=fname,
                    status="indexed",
                    file_type=doc_meta.file_type,
                    page_count=doc_meta.page_count,
                    chunk_count=added,
                    ocr_used=doc_meta.ocr_used,
                    message=f"Indexed {added} chunk(s) as {doc_meta.file_type}.",
                )
            )
        except Exception as exc:
            errors += 1
            results.append(
                UploadResultItem(
                    filename=fname,
                    status="error",
                    message=str(exc),
                )
            )
        finally:
            await uf.close()

    return BulkUploadResponse(
        processed=len(files),
        indexed=indexed,
        errors=errors,
        results=results,
        corpus_stats=vs.get_corpus_stats(),
    )


@app.post("/api/load-curated", response_model=BulkUploadResponse)
async def load_curated_dataset():
    """Index the curated News & Media Verification dataset (long PDFs, short PDFs, .txt, images)."""
    if not CURATED_DIR.exists():
        raise HTTPException(status_code=404, detail="Curated dataset directory not found.")

    manifest_urls: dict[str, str] = {}
    manifest_path = CURATED_DIR / "manifest.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in manifest.get("documents", []):
                if item.get("filename") and item.get("source_url"):
                    manifest_urls[item["filename"]] = item["source_url"]
        except Exception:
            pass

    candidate_files = [
        p for p in sorted(CURATED_DIR.rglob("*")) if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    ]
    if not candidate_files:
        raise HTTPException(status_code=404, detail="No curated documents found. Run scripts/curate_dataset.py first.")

    vs = get_vector_store()
    results: list[UploadResultItem] = []
    indexed = 0
    errors = 0

    for fpath in candidate_files:
        try:
            doc_meta, chunks = parse_document(fpath, source_url=manifest_urls.get(fpath.name))
            added = vs.add_document_chunks(doc_meta, chunks)
            indexed += 1
            results.append(
                UploadResultItem(
                    filename=fpath.name,
                    status="indexed",
                    file_type=doc_meta.file_type,
                    page_count=doc_meta.page_count,
                    chunk_count=added,
                    ocr_used=doc_meta.ocr_used,
                    message=f"Indexed {added} chunk(s) as {doc_meta.file_type}.",
                )
            )
        except Exception as exc:
            errors += 1
            results.append(
                UploadResultItem(
                    filename=fpath.name,
                    status="error",
                    message=str(exc),
                )
            )

    return BulkUploadResponse(
        processed=len(candidate_files),
        indexed=indexed,
        errors=errors,
        results=results,
        corpus_stats=vs.get_corpus_stats(),
    )


@app.delete("/api/corpus/{filename}")
async def delete_document(filename: str):
    """Remove a single document's chunks from ChromaDB."""
    removed = get_vector_store().delete_document(filename)
    return {"deleted_chunks": removed, "corpus_stats": get_vector_store().get_corpus_stats().model_dump()}


@app.delete("/api/corpus")
async def clear_corpus():
    """Clear all documents and embeddings from ChromaDB."""
    get_vector_store().clear_corpus()
    return {"status": "cleared", "corpus_stats": get_vector_store().get_corpus_stats().model_dump()}


@app.post("/api/query", response_model=QueryResponse)
async def run_query(req: QueryRequest):
    """Execute the Self-Corrective Agentic RAG pipeline and return structured verification output."""
    vs = get_vector_store()
    if vs.get_corpus_stats().total_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector DB is empty. Upload documents or load the curated News & Media Verification dataset first.",
        )
    resp = await execute_rag_query(vs, req)
    _save_session(resp)
    return resp


@app.post("/api/query/stream")
async def stream_query(req: QueryRequest):
    """Stream real-time LangGraph self-correction state transitions via Server-Sent Events (SSE)."""
    vs = get_vector_store()
    if vs.get_corpus_stats().total_chunks == 0:
        raise HTTPException(
            status_code=400,
            detail="Vector DB is empty. Upload documents or load the curated News & Media Verification dataset first.",
        )

    async def event_generator():
        async for ev in stream_rag_query(vs, req):
            if ev["event"] == "complete":
                resp = QueryResponse(**ev["data"])
                _save_session(resp)
            yield {
                "event": ev["event"],
                "data": json.dumps(ev["data"], ensure_ascii=False),
            }

    return EventSourceResponse(event_generator())


@app.get("/api/sessions")
async def list_sessions():
    """Return recorded query audit sessions and aggregate metrics."""
    return {
        "summary": build_session_summary(_session_history),
        "sessions": [s.model_dump() for s in reversed(_session_history)],
    }


@app.delete("/api/sessions")
async def clear_sessions():
    """Clear stored audit session logs."""
    _session_history.clear()
    if SESSIONS_FILE.exists():
        SESSIONS_FILE.unlink()
    return {"status": "cleared"}


@app.get("/api/audit/export")
async def export_audit_report(
    format: str = Query("markdown", pattern="^(json|markdown|html)$"),
    session_id: Optional[str] = Query(None),
):
    """Export session audit logs detailing rewrite frequency, filtered chunk ratios, and groundedness scores."""
    items = (
        [s for s in _session_history if s.session_id == session_id]
        if session_id
        else list(_session_history)
    )
    if not items:
        raise HTTPException(status_code=404, detail="No audit session records found to export.")

    if format == "json":
        payload = {
            "summary": build_session_summary(items),
            "sessions": [s.model_dump() for s in items],
        }
        return JSONResponse(
            content=payload,
            headers={"Content-Disposition": 'attachment; filename="rag_audit_report.json"'},
        )

    if format == "html":
        html_doc = export_html_report(items)
        return HTMLResponse(
            content=html_doc,
            headers={"Content-Disposition": 'attachment; filename="rag_audit_report.html"'},
        )

    md_doc = export_markdown_report(items)
    return PlainTextResponse(
        content=md_doc,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="rag_audit_report.md"'},
    )
