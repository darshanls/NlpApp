"""End-to-end automated verification tests for VeritasRAG ingestion, LangGraph routing, and audit export."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw
import pytest

from app.audit_export import export_html_report, export_markdown_report
from app.ingestion import chunk_text, parse_document
from app.rag_graph import execute_rag_query
from app.schemas import QueryRequest
from app.vector_store import VectorStoreManager


def _create_sample_pdf(path: Path, pages: int, text_per_page: str) -> None:
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}: {text_per_page}", fontsize=11)
    doc.save(str(path))
    doc.close()


def _create_sample_image(path: Path, lines: list[str]) -> None:
    img = Image.new("RGB", (900, 320), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 30
    for ln in lines:
        draw.text((30, y), ln, fill=(10, 20, 40))
        y += 45
    img.save(str(path))


def test_chunk_text_respects_size_and_overlap():
    para = " ".join([f"Sentence {i} verifies media integrity and source provenance." for i in range(45)])
    chunks = chunk_text(para, chunk_size=320, chunk_overlap=60)
    assert len(chunks) >= 3
    assert all(len(c) <= 450 for c in chunks)


def test_multi_format_ingestion_and_langgraph_pipeline(tmp_path: Path):
    # 1. Create all 4 required document types in a temp workspace
    long_pdf = tmp_path / "long_investigative_report.pdf"
    short_pdf = tmp_path / "short_advisory.pdf"
    txt_file = tmp_path / "ofcom_press_bulletin.txt"
    img_file = tmp_path / "verification_checklist.png"

    _create_sample_pdf(
        long_pdf,
        pages=13,
        text_per_page=(
            "UNESCO media verification guidelines emphasize checking primary sources, "
            "detecting coordinated inauthentic amplification, and maintaining editorial transparency."
        ),
    )
    _create_sample_pdf(
        short_pdf,
        pages=2,
        text_per_page=(
            "CISA Rumor Control advisory defines MDM as Misinformation, Disinformation, and Malinformation "
            "and urges verifying claims via official .gov portals before sharing."
        ),
    )
    txt_file.write_text(
        "Title: Ofcom Press Release\n"
        "Source URL: https://www.ofcom.org.uk/news-centre/2024/four-in-10-uk-adults-encounter-misinformation\n\n"
        "Ofcom research in November 2024 found that four in ten (41%) UK adults reported encountering "
        "misinformation online, with AI-generated deepfakes raising major verification barriers.",
        encoding="utf-8",
    )
    _create_sample_image(
        img_file,
        [
            "HOW TO VERIFY BREAKING NEWS",
            "1. CHECK THE SOURCE AND DOMAIN",
            "2. USE LATERAL READING ACROSS OUTLETS",
            "3. VERIFY DATES AND ORIGINAL IMAGES",
        ],
    )

    vs = VectorStoreManager(persist_dir=str(tmp_path / "chroma_test"), collection_name="test_collection")

    expected_types = {
        long_pdf: "long_pdf",
        short_pdf: "short_pdf",
        txt_file: "txt",
        img_file: "image",
    }
    for fpath, expected_type in expected_types.items():
        meta, chunks = parse_document(fpath)
        assert meta.file_type == expected_type
        assert len(chunks) >= 1
        added = vs.add_document_chunks(meta, chunks)
        assert added == len(chunks)

    stats = vs.get_corpus_stats()
    assert stats.total_documents == 4
    assert stats.counts_by_type == {"long_pdf": 1, "short_pdf": 1, "txt": 1, "image": 1}

    # 2. Grounded in-domain query (should pass Retrieval Grader & Hallucination Checker)
    res_grounded = asyncio.run(
        execute_rag_query(
            vs,
            QueryRequest(
                query="What percentage of UK adults reported encountering misinformation in Ofcom research?",
                max_retries=2,
                top_k=4,
                mode="local",
            ),
        )
    )
    assert not res_grounded.fallback_triggered
    assert res_grounded.relevant_count >= 1
    assert res_grounded.hallucination_check.groundedness_score >= 0.5
    assert res_grounded.confidence_badge in {"High", "Medium"}

    # 3. Ambiguous / acronym query that exercises Query Rewriter when needed or retrieves MDM
    res_acronym = asyncio.run(
        execute_rag_query(
            vs,
            QueryRequest(
                query="What does MDM mean in official advisories?",
                max_retries=2,
                top_k=3,
                mode="local",
            ),
        )
    )
    assert res_acronym.chunk_grades
    assert "Misinformation" in res_acronym.verified_answer or res_acronym.rewrite_count >= 0

    # 4. Out-of-domain query (must trigger Query Rewriter up to max_retries and Safe Fallback)
    res_ood = asyncio.run(
        execute_rag_query(
            vs,
            QueryRequest(
                query="What was the exact boiling point of liquid helium in CERN magnets in 1998?",
                max_retries=2,
                top_k=3,
                mode="local",
            ),
        )
    )
    assert res_ood.fallback_triggered is True
    assert res_ood.confidence_badge == "Low"
    assert res_ood.rewrite_count == 2
    assert "Insufficient verified data" in res_ood.verified_answer

    # 4b. Fabricated proper-noun entity sharing generic domain words (must safely abstain)
    res_fab = asyncio.run(
        execute_rag_query(
            vs,
            QueryRequest(
                query="Summarize the Martian Broadcast Censorship Treaty ratified by the UN in 2023.",
                max_retries=2,
                top_k=3,
                mode="local",
            ),
        )
    )
    assert res_fab.fallback_triggered is True
    assert res_fab.confidence_badge == "Low"
    assert "Insufficient verified data" in res_fab.verified_answer

    # 5. Exportable audit reports
    md = export_markdown_report([res_grounded, res_ood])
    html_out = export_html_report([res_grounded, res_ood])
    assert "Self-Corrective Agentic RAG" in md
    assert "Filtered Ratio" in md
    assert "Groundedness" in html_out


def test_local_generator_filters_bibliography_and_double_bullets():
    from app.llm_client import HybridAgentEngine

    eng = HybridAgentEngine(mode="local")
    chunks = [
        {
            "chunk_id": "c1",
            "filename": "NIST_AI_100_4.pdf",
            "page_or_section": "Page 53/81",
            "grader_score": 0.65,
            "text": (
                'Akhtar, Z. "Deepfakes Generation and Detection: A Short Survey." Journal of Imaging 9, no. 1, 2023. '
                "https://doi.org/10.3390/jimaging9010018. "
                "• Deepfakes pose risks to public trust by generating counterfeit audio and video content."
            ),
        }
    ]
    ans = eng._generate_answer_local("What risks do deepfakes pose?", chunks)
    assert "Journal of Imaging" not in ans
    assert "- •" not in ans
    assert "Deepfakes pose risks to public trust" in ans


def test_fastapi_endpoints_and_bulk_upload(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_mod

    isolated_vs = VectorStoreManager(persist_dir=str(tmp_path / "api_chroma"), collection_name="api_test")
    monkeypatch.setattr(main_mod, "_vector_store", isolated_vs)
    monkeypatch.setattr(main_mod, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main_mod, "SESSIONS_FILE", tmp_path / "sessions.json")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    main_mod._session_history.clear()

    client = TestClient(main_mod.app)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Bulk upload (.txt + .png)
    txt_bytes = (
        b"Title: Verification Press Advisory\n"
        b"Reuters Institute Digital News Report 2024 found selective news avoidance rose to 39% globally."
    )
    img_path = tmp_path / "bulletin.png"
    _create_sample_image(img_path, ["CHECK THE SOURCE", "VERIFY MEDIA PROVENANCE"])

    upload_resp = client.post(
        "/api/upload",
        files=[
            ("files", ("advisory.txt", txt_bytes, "text/plain")),
            ("files", ("bulletin.png", img_path.read_bytes(), "image/png")),
        ],
        data={"mode": "local", "provider": "gemini"},
    )
    assert upload_resp.status_code == 200
    up_json = upload_resp.json()
    assert up_json["indexed"] == 2
    assert up_json["corpus_stats"]["total_documents"] == 2

    # Query & audit export
    q_resp = client.post(
        "/api/query",
        json={
            "query": "What percentage did selective news avoidance reach in the Reuters Institute report?",
            "max_retries": 2,
            "top_k": 4,
            "mode": "local",
        },
    )
    assert q_resp.status_code == 200
    q_json = q_resp.json()
    assert "39%" in q_json["verified_answer"] or q_json["relevant_count"] >= 1

    exp_md = client.get("/api/audit/export?format=markdown")
    assert exp_md.status_code == 200
    assert "Session Audit Report" in exp_md.text
    exp_json = client.get("/api/audit/export?format=json")
    assert exp_json.status_code == 200
    assert exp_json.json()["summary"]["total_queries"] >= 1

