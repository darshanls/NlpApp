"""Pydantic data contracts for ingestion, grading, verification, and audit export."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


FileType = Literal["long_pdf", "short_pdf", "txt", "image"]
GradeLabel = Literal["Relevant", "Irrelevant"]
ConfidenceLevel = Literal["High", "Medium", "Low"]
ClaimVerdict = Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"]
HallucinationStatus = Literal["PASS", "WARN", "FAIL"]


class DocumentMetadata(BaseModel):
    """Metadata describing an ingested document in the Vector DB."""

    doc_id: str
    filename: str
    file_type: FileType
    page_count: int = 1
    char_count: int = 0
    chunk_count: int = 0
    ocr_used: bool = False
    source_url: Optional[str] = None
    ingested_at: str


class CorpusStatsResponse(BaseModel):
    """Summary of all indexed documents and chunk distribution by file type."""

    total_documents: int
    total_chunks: int
    counts_by_type: dict[str, int]
    chunks_by_type: dict[str, int]
    documents: list[DocumentMetadata]


class UploadResultItem(BaseModel):
    """Per-file ingestion summary returned after upload or curated load."""

    filename: str
    status: Literal["indexed", "skipped", "error"]
    file_type: Optional[FileType] = None
    page_count: int = 0
    chunk_count: int = 0
    ocr_used: bool = False
    message: str = ""


class BulkUploadResponse(BaseModel):
    """Response returned from bulk upload or curated dataset ingestion."""

    processed: int
    indexed: int
    errors: int
    results: list[UploadResultItem]
    corpus_stats: CorpusStatsResponse


class ChunkGrade(BaseModel):
    """Retrieval Grader output for a single retrieved chunk."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: FileType
    page_or_section: str
    snippet: str
    full_text: str
    vector_score: float
    grade: GradeLabel
    grader_score: float
    reason: str
    iteration: int


class RewriteEvent(BaseModel):
    """Query Rewriter audit entry when retrieval fails to yield sufficient relevant chunks."""

    attempt: int
    previous_query: str
    rewritten_query: str
    reason: str
    trigger_node: str


class ClaimVerification(BaseModel):
    """Atomic claim verification result produced by the Hallucination Checker."""

    claim: str
    verdict: ClaimVerdict
    score: float
    supporting_chunk_id: Optional[str] = None
    rationale: str


class HallucinationCheckResult(BaseModel):
    """Overall groundedness verification summary before releasing final answer."""

    status: HallucinationStatus
    groundedness_score: float
    supported_count: int
    total_claims: int
    claims: list[ClaimVerification]
    summary: str


class StateTransition(BaseModel):
    """Real-time state transition step emitted during LangGraph execution."""

    step_index: int
    node: str
    label: str
    status: Literal["completed", "looped", "fallback", "passed", "flagged"]
    detail: str
    duration_ms: float
    timestamp: str


class CitationItem(BaseModel):
    """Structured source citation for the Verified Final Answer."""

    chunk_id: str
    filename: str
    file_type: FileType
    page_or_section: str
    grader_score: float
    excerpt: str


class QueryRequest(BaseModel):
    """User query and self-correction configuration."""

    query: str = Field(..., min_length=2, max_length=2000)
    max_retries: int = Field(default=2, ge=1, le=3)
    top_k: int = Field(default=6, ge=2, le=15)
    mode: Literal["auto", "cloud", "local"] = "auto"
    provider: Literal["gemini", "openai", "groq"] = "gemini"
    model: Optional[str] = None
    api_key: Optional[str] = None


class QueryResponse(BaseModel):
    """Complete two-column UI + audit response from the Self-Corrective Agentic RAG."""

    session_id: str
    timestamp: str
    original_query: str
    final_query: str
    verified_answer: str
    confidence_badge: ConfidenceLevel
    confidence_reason: str
    fallback_triggered: bool
    execution_mode: str
    total_duration_ms: float
    rewrite_count: int
    rewrite_history: list[RewriteEvent]
    chunk_grades: list[ChunkGrade]
    relevant_count: int
    irrelevant_count: int
    filtered_ratio: float
    hallucination_check: HallucinationCheckResult
    state_transitions: list[StateTransition]
    citations: list[CitationItem]
