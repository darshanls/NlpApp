"""LangGraph Self-Corrective Agentic RAG State Machine (CRAG & Self-RAG Inspired)."""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import (
    GROUNDEDNESS_THRESHOLD,
    MIN_RELEVANT_CHUNKS,
    RELEVANCE_SCORE_THRESHOLD,
)
from app.llm_client import HybridAgentEngine
from app.schemas import (
    ChunkGrade,
    CitationItem,
    ConfidenceLevel,
    HallucinationCheckResult,
    QueryRequest,
    QueryResponse,
    RewriteEvent,
    StateTransition,
)
from app.vector_store import VectorStoreManager


class AgentRAGState(TypedDict, total=False):
    """Mutable graph state tracked across LangGraph nodes."""

    session_id: str
    original_query: str
    current_query: str
    max_retries: int
    top_k: int
    retry_count: int
    generation_attempts: int
    previous_queries: list[str]
    retrieved_chunks: list[dict[str, Any]]
    all_chunk_grades: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]
    rewrite_history: list[dict[str, Any]]
    draft_answer: str
    hallucination_result: dict[str, Any]
    final_answer: str
    confidence_badge: ConfidenceLevel
    confidence_reason: str
    fallback_triggered: bool
    state_transitions: list[dict[str, Any]]
    next_route: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_transition(
    step_index: int,
    node: str,
    label: str,
    status: str,
    detail: str,
    duration_ms: float,
) -> dict[str, Any]:
    return {
        "step_index": step_index,
        "node": node,
        "label": label,
        "status": status,
        "detail": detail,
        "duration_ms": round(duration_ms, 2),
        "timestamp": _now_iso(),
    }


def build_rag_graph(vector_store: VectorStoreManager, engine: HybridAgentEngine):
    """Compile a LangGraph StateGraph implementing Retrieve -> Grade -> Rewrite -> Generate -> Verify."""

    async def retrieve_node(state: AgentRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        query = state["current_query"]
        top_k = state["top_k"]
        iteration = state.get("retry_count", 0) + 1
        chunks = vector_store.search(query, top_k=top_k)
        dt = (time.perf_counter() - t0) * 1000.0

        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="retrieve",
                label="Vector Retrieval",
                status="completed",
                detail=f"Iter {iteration}: Retrieved {len(chunks)} chunks for '{query[:72]}'.",
                duration_ms=dt,
            )
        )
        return {
            "retrieved_chunks": chunks,
            "state_transitions": transitions,
        }

    async def grade_documents_node(state: AgentRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        iteration = state.get("retry_count", 0) + 1
        retrieved = state.get("retrieved_chunks", [])
        graded = await engine.grade_chunks(
            state["current_query"],
            retrieved,
            original_query=state["original_query"],
        )
        dt = (time.perf_counter() - t0) * 1000.0

        all_grades = list(state.get("all_chunk_grades", []))
        rel_map: dict[str, dict[str, Any]] = {
            c["chunk_id"]: c for c in state.get("relevant_chunks", [])
        }

        rel_now = 0
        for g in graded:
            rec = {
                "chunk_id": g["chunk_id"],
                "doc_id": g["doc_id"],
                "filename": g["filename"],
                "file_type": g["file_type"],
                "page_or_section": g["page_or_section"],
                "snippet": g["text"][:260] + ("..." if len(g["text"]) > 260 else ""),
                "full_text": g["text"],
                "vector_score": g["vector_score"],
                "grade": g["grade"],
                "grader_score": g["grader_score"],
                "reason": g["reason"],
                "iteration": iteration,
            }
            all_grades.append(rec)
            if g["grade"] == "Relevant":
                rel_now += 1
                prev = rel_map.get(g["chunk_id"])
                if not prev or g["grader_score"] > prev["grader_score"]:
                    rel_map[g["chunk_id"]] = g

        merged_relevant = sorted(rel_map.values(), key=lambda x: x["grader_score"], reverse=True)
        irrel_now = len(graded) - rel_now

        # Determine routing: sufficient evidence?
        has_enough = len(merged_relevant) >= MIN_RELEVANT_CHUNKS and (
            len(merged_relevant) >= 2
            or (merged_relevant and merged_relevant[0]["grader_score"] >= max(RELEVANCE_SCORE_THRESHOLD, 0.53))
        )

        if has_enough:
            route = "generate"
            status = "passed"
            detail = f"Iter {iteration}: {rel_now} Relevant, {irrel_now} Irrelevant filtered -> Proceeding to Generate."
        elif state.get("retry_count", 0) < state["max_retries"]:
            route = "rewrite_query"
            status = "looped"
            detail = (
                f"Iter {iteration}: Only {rel_now} Relevant ({irrel_now} noise) -> "
                f"Triggering Query Rewriter ({state.get('retry_count', 0) + 1}/{state['max_retries']})."
            )
        elif merged_relevant:
            # Retries exhausted, but we do have at least 1 borderline relevant chunk
            route = "generate"
            status = "flagged"
            detail = f"Iter {iteration}: Retries exhausted with {len(merged_relevant)} weak/borderline chunk(s) -> Generating cautiously."
        else:
            route = "safe_fallback"
            status = "fallback"
            detail = f"Iter {iteration}: 0 Relevant chunks after {state.get('retry_count', 0)} rewrites -> Routing to Safe Fallback."

        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="grade_documents",
                label="Node 1: Retrieval Grader",
                status=status,
                detail=detail,
                duration_ms=dt,
            )
        )
        return {
            "all_chunk_grades": all_grades,
            "relevant_chunks": merged_relevant,
            "state_transitions": transitions,
            "next_route": route,
        }

    async def rewrite_query_node(state: AgentRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        attempt = state.get("retry_count", 0) + 1
        prev_queries = list(state.get("previous_queries", [state["original_query"]]))
        failed_chunks = [c for c in state.get("all_chunk_grades", []) if c["grade"] == "Irrelevant"]
        trigger_node = "check_hallucinations" if state.get("generation_attempts", 0) > 0 else "grade_documents"

        rewritten, reason = await engine.rewrite_query(
            original_query=state["original_query"],
            current_query=state["current_query"],
            attempt=attempt,
            previous_queries=prev_queries,
            failed_chunks=failed_chunks,
        )
        dt = (time.perf_counter() - t0) * 1000.0

        prev_queries.append(rewritten)
        rewrites = list(state.get("rewrite_history", []))
        rewrites.append(
            {
                "attempt": attempt,
                "previous_query": state["current_query"],
                "rewritten_query": rewritten,
                "reason": reason,
                "trigger_node": trigger_node,
            }
        )

        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="rewrite_query",
                label="Node 2: Query Rewriter",
                status="looped",
                detail=f"Retry {attempt}/{state['max_retries']}: Rewrote to '{rewritten[:72]}' ({reason})",
                duration_ms=dt,
            )
        )
        return {
            "current_query": rewritten,
            "retry_count": attempt,
            "previous_queries": prev_queries,
            "rewrite_history": rewrites,
            "state_transitions": transitions,
        }

    async def generate_node(state: AgentRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        gen_attempts = state.get("generation_attempts", 0)
        strict_retry = gen_attempts > 0
        draft = await engine.generate_answer(
            original_query=state["original_query"],
            relevant_chunks=state.get("relevant_chunks", []),
            strict_retry=strict_retry,
        )
        dt = (time.perf_counter() - t0) * 1000.0

        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="generate",
                label="Grounded Generator",
                status="completed",
                detail=f"Synthesized cited draft #{gen_attempts + 1} from {len(state.get('relevant_chunks', []))} relevant chunks.",
                duration_ms=dt,
            )
        )
        return {
            "draft_answer": draft,
            "generation_attempts": gen_attempts + 1,
            "state_transitions": transitions,
        }

    async def check_hallucinations_node(state: AgentRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        relevant = state.get("relevant_chunks", [])
        check = await engine.check_hallucinations(state.get("draft_answer", ""), relevant)
        dt = (time.perf_counter() - t0) * 1000.0

        score = float(check.get("groundedness_score", 0.0))
        if score >= GROUNDEDNESS_THRESHOLD:
            route = "finalize"
            status = "passed"
            detail = f"PASS: Groundedness {score:.2f} ({check['supported_count']}/{check['total_claims']} claims verified)."
        elif state.get("generation_attempts", 1) < 2 and engine.active_mode == "cloud":
            route = "generate"
            status = "flagged"
            detail = f"WARN: Groundedness {score:.2f} < {GROUNDEDNESS_THRESHOLD:.2f} -> Regenerating strictly from evidence."
        elif state.get("retry_count", 0) < state["max_retries"]:
            route = "rewrite_query"
            status = "looped"
            detail = f"Low groundedness ({score:.2f}) -> Rewriting query for stronger evidence."
        elif score < 0.45:
            route = "safe_fallback"
            status = "fallback"
            detail = f"FAIL: Groundedness {score:.2f} below safety floor (0.45) -> Routing to Safe Fallback."
        else:
            route = "finalize"
            status = "flagged"
            detail = f"WARN: Groundedness {score:.2f}; returning answer with downgraded confidence badge."

        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="check_hallucinations",
                label="Node 3: Hallucination Checker",
                status=status,
                detail=detail,
                duration_ms=dt,
            )
        )
        return {
            "hallucination_result": check,
            "state_transitions": transitions,
            "next_route": route,
        }

    async def safe_fallback_node(state: AgentRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rewrites = state.get("rewrite_history", [])
        tried_count = 1 + len(rewrites)
        msg = (
            "Insufficient verified data in the indexed News & Media Verification corpus to answer this query reliably.\n\n"
            f"- **Self-Correction Outcome:** Executed {tried_count} retrieval pass(es) across all indexed documents "
            "(long PDFs, short PDFs, press texts, and OCR-processed images), but the Retrieval Grader or "
            "Hallucination Checker could not verify sufficient supporting evidence above the groundedness threshold.\n"
            "- **Action Taken:** Abstained from generating unverified claims to prevent hallucination. "
            "Try uploading additional domain documents or narrowing your query to topics covered in the curated corpus."
        )
        hall = state.get("hallucination_result") or {
            "status": "FAIL",
            "groundedness_score": 0.0,
            "supported_count": 0,
            "total_claims": 0,
            "claims": [],
            "summary": "Safe abstention triggered: no verified chunks met relevance/groundedness thresholds.",
        }
        dt = (time.perf_counter() - t0) * 1000.0
        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="safe_fallback",
                label="Safe Abstention Fallback",
                status="fallback",
                detail="Returned safe insufficient-data response instead of risking hallucination.",
                duration_ms=dt,
            )
        )
        return {
            "final_answer": msg,
            "hallucination_result": hall,
            "confidence_badge": "Low",
            "confidence_reason": "Abstained due to insufficient relevant evidence or failed groundedness threshold.",
            "fallback_triggered": True,
            "state_transitions": transitions,
        }

    async def finalize_node(state: AgentRAGState) -> dict[str, Any]:
        import re

        t0 = time.perf_counter()
        relevant = state.get("relevant_chunks", [])
        hall = state.get("hallucination_result", {})
        grounded = float(hall.get("groundedness_score", 0.0))
        rewrites = len(state.get("rewrite_history", []))
        avg_grader = sum(c["grader_score"] for c in relevant) / max(len(relevant), 1)
        answer_text = state.get("draft_answer", "")

        # Premise Consistency Guard: detect unverified quantitative claims in user query (e.g. "98%")
        combined_evidence = " ".join(c["text"].lower() for c in relevant)
        query_pct_nums = re.findall(r"\b\d+(?:\.\d+)?%|\b\d+\s+(?:million|billion)\b", state["original_query"].lower())
        unverified_premises = [qval for qval in query_pct_nums if qval not in combined_evidence]

        if unverified_premises:
            badge: ConfidenceLevel = "Low"
            reason = (
                f"Premise mismatch: query cites {', '.join(unverified_premises)}, which is NOT supported by retrieved corpus."
            )
            answer_text = (
                f"**Premise Verification Alert:** The query premise citing `{', '.join(unverified_premises)}` "
                "is not substantiated by any retrieved document in the corpus. "
                "Verified evidence from the corpus states only:\n\n" + answer_text
            )
        elif grounded >= 0.85 and len(relevant) >= 2 and avg_grader >= 0.56 and rewrites <= 1:
            badge = "High"
            reason = (
                f"Groundedness {grounded:.2f} across {len(relevant)} verified chunks "
                f"(avg relevance {avg_grader:.2f}, rewrites={rewrites})."
            )
        elif grounded >= 0.65 and len(relevant) >= 1 and avg_grader >= 0.48:
            badge = "Medium"
            reason = (
                f"Moderate support: groundedness {grounded:.2f}, {len(relevant)} relevant chunk(s), "
                f"avg relevance {avg_grader:.2f}, rewrites={rewrites}."
            )
        else:
            badge = "Low"
            reason = (
                f"Limited grounding ({grounded:.2f}) or weak chunk relevance ({avg_grader:.2f}); verify citations manually."
            )

        dt = (time.perf_counter() - t0) * 1000.0
        transitions = list(state.get("state_transitions", []))
        transitions.append(
            _make_transition(
                step_index=len(transitions) + 1,
                node="finalize",
                label="Verified Output",
                status="passed" if badge in {"High", "Medium"} else "flagged",
                detail=f"Confidence={badge} | Groundedness={grounded:.2f} | Rewrites={rewrites}.",
                duration_ms=dt,
            )
        )
        return {
            "final_answer": answer_text,
            "confidence_badge": badge,
            "confidence_reason": reason,
            "fallback_triggered": False,
            "state_transitions": transitions,
        }

    def route_after_grading(state: AgentRAGState) -> str:
        return state.get("next_route", "safe_fallback")

    def route_after_hallucination(state: AgentRAGState) -> str:
        return state.get("next_route", "finalize")

    graph = StateGraph(AgentRAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("check_hallucinations", check_hallucinations_node)
    graph.add_node("safe_fallback", safe_fallback_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "safe_fallback": "safe_fallback",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", "check_hallucinations")
    graph.add_conditional_edges(
        "check_hallucinations",
        route_after_hallucination,
        {
            "finalize": "finalize",
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "safe_fallback": "safe_fallback",
        },
    )
    graph.add_edge("safe_fallback", END)
    graph.add_edge("finalize", END)

    return graph.compile()


def _assemble_response(state: AgentRAGState, engine: HybridAgentEngine, total_ms: float) -> QueryResponse:
    chunk_grades = [ChunkGrade(**c) for c in state.get("all_chunk_grades", [])]
    rel_count = sum(1 for c in chunk_grades if c.grade == "Relevant")
    irrel_count = len(chunk_grades) - rel_count
    filtered_ratio = round(irrel_count / len(chunk_grades), 4) if chunk_grades else 0.0

    citations = [
        CitationItem(
            chunk_id=c["chunk_id"],
            filename=c["filename"],
            file_type=c["file_type"],
            page_or_section=c["page_or_section"],
            grader_score=c["grader_score"],
            excerpt=c["text"][:240] + ("..." if len(c["text"]) > 240 else ""),
        )
        for c in state.get("relevant_chunks", [])[:8]
    ]

    hall_raw = state.get("hallucination_result", {})
    hall = HallucinationCheckResult(
        status=hall_raw.get("status", "FAIL"),
        groundedness_score=float(hall_raw.get("groundedness_score", 0.0)),
        supported_count=int(hall_raw.get("supported_count", 0)),
        total_claims=int(hall_raw.get("total_claims", 0)),
        claims=hall_raw.get("claims", []),
        summary=hall_raw.get("summary", ""),
    )

    return QueryResponse(
        session_id=state["session_id"],
        timestamp=_now_iso(),
        original_query=state["original_query"],
        final_query=state["current_query"],
        verified_answer=state.get("final_answer", ""),
        confidence_badge=state.get("confidence_badge", "Low"),
        confidence_reason=state.get("confidence_reason", ""),
        fallback_triggered=bool(state.get("fallback_triggered", False)),
        execution_mode=engine.execution_label,
        total_duration_ms=round(total_ms, 2),
        rewrite_count=len(state.get("rewrite_history", [])),
        rewrite_history=[RewriteEvent(**r) for r in state.get("rewrite_history", [])],
        chunk_grades=chunk_grades,
        relevant_count=rel_count,
        irrelevant_count=irrel_count,
        filtered_ratio=filtered_ratio,
        hallucination_check=hall,
        state_transitions=[StateTransition(**t) for t in state.get("state_transitions", [])],
        citations=citations,
    )


def _initial_state(req: QueryRequest) -> AgentRAGState:
    return {
        "session_id": str(uuid.uuid4())[:12],
        "original_query": req.query.strip(),
        "current_query": req.query.strip(),
        "max_retries": req.max_retries,
        "top_k": req.top_k,
        "retry_count": 0,
        "generation_attempts": 0,
        "previous_queries": [req.query.strip()],
        "retrieved_chunks": [],
        "all_chunk_grades": [],
        "relevant_chunks": [],
        "rewrite_history": [],
        "draft_answer": "",
        "hallucination_result": {},
        "final_answer": "",
        "confidence_badge": "Low",
        "confidence_reason": "",
        "fallback_triggered": False,
        "state_transitions": [],
        "next_route": "",
    }


async def execute_rag_query(
    vector_store: VectorStoreManager,
    req: QueryRequest,
) -> QueryResponse:
    """Execute the compiled Self-Corrective Agentic RAG graph synchronously/async and return QueryResponse."""
    engine = HybridAgentEngine(
        mode=req.mode,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
    )
    compiled = build_rag_graph(vector_store, engine)
    state = _initial_state(req)
    t0 = time.perf_counter()
    final_state = await compiled.ainvoke(state)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return _assemble_response(final_state, engine, total_ms)


async def stream_rag_query(
    vector_store: VectorStoreManager,
    req: QueryRequest,
) -> AsyncGenerator[dict[str, Any], None]:
    """Stream real-time node transitions via LangGraph astream(stream_mode='updates') for SSE UI."""
    engine = HybridAgentEngine(
        mode=req.mode,
        provider=req.provider,
        model=req.model,
        api_key=req.api_key,
    )
    compiled = build_rag_graph(vector_store, engine)
    state = _initial_state(req)
    merged_state: dict[str, Any] = dict(state)
    t0 = time.perf_counter()

    yield {
        "event": "start",
        "data": {
            "session_id": state["session_id"],
            "query": state["original_query"],
            "execution_mode": engine.execution_label,
            "max_retries": req.max_retries,
        },
    }

    async for update in compiled.astream(state, stream_mode="updates"):
        for node_name, node_delta in update.items():
            merged_state.update(node_delta)
            transitions = merged_state.get("state_transitions", [])
            latest_transition = transitions[-1] if transitions else None
            yield {
                "event": "transition",
                "data": {
                    "node": node_name,
                    "transition": latest_transition,
                    "retry_count": merged_state.get("retry_count", 0),
                    "current_query": merged_state.get("current_query", ""),
                    "relevant_count": len(merged_state.get("relevant_chunks", [])),
                },
            }

    total_ms = (time.perf_counter() - t0) * 1000.0
    result = _assemble_response(merged_state, engine, total_ms)  # type: ignore[arg-type]
    yield {
        "event": "complete",
        "data": result.model_dump(),
    }
