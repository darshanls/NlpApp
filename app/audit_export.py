"""Exportable session audit report generator (JSON, Markdown, and print-ready HTML)."""

from __future__ import annotations

import html
from typing import Iterable

from app.schemas import QueryResponse


def build_session_summary(sessions: list[QueryResponse]) -> dict:
    """Compute aggregate audit statistics across one or more query sessions."""
    if not sessions:
        return {
            "total_queries": 0,
            "total_rewrites": 0,
            "avg_rewrite_frequency": 0.0,
            "avg_filtered_chunk_ratio": 0.0,
            "avg_groundedness_score": 0.0,
            "fallback_count": 0,
        }

    total_rewrites = sum(s.rewrite_count for s in sessions)
    avg_filtered = sum(s.filtered_ratio for s in sessions) / len(sessions)
    avg_grounded = sum(s.hallucination_check.groundedness_score for s in sessions) / len(sessions)
    fallbacks = sum(1 for s in sessions if s.fallback_triggered)
    return {
        "total_queries": len(sessions),
        "total_rewrites": total_rewrites,
        "avg_rewrite_frequency": round(total_rewrites / len(sessions), 4),
        "avg_filtered_chunk_ratio": round(avg_filtered, 4),
        "avg_groundedness_score": round(avg_grounded, 4),
        "fallback_count": fallbacks,
    }


def export_markdown_report(sessions: Iterable[QueryResponse]) -> str:
    """Render detailed Markdown audit log with rewrite frequency, filtered chunk ratio, and groundedness scores."""
    items = list(sessions)
    agg = build_session_summary(items)
    lines = [
        "# Self-Corrective Agentic RAG — Session Audit Report",
        "",
        "## Aggregate Session Metrics",
        f"- **Total Queries Audited:** {agg['total_queries']}",
        f"- **Total Query Rewrites:** {agg['total_rewrites']} (Avg frequency: {agg['avg_rewrite_frequency']:.2f} rewrites/query)",
        f"- **Average Filtered Chunk Ratio (Irrelevant / Total):** {agg['avg_filtered_chunk_ratio'] * 100:.1f}%",
        f"- **Average Groundedness Score:** {agg['avg_groundedness_score']:.2f}",
        f"- **Safe Abstention Fallbacks Triggered:** {agg['fallback_count']}",
        "",
    ]

    for idx, s in enumerate(items, start=1):
        lines.extend(
            [
                f"---",
                f"## Query #{idx} (`{s.session_id}`)",
                f"- **Timestamp (UTC):** {s.timestamp}",
                f"- **Execution Engine:** {s.execution_mode}",
                f"- **Original Query:** {s.original_query}",
                f"- **Final Query Used:** {s.final_query}",
                f"- **Confidence Badge:** `{s.confidence_badge}` — {s.confidence_reason}",
                f"- **Latency:** {s.total_duration_ms:.1f} ms",
                f"- **Rewrite Frequency:** {s.rewrite_count} rewrite(s)",
                f"- **Chunk Filtering:** {s.relevant_count} Relevant / {s.irrelevant_count} Irrelevant "
                f"(Filtered Ratio: {s.filtered_ratio * 100:.1f}%)",
                f"- **Hallucination Check:** `{s.hallucination_check.status}` "
                f"(Groundedness: {s.hallucination_check.groundedness_score:.2f}, "
                f"{s.hallucination_check.supported_count}/{s.hallucination_check.total_claims} claims supported)",
                "",
                "### Verified Final Answer",
                s.verified_answer,
                "",
            ]
        )
        if s.rewrite_history:
            lines.append("### Query Rewrite Trace")
            for rw in s.rewrite_history:
                lines.append(
                    f"- **Attempt {rw.attempt}** (from `{rw.trigger_node}`): "
                    f"`{rw.previous_query}` -> `{rw.rewritten_query}` (*{rw.reason}*)"
                )
            lines.append("")

        lines.append("### Retrieval Grader Log")
        lines.append("| Iter | Chunk ID | Source File | Type | Vector Sim | Grader Score | Grade | Reason |")
        lines.append("|---:|---|---|---|---:|---:|---|---|")
        for cg in s.chunk_grades:
            reason_clean = cg.reason.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {cg.iteration} | `{cg.chunk_id}` | {cg.filename} ({cg.page_or_section}) | "
                f"`{cg.file_type}` | {cg.vector_score:.3f} | {cg.grader_score:.3f} | "
                f"**{cg.grade}** | {reason_clean} |"
            )
        lines.append("")

        if s.hallucination_check.claims:
            lines.append("### Claim-Level Groundedness Audit")
            for cl in s.hallucination_check.claims:
                lines.append(
                    f"- **[{cl.verdict}]** {cl.claim} "
                    f"*(Evidence: `{cl.supporting_chunk_id or 'N/A'}`, {cl.rationale})*"
                )
            lines.append("")

    return "\n".join(lines)


def export_html_report(sessions: Iterable[QueryResponse]) -> str:
    """Render a standalone styled HTML audit report suitable for viewing or printing to PDF."""
    items = list(sessions)
    agg = build_session_summary(items)
    sections_html: list[str] = []

    for idx, s in enumerate(items, start=1):
        badge_cls = s.confidence_badge.lower()
        rw_rows = "".join(
            f"<li><strong>Attempt {rw.attempt}</strong> ({html.escape(rw.trigger_node)}): "
            f"<code>{html.escape(rw.previous_query)}</code> &rarr; <code>{html.escape(rw.rewritten_query)}</code> "
            f"<em>({html.escape(rw.reason)})</em></li>"
            for rw in s.rewrite_history
        )
        grade_rows = "".join(
            f"<tr>"
            f"<td>{cg.iteration}</td>"
            f"<td><code>{html.escape(cg.chunk_id)}</code></td>"
            f"<td>{html.escape(cg.filename)}<br><small>{html.escape(cg.page_or_section)}</small></td>"
            f"<td>{html.escape(cg.file_type)}</td>"
            f"<td>{cg.vector_score:.3f}</td>"
            f"<td>{cg.grader_score:.3f}</td>"
            f"<td class='grade-{cg.grade.lower()}'>{html.escape(cg.grade)}</td>"
            f"<td>{html.escape(cg.reason)}</td>"
            f"</tr>"
            for cg in s.chunk_grades
        )
        claim_rows = "".join(
            f"<li><span class='verdict'>{html.escape(cl.verdict)}</span> "
            f"{html.escape(cl.claim)} <small>({html.escape(cl.rationale)})</small></li>"
            for cl in s.hallucination_check.claims
        )
        sections_html.append(
            f"""
            <section class="card">
              <div class="card-head">
                <h2>Query #{idx}: {html.escape(s.original_query)}</h2>
                <span class="badge badge-{badge_cls}">{html.escape(s.confidence_badge)} Confidence</span>
              </div>
              <p class="meta">
                Session: <code>{html.escape(s.session_id)}</code> |
                Engine: {html.escape(s.execution_mode)} |
                Rewrites: <strong>{s.rewrite_count}</strong> |
                Filtered Ratio: <strong>{s.filtered_ratio * 100:.1f}%</strong> |
                Groundedness: <strong>{s.hallucination_check.groundedness_score:.2f}</strong> ({html.escape(s.hallucination_check.status)}) |
                Latency: {s.total_duration_ms:.1f} ms
              </p>
              <h3>Verified Final Answer</h3>
              <div class="answer">{html.escape(s.verified_answer).replace(chr(10), '<br>')}</div>
              {"<h3>Query Rewrites</h3><ul>" + rw_rows + "</ul>" if rw_rows else ""}
              <h3>Retrieval Grader Audit</h3>
              <table>
                <thead><tr><th>Iter</th><th>Chunk</th><th>Source</th><th>Type</th><th>Vec</th><th>Grader</th><th>Grade</th><th>Reason</th></tr></thead>
                <tbody>{grade_rows}</tbody>
              </table>
              {"<h3>Hallucination Check Claims</h3><ul>" + claim_rows + "</ul>" if claim_rows else ""}
            </section>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Self-Corrective Agentic RAG Audit Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 28px; color: #1e293b; background: #f8fafc; }}
  h1 {{ margin-bottom: 6px; color: #0f172a; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; }}
  .kpi small {{ color: #64748b; display: block; font-size: 12px; }}
  .kpi strong {{ font-size: 20px; color: #0f172a; }}
  .card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 18px; margin-bottom: 20px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; }}
  .meta {{ color: #475569; font-size: 13px; }}
  .answer {{ background: #f1f5f9; padding: 12px; border-left: 4px solid #2563eb; border-radius: 4px; line-height: 1.5; }}
  .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge-high {{ background: #dcfce7; color: #166534; }}
  .badge-medium {{ background: #fef9c3; color: #854d0e; }}
  .badge-low {{ background: #fee2e2; color: #991b1b; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 12.5px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #f8fafc; }}
  .grade-relevant {{ color: #15803d; font-weight: 700; }}
  .grade-irrelevant {{ color: #b91c1c; font-weight: 700; }}
  .verdict {{ font-weight: 700; font-size: 11px; background: #e2e8f0; padding: 2px 6px; border-radius: 4px; }}
</style>
</head>
<body>
  <h1>Self-Corrective Agentic RAG — Session Audit Report</h1>
  <p>Domain: News &amp; Media Verification (Assignment 1 &ndash; GS-5)</p>
  <div class="kpi-grid">
    <div class="kpi"><small>Queries Audited</small><strong>{agg['total_queries']}</strong></div>
    <div class="kpi"><small>Total Rewrites</small><strong>{agg['total_rewrites']}</strong></div>
    <div class="kpi"><small>Avg Rewrite Freq</small><strong>{agg['avg_rewrite_frequency']:.2f}</strong></div>
    <div class="kpi"><small>Avg Filtered Ratio</small><strong>{agg['avg_filtered_chunk_ratio'] * 100:.1f}%</strong></div>
    <div class="kpi"><small>Avg Groundedness</small><strong>{agg['avg_groundedness_score']:.2f}</strong></div>
  </div>
  {''.join(sections_html)}
</body>
</html>"""
