const els = {
  engineStatusPill: document.getElementById("engineStatusPill"),
  dropZone: document.getElementById("dropZone"),
  fileInput: document.getElementById("fileInput"),
  uploadFeedback: document.getElementById("uploadFeedback"),
  loadCuratedBtn: document.getElementById("loadCuratedBtn"),
  clearCorpusBtn: document.getElementById("clearCorpusBtn"),
  statLongPdf: document.getElementById("statLongPdf"),
  statShortPdf: document.getElementById("statShortPdf"),
  statTxt: document.getElementById("statTxt"),
  statImage: document.getElementById("statImage"),
  statChunks: document.getElementById("statChunks"),
  docCountSummary: document.getElementById("docCountSummary"),
  documentList: document.getElementById("documentList"),
  queryForm: document.getElementById("queryForm"),
  queryInput: document.getElementById("queryInput"),
  runQueryBtn: document.getElementById("runQueryBtn"),
  maxRetriesInput: document.getElementById("maxRetriesInput"),
  maxRetriesVal: document.getElementById("maxRetriesVal"),
  topKInput: document.getElementById("topKInput"),
  topKVal: document.getElementById("topKVal"),
  modeSelect: document.getElementById("modeSelect"),
  providerSelect: document.getElementById("providerSelect"),
  apiKeyInput: document.getElementById("apiKeyInput"),
  modelInput: document.getElementById("modelInput"),
  liveStatusText: document.getElementById("liveStatusText"),
  transitionTimeline: document.getElementById("transitionTimeline"),
  confidenceBadge: document.getElementById("confidenceBadge"),
  confidenceReason: document.getElementById("confidenceReason"),
  groundednessPct: document.getElementById("groundednessPct"),
  groundednessFill: document.getElementById("groundednessFill"),
  verifiedAnswerBody: document.getElementById("verifiedAnswerBody"),
  citationsList: document.getElementById("citationsList"),
  sessionIdTag: document.getElementById("sessionIdTag"),
  kpiRewrites: document.getElementById("kpiRewrites"),
  kpiRelevant: document.getElementById("kpiRelevant"),
  kpiIrrelevant: document.getElementById("kpiIrrelevant"),
  kpiFiltered: document.getElementById("kpiFiltered"),
  kpiHallucination: document.getElementById("kpiHallucination"),
  rewriteLog: document.getElementById("rewriteLog"),
  chunkGradesList: document.getElementById("chunkGradesList"),
  hallucinationClaimsList: document.getElementById("hallucinationClaimsList"),
  exportMdBtn: document.getElementById("exportMdBtn"),
  exportJsonBtn: document.getElementById("exportJsonBtn"),
  exportHtmlBtn: document.getElementById("exportHtmlBtn"),
};

let lastSessionId = null;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showUploadFeedback(msg, isError = false) {
  els.uploadFeedback.textContent = msg;
  els.uploadFeedback.classList.remove("hidden");
  els.uploadFeedback.style.background = isError ? "#fef2f2" : "#eff6ff";
  els.uploadFeedback.style.borderColor = isError ? "#fecaca" : "#bfdbfe";
  els.uploadFeedback.style.color = isError ? "#991b1b" : "#1e40af";
}

function renderCorpusStats(stats) {
  const counts = stats.counts_by_type || {};
  els.statLongPdf.textContent = counts.long_pdf || 0;
  els.statShortPdf.textContent = counts.short_pdf || 0;
  els.statTxt.textContent = counts.txt || 0;
  els.statImage.textContent = counts.image || 0;
  els.statChunks.textContent = stats.total_chunks || 0;
  els.docCountSummary.textContent = stats.total_documents || 0;

  if (!stats.documents || stats.documents.length === 0) {
    els.documentList.innerHTML = `<div class="empty-state-sm">No documents indexed yet. Upload files or click "Load Curated Dataset".</div>`;
    return;
  }

  els.documentList.innerHTML = stats.documents
    .map(
      (doc) => `
      <div class="doc-item">
        <div>
          <span class="type-pill type-${escapeHtml(doc.file_type)}">${escapeHtml(doc.file_type)}</span>
          <strong>${escapeHtml(doc.filename)}</strong>
          <span style="color:#64748b;">(${doc.page_count}p, ${doc.chunk_count} chunks${doc.ocr_used ? ", OCR" : ""})</span>
        </div>
        <button type="button" class="btn btn-ghost btn-sm delete-doc-btn" data-filename="${escapeHtml(doc.filename)}">Remove</button>
      </div>`
    )
    .join("");
}

els.documentList.addEventListener("click", async (e) => {
  const btn = e.target.closest(".delete-doc-btn");
  if (!btn) return;
  const filename = btn.dataset.filename;
  if (!filename) return;
  const res = await fetch(`/api/corpus/${encodeURIComponent(filename)}`, { method: "DELETE" });
  if (res.ok) {
    const data = await res.json();
    renderCorpusStats(data.corpus_stats);
    showUploadFeedback(`Removed '${filename}' (${data.deleted_chunks} chunks).`);
  }
});

async function refreshHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    renderCorpusStats(data.corpus);
    const activeCloud = Object.entries(data.providers)
      .filter(([, v]) => v.configured)
      .map(([k]) => k.toUpperCase());
    els.engineStatusPill.textContent =
      activeCloud.length > 0
        ? `Ready • Cloud (${activeCloud.join("/")}) + Local NLI`
        : "Ready • Local Hybrid NLI Engine (Offline)";
  } catch (err) {
    els.engineStatusPill.textContent = "Backend unreachable";
  }
}

async function uploadFiles(fileList) {
  if (!fileList || fileList.length === 0) return;
  const form = new FormData();
  for (const f of fileList) {
    form.append("files", f);
  }
  form.append("mode", els.modeSelect.value);
  form.append("provider", els.providerSelect.value);
  if (els.modelInput.value.trim()) form.append("model", els.modelInput.value.trim());
  if (els.apiKeyInput.value.trim()) form.append("api_key", els.apiKeyInput.value.trim());

  showUploadFeedback(`Uploading and indexing ${fileList.length} file(s) (running PDF/OCR extraction + embeddings)...`);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    renderCorpusStats(data.corpus_stats);
    showUploadFeedback(`Processed ${data.processed} file(s): ${data.indexed} indexed, ${data.errors} error(s).`);
  } catch (err) {
    showUploadFeedback(`Upload error: ${err.message}`, true);
  }
}

function resetStateGraph() {
  document.querySelectorAll(".graph-node").forEach((n) => {
    n.classList.remove("active", "completed", "passed", "looped", "flagged", "fallback");
  });
  els.transitionTimeline.innerHTML = "";
}

function updateGraphNode(nodeName, status) {
  document.querySelectorAll(".graph-node.active").forEach((n) => n.classList.remove("active"));
  const target = document.querySelector(`.graph-node[data-node="${nodeName}"]`);
  if (target) {
    target.classList.remove("completed", "passed", "looped", "flagged", "fallback");
    target.classList.add(status || "completed");
  }
}

function appendTransitionItem(tr) {
  if (!tr) return;
  const div = document.createElement("div");
  div.className = `timeline-item ${tr.status || "completed"}`;
  div.innerHTML = `
    <div><strong>#${tr.step_index} ${escapeHtml(tr.label)}</strong> &mdash; ${escapeHtml(tr.detail)}</div>
    <span style="color:#64748b; white-space:nowrap;">${Number(tr.duration_ms).toFixed(0)} ms</span>
  `;
  els.transitionTimeline.appendChild(div);
  els.transitionTimeline.scrollTop = els.transitionTimeline.scrollHeight;
}

function formatAnswerHtml(text) {
  let safe = escapeHtml(text || "");
  safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  safe = safe.replace(/(\[Source:[^\]]+\])/g, '<span style="color:#1d4ed8;font-weight:600;font-size:12.5px;">$1</span>');
  return safe;
}

function renderFinalResult(res) {
  lastSessionId = res.session_id;
  els.sessionIdTag.textContent = `Session: ${res.session_id}`;

  // Confidence badge
  const badge = (res.confidence_badge || "Low").toLowerCase();
  els.confidenceBadge.className = `conf-badge conf-${badge}`;
  els.confidenceBadge.textContent = `${res.confidence_badge} Confidence`;
  els.confidenceReason.textContent = `${res.confidence_reason} • Engine: ${res.execution_mode} • Total: ${Number(res.total_duration_ms).toFixed(0)} ms`;

  // Groundedness bar
  const gScore = Number(res.hallucination_check?.groundedness_score || 0);
  const gPct = Math.round(gScore * 100);
  els.groundednessPct.textContent = `${gPct}% (${res.hallucination_check?.status || "FAIL"})`;
  els.groundednessFill.style.width = `${gPct}%`;
  els.groundednessFill.style.background = gScore >= 0.75 ? "#16a34a" : gScore >= 0.5 ? "#d97706" : "#dc2626";

  // Verified Final Answer
  els.verifiedAnswerBody.classList.remove("empty-state");
  els.verifiedAnswerBody.innerHTML = formatAnswerHtml(res.verified_answer);

  // Citations
  if (res.citations && res.citations.length > 0) {
    els.citationsList.innerHTML = res.citations
      .map(
        (cit) => `
        <div class="citation-card">
          <div class="chunk-card-head">
            <div>
              <span class="type-pill type-${escapeHtml(cit.file_type)}">${escapeHtml(cit.file_type)}</span>
              <strong>${escapeHtml(cit.filename)}</strong>
              <span style="color:#64748b;">(${escapeHtml(cit.page_or_section)})</span>
            </div>
            <span style="font-size:11.5px; color:#15803d; font-weight:700;">Score: ${Number(cit.grader_score).toFixed(2)}</span>
          </div>
          <div style="color:#475569; font-size:12px;">${escapeHtml(cit.excerpt)}</div>
        </div>`
      )
      .join("");
  } else {
    els.citationsList.innerHTML = `<div class="empty-state-sm">No supporting citations retained (safe abstention or empty retrieval).</div>`;
  }

  // Right Column KPIs
  els.kpiRewrites.textContent = res.rewrite_count;
  els.kpiRelevant.textContent = res.relevant_count;
  els.kpiIrrelevant.textContent = res.irrelevant_count;
  els.kpiFiltered.textContent = `${Math.round((res.filtered_ratio || 0) * 100)}%`;
  els.kpiHallucination.textContent = res.hallucination_check?.status || "--";

  // Rewrite log
  if (res.rewrite_history && res.rewrite_history.length > 0) {
    els.rewriteLog.innerHTML = res.rewrite_history
      .map(
        (rw) => `
        <div class="rewrite-card">
          <div><strong>Rewrite Attempt #${rw.attempt}</strong> (triggered by <code>${escapeHtml(rw.trigger_node)}</code>)</div>
          <div style="margin-top:3px;"><strong>From:</strong> <code>${escapeHtml(rw.previous_query)}</code></div>
          <div><strong>To:</strong> <code>${escapeHtml(rw.rewritten_query)}</code></div>
          <div style="color:#78350f; margin-top:2px;"><em>${escapeHtml(rw.reason)}</em></div>
        </div>`
      )
      .join("");
  } else {
    els.rewriteLog.innerHTML = `<div class="empty-state-sm">No rewrite needed &mdash; initial retrieval met relevance thresholds.</div>`;
  }

  // Per-chunk relevance grades
  if (res.chunk_grades && res.chunk_grades.length > 0) {
    els.chunkGradesList.innerHTML = res.chunk_grades
      .map(
        (cg) => `
        <div class="chunk-card">
          <div class="chunk-card-head">
            <div>
              <span class="type-pill type-${escapeHtml(cg.file_type)}">${escapeHtml(cg.file_type)}</span>
              <strong>${escapeHtml(cg.filename)}</strong>
              <span style="color:#64748b;">&bull; Iter ${cg.iteration} &bull; ${escapeHtml(cg.page_or_section)}</span>
            </div>
            <span class="grade-pill grade-${cg.grade.toLowerCase()}">${escapeHtml(cg.grade)} (${Number(cg.grader_score).toFixed(2)})</span>
          </div>
          <div style="color:#475569; font-size:11.5px;">Vec Sim: ${Number(cg.vector_score).toFixed(3)} &bull; ${escapeHtml(cg.reason)}</div>
          <div class="chunk-snippet">${escapeHtml(cg.snippet)}</div>
        </div>`
      )
      .join("");
  } else {
    els.chunkGradesList.innerHTML = `<div class="empty-state-sm">No chunks evaluated.</div>`;
  }

  // Hallucination Check claims
  const claims = res.hallucination_check?.claims || [];
  if (claims.length > 0) {
    els.hallucinationClaimsList.innerHTML =
      `<div style="font-size:12px; color:#334155; margin-bottom:4px;">${escapeHtml(res.hallucination_check.summary)}</div>` +
      claims
        .map(
          (cl) => `
          <div class="claim-card">
            <div><span class="verdict-pill verdict-${escapeHtml(cl.verdict)}">${escapeHtml(cl.verdict)}</span> ${escapeHtml(cl.claim)}</div>
            <div style="color:#64748b; font-size:11.5px; margin-top:3px;">${escapeHtml(cl.rationale)}</div>
          </div>`
        )
        .join("");
  } else {
    els.hallucinationClaimsList.innerHTML = `<div class="empty-state-sm">${escapeHtml(res.hallucination_check?.summary || "No claims checked.")}</div>`;
  }
}

async function runQueryStream(payload) {
  resetStateGraph();
  els.runQueryBtn.disabled = true;
  els.runQueryBtn.textContent = "Verifying...";
  els.liveStatusText.textContent = "Starting LangGraph Self-Corrective pipeline...";

  const startNode = document.querySelector('.graph-node[data-node="retrieve"]');
  if (startNode) startNode.classList.add("active");

  try {
    const response = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errData = await response.json();
      throw new Error(errData.detail || "Query execution failed.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let currentEvent = "message";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() || "";

      for (const line of lines) {
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const rawJson = line.slice(5).trim();
          if (!rawJson) continue;
          const parsed = JSON.parse(rawJson);

          if (currentEvent === "start") {
            els.liveStatusText.textContent = `Running (${parsed.execution_mode})...`;
          } else if (currentEvent === "transition") {
            const tr = parsed.transition;
            if (tr) {
              updateGraphNode(tr.node, tr.status);
              appendTransitionItem(tr);
              els.liveStatusText.textContent = `Step ${tr.step_index}: ${tr.label} (${tr.status})`;
            }
          } else if (currentEvent === "complete") {
            renderFinalResult(parsed);
            els.liveStatusText.textContent = `Completed in ${Number(parsed.total_duration_ms).toFixed(0)} ms • Confidence: ${parsed.confidence_badge}`;
          }
        }
      }
    }
  } catch (err) {
    els.liveStatusText.textContent = `Error: ${err.message}`;
    els.verifiedAnswerBody.textContent = `Error: ${err.message}`;
  } finally {
    els.runQueryBtn.disabled = false;
    els.runQueryBtn.textContent = "Verify & Answer";
  }
}

// Event Wiring
els.maxRetriesInput.addEventListener("input", () => {
  els.maxRetriesVal.textContent = els.maxRetriesInput.value;
});
els.topKInput.addEventListener("input", () => {
  els.topKVal.textContent = els.topKInput.value;
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    els.queryInput.value = btn.dataset.query || "";
  });
});

els.dropZone.addEventListener("click", () => els.fileInput.click());
els.fileInput.addEventListener("change", () => uploadFiles(els.fileInput.files));
els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("dragover");
});
els.dropZone.addEventListener("dragleave", () => els.dropZone.classList.remove("dragover"));
els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

els.loadCuratedBtn.addEventListener("click", async () => {
  showUploadFeedback("Indexing curated News & Media Verification dataset (long PDFs, short PDFs, .txt, OCR images)...");
  els.loadCuratedBtn.disabled = true;
  try {
    const res = await fetch("/api/load-curated", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load curated dataset");
    renderCorpusStats(data.corpus_stats);
    showUploadFeedback(`Curated corpus ready: ${data.indexed} documents indexed across ${data.corpus_stats.total_chunks} chunks.`);
  } catch (err) {
    showUploadFeedback(`Curated load error: ${err.message}`, true);
  } finally {
    els.loadCuratedBtn.disabled = false;
  }
});

els.clearCorpusBtn.addEventListener("click", async () => {
  const res = await fetch("/api/corpus", { method: "DELETE" });
  if (res.ok) {
    const data = await res.json();
    renderCorpusStats(data.corpus_stats);
    showUploadFeedback("Vector DB cleared.");
  }
});

els.queryForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = els.queryInput.value.trim();
  if (!query) return;
  await runQueryStream({
    query,
    max_retries: Number(els.maxRetriesInput.value),
    top_k: Number(els.topKInput.value),
    mode: els.modeSelect.value,
    provider: els.providerSelect.value,
    model: els.modelInput.value.trim() || null,
    api_key: els.apiKeyInput.value.trim() || null,
  });
});

function triggerExport(format) {
  const url = `/api/audit/export?format=${encodeURIComponent(format)}`;
  window.open(url, "_blank");
}

els.exportMdBtn.addEventListener("click", () => triggerExport("markdown"));
els.exportJsonBtn.addEventListener("click", () => triggerExport("json"));
els.exportHtmlBtn.addEventListener("click", () => triggerExport("html"));

refreshHealth();
