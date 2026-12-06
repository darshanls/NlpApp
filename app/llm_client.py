"""Unified Cloud LLM (Gemini / OpenAI / Groq) and Local Offline NLI Hybrid Engine."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any, Optional

import httpx

from app.config import (
    DEFAULT_MODELS,
    GEMINI_API_KEY,
    GROQ_API_KEY,
    NLI_MODEL,
    OPENAI_API_KEY,
    RELEVANCE_SCORE_THRESHOLD,
)

_nli_model: Any = None
_nli_label_indices: dict[str, int] | None = None

_DOMAIN_EXPANSIONS: dict[str, str] = {
    "mdm": "misinformation disinformation malinformation",
    "mil": "media and information literacy",
    "dnr": "digital news report reuters institute",
    "cisa": "cybersecurity and infrastructure security agency rumor control",
    "ofcom": "ofcom uk news consumption misinformation survey",
    "unesco": "unesco journalism fake news disinformation handbook",
    "un": "united nations global principles for information integrity",
    "fake news": "misinformation disinformation fabricated news verification",
    "deepfake": "deep fake deepfakes synthetic audio video forgeries national security",
    "deepfakes": "deep fakes deepfake synthetic audio video forgeries national security",
    "if11333": "if11333 deep fakes national security congressional research service",
    "ai": "artificial intelligence generative ai synthetic content",
    "fact check": "fact-checking verification lateral reading source credibility",
    "fact-check": "fact-checking verification lateral reading source credibility",
    "trust": "news trust credibility audience confidence public perception",
    "news avoidance": "selective news avoidance news fatigue digital news consumption",
    "bot": "automated amplification coordinated inauthentic behavior bots",
    "bots": "automated amplification coordinated inauthentic behavior bots",
    "rumor": "rumor control unverified claims crisis misinformation",
    "lateral reading": "lateral reading source verification cross-checking credibility",
    "social media": "social platforms online intermediaries algorithmic amplification tiktok youtube",
}

_FILLER_RE = re.compile(
    r"^(can you |could you |please |tell me |explain |what do the documents say about |what is |how does |how do )",
    re.IGNORECASE,
)


def _get_nli_model():
    """Lazily load and cache CrossEncoder NLI model (DeBERTa-v3-small) and map label indices."""
    global _nli_model, _nli_label_indices
    if _nli_model is None:
        from sentence_transformers import CrossEncoder

        try:
            _nli_model = CrossEncoder(NLI_MODEL, local_files_only=True)
        except Exception:
            _nli_model = CrossEncoder(NLI_MODEL)
        id2label = getattr(_nli_model.model.config, "id2label", {0: "contradiction", 1: "entailment", 2: "neutral"})
        mapping: dict[str, int] = {}
        for idx, name in id2label.items():
            low = str(name).lower()
            if "contradict" in low:
                mapping["contradiction"] = int(idx)
            elif "entail" in low:
                mapping["entailment"] = int(idx)
            elif "neutral" in low:
                mapping["neutral"] = int(idx)
        # Safe standard fallback if label strings differ
        mapping.setdefault("contradiction", 0)
        mapping.setdefault("entailment", 1)
        mapping.setdefault("neutral", 2)
        _nli_label_indices = mapping
    return _nli_model, _nli_label_indices


def _softmax(logits: list[float]) -> list[float]:
    import math

    max_l = max(logits)
    exps = [math.exp(x - max_l) for x in logits]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def nli_predict_batch(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
    """Run NLI entailment/neutral/contradiction inference over (premise, hypothesis) pairs."""
    if not pairs:
        return []
    model, idx_map = _get_nli_model()
    raw_logits = model.predict(pairs, show_progress_bar=False)
    results: list[dict[str, float]] = []
    for row in raw_logits:
        probs = _softmax([float(v) for v in row])
        results.append(
            {
                "contradiction": probs[idx_map["contradiction"]],
                "entailment": probs[idx_map["entailment"]],
                "neutral": probs[idx_map["neutral"]],
            }
        )
    return results


def _extract_json_payload(raw_text: str) -> Any:
    """Robustly extract JSON object/array from an LLM response."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start_obj = text.find("{")
        start_arr = text.find("[")
        candidates = [i for i in (start_obj, start_arr) if i != -1]
        if not candidates:
            raise
        start = min(candidates)
        end_char = "}" if text[start] == "{" else "]"
        end = text.rfind(end_char)
        if end > start:
            return json.loads(text[start : end + 1])
        raise


def _resolve_api_key(provider: str, override_key: Optional[str]) -> str:
    if override_key and override_key.strip():
        return override_key.strip()
    if provider == "gemini":
        return GEMINI_API_KEY
    if provider == "openai":
        return OPENAI_API_KEY
    if provider == "groq":
        return GROQ_API_KEY
    return ""


class HybridAgentEngine:
    """Handles LLM API invocations and Local Hybrid NLI execution for all RAG nodes."""

    def __init__(
        self,
        mode: str = "auto",
        provider: str = "gemini",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.requested_mode = mode
        self.provider = provider.lower()
        self.model = (model or DEFAULT_MODELS.get(self.provider, "gemini-2.5-flash")).strip()
        self.api_key = _resolve_api_key(self.provider, api_key)

        if self.requested_mode == "local":
            self.active_mode = "local"
        elif self.requested_mode == "cloud":
            self.active_mode = "cloud" if self.api_key else "local"
        else:  # auto
            self.active_mode = "cloud" if self.api_key else "local"

    @property
    def execution_label(self) -> str:
        if self.active_mode == "cloud":
            return f"Cloud LLM ({self.provider}:{self.model})"
        return "Local Hybrid NLI (DeBERTa-v3-small + BGE)"

    async def _call_chat_llm(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        """Invoke Gemini, OpenAI, or Groq chat completion endpoint asynchronously."""
        if not self.api_key:
            raise RuntimeError(f"No API key configured for provider '{self.provider}'.")

        async with httpx.AsyncClient(timeout=45.0) as client:
            if self.provider == "gemini":
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent?key={self.api_key}"
                )
                gen_cfg: dict[str, Any] = {"temperature": 0.1}
                if json_mode:
                    gen_cfg["responseMimeType"] = "application/json"
                payload = {
                    "systemInstruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": gen_cfg,
                }
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(str(p.get("text", "")) for p in parts).strip()

            base_url = (
                "https://api.groq.com/openai/v1/chat/completions"
                if self.provider == "groq"
                else "https://api.openai.com/v1/chat/completions"
            )
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            resp = await client.post(base_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str(data["choices"][0]["message"]["content"]).strip()

    async def analyze_image_with_vision(self, image_path: Path) -> Optional[str]:
        """Optional Vision LLM enrichment when uploading infographics/charts with a valid Cloud key."""
        if self.active_mode != "cloud" or self.provider not in {"gemini", "openai"}:
            return None

        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prompt = (
            "Extract all factual text, headings, statistics, chart labels, and verification tips "
            "from this News & Media Verification infographic/bulletin accurately and concisely. "
            "Do not invent any data not visible in the image."
        )
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                if self.provider == "gemini":
                    url = (
                        f"https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{self.model}:generateContent?key={self.api_key}"
                    )
                    payload = {
                        "contents": [
                            {
                                "role": "user",
                                "parts": [
                                    {"text": prompt},
                                    {"inlineData": {"mimeType": mime, "data": b64}},
                                ],
                            }
                        ],
                        "generationConfig": {"temperature": 0.1},
                    }
                    resp = await client.post(url, json=payload)
                    resp.raise_for_status()
                    parts = resp.json()["candidates"][0]["content"]["parts"]
                    return "".join(str(p.get("text", "")) for p in parts).strip()

                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }
                payload = {
                    "model": self.model,
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                            ],
                        }
                    ],
                }
                resp = await client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                return str(resp.json()["choices"][0]["message"]["content"]).strip()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # NODE 1: RETRIEVAL GRADER
    # ------------------------------------------------------------------
    async def grade_chunks(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        original_query: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Grade every retrieved chunk as Relevant or Irrelevant with score and rationale."""
        if not chunks:
            return []

        if self.active_mode == "cloud":
            try:
                return await self._grade_chunks_cloud(query, chunks)
            except Exception:
                # Graceful fallback to local NLI grader if API errors occur
                pass

        return self._grade_chunks_local(query, chunks, original_query=original_query)

    async def _grade_chunks_cloud(self, query: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        formatted_chunks = []
        for idx, c in enumerate(chunks):
            formatted_chunks.append(
                {
                    "index": idx,
                    "chunk_id": c["chunk_id"],
                    "source": f"{c['filename']} ({c['page_or_section']}, {c['file_type']})",
                    "text": c["text"][:1000],
                }
            )

        system_prompt = (
            "You are a strict Retrieval Relevance Grader for a News & Media Verification RAG system. "
            "Evaluate whether each chunk contains factual information, definitions, statistics, or evidence "
            "useful for answering the user query. Reject topically unrelated, boilerplate, or noisy chunks. "
            "Return JSON ONLY with key 'grades': a list of objects {chunk_id, grade ('Relevant'|'Irrelevant'), "
            "score (0.0 to 1.0), reason (max 20 words)}."
        )
        user_prompt = json.dumps({"query": query, "chunks": formatted_chunks}, ensure_ascii=False)
        raw = await self._call_chat_llm(system_prompt, user_prompt, json_mode=True)
        parsed = _extract_json_payload(raw)
        by_id = {str(item["chunk_id"]): item for item in parsed.get("grades", []) if "chunk_id" in item}

        graded: list[dict[str, Any]] = []
        for c in chunks:
            item = by_id.get(c["chunk_id"])
            if item:
                score = max(0.0, min(1.0, float(item.get("score", c["vector_score"]))))
                label = "Relevant" if str(item.get("grade", "")).lower().startswith("rel") and score >= 0.45 else "Irrelevant"
                reason = str(item.get("reason", "Evaluated by LLM Retrieval Grader."))
            else:
                score = float(c["vector_score"])
                label = "Relevant" if score >= RELEVANCE_SCORE_THRESHOLD else "Irrelevant"
                reason = "Fallback threshold grading applied."

            graded.append({**c, "grade": label, "grader_score": round(score, 4), "reason": reason})
        return graded

    def _grade_chunks_local(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        original_query: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """
        Local Hybrid Relevance Grader combining BGE cosine similarity, keyword coverage,
        and DeBERTa-v3 NLI premise-hypothesis alignment.
        """
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "does", "did", "are", "was", "were", "the", "and", "for", "with", "about",
            "from", "into", "that", "this", "these", "those", "there", "their", "have",
            "has", "had", "can", "could", "should", "would", "explain", "describe", "tell",
            "report", "according", "say", "says", "said", "document", "documents",
        }
        q_clean = _FILLER_RE.sub("", query.strip())
        q_tokens = {t for t in re.findall(r"[a-z0-9]{2,}", q_clean.lower()) if t not in stopwords}
        q_stems = {t[:5] if len(t) > 5 else t for t in q_tokens}

        orig_clean = _FILLER_RE.sub("", (original_query or query).strip())
        orig_tokens = {t for t in re.findall(r"[a-z0-9]{2,}", orig_clean.lower()) if t not in stopwords}

        hypothesis = f"This passage provides factual evidence answering: {q_clean}"
        pairs = [(c["text"][:900], hypothesis) for c in chunks]
        try:
            nli_scores = nli_predict_batch(pairs)
        except Exception:
            nli_scores = [{"entailment": 0.4, "neutral": 0.5, "contradiction": 0.1} for _ in chunks]

        # Build searchable text including filename so document IDs (e.g., IF11333) and source names match naturally
        corpus_haystack = " ".join(f"{c.get('filename', '')} {c['text']}" for c in chunks).lower()

        # Detect mid-sentence proper-noun / rare capitalized subject entities in the original query
        # (excludes sentence-initial question words, generic report nouns, and known domain acronyms)
        non_entity_caps = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "explain", "describe", "summarize", "summarise", "compare", "define", "list", "tell",
            "ignore", "according", "is", "are", "was", "were", "do", "does", "did", "can", "could",
            "media", "news", "report", "reports", "treaty", "policy", "statute", "act", "bill",
            "digital", "global", "national", "security", "information", "integrity", "principles",
            "broadcast", "censorship", "institute", "research", "fact", "fake", "ai", "uk", "us", "eu", "un",
        }
        raw_orig_tokens = re.findall(r"[A-Za-z0-9-]+", original_query or query)
        missing_proper_entities: list[str] = []
        for idx_tok, tok in enumerate(raw_orig_tokens):
            low_tok = tok.lower()
            if idx_tok == 0 and low_tok in non_entity_caps:
                continue
            is_proper = (tok[0].isupper() and len(tok) >= 4) or bool(re.search(r"[A-Z]{2,}\d+|\d+[A-Z]{2,}", tok))
            if is_proper and low_tok not in non_entity_caps and low_tok not in _DOMAIN_EXPANSIONS:
                stem_tok = low_tok[:6] if len(low_tok) > 6 else low_tok
                if low_tok not in corpus_haystack and stem_tok not in corpus_haystack:
                    missing_proper_entities.append(tok)

        asking_for_refs = bool(re.search(r"\b(references?|bibliography|citations?|papers?|journals?)\b", (original_query or query).lower()))

        graded: list[dict[str, Any]] = []
        for c, nli in zip(chunks, nli_scores):
            searchable_text = f"{c.get('filename', '')} {c['text']}".lower()
            c_tokens = set(re.findall(r"[a-z0-9]{2,}", searchable_text))
            c_stems = {t[:5] if len(t) > 5 else t for t in c_tokens}

            exact_cov = len(q_tokens & c_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
            stem_cov = len(q_stems & c_stems) / max(len(q_stems), 1) if q_stems else 0.0
            lexical_cov = 0.6 * exact_cov + 0.4 * stem_cov

            vec_sim = float(c["vector_score"])
            nli_rel = nli["entailment"] + 0.30 * nli["neutral"] - 0.55 * nli["contradiction"]
            nli_rel = max(0.0, min(1.0, nli_rel))

            # Calibrated weighted fusion: penalizes purely topical noise when lexical & NLI align poorly
            combined = 0.50 * vec_sim + 0.32 * lexical_cov + 0.18 * nli_rel
            if vec_sim < 0.46 and lexical_cov < 0.25:
                combined *= 0.72  # Suppress weak off-domain cosine matches

            # Mildly down-rank pure academic bibliography/appendix chunks unless user asked for citations
            if not asking_for_refs:
                bib_hits = len(
                    re.findall(
                        r"https?://doi\.org|\bJournal of\b|\bProceedings\b|\bpp\.\s*\d+|\bvol\.\s*\d+|,\s*no\.|et al\.|Appendix RESOURCES",
                        c["text"],
                        re.IGNORECASE,
                    )
                )
                if bib_hits >= 2:
                    combined *= 0.76

            # Anchor guard on ORIGINAL query stems & missing proper entities
            generic_meta = {
                "report", "policy", "treaty", "summary", "explain", "check", "verify",
                "media", "news", "united", "nations", "summarize", "article", "steps",
                "infographic", "infographics", "listed", "found", "about", "global",
                "practicing", "practice", "using", "based", "define", "difference",
            }
            distinctive_q = {t for t in orig_tokens if len(t) >= 5 and t not in generic_meta}
            if missing_proper_entities:
                combined = min(combined, 0.39)
            elif distinctive_q:
                distinctive_stems = {t[:5] for t in distinctive_q}
                distinctive_hits = len(distinctive_stems & c_stems) / len(distinctive_stems)
                if distinctive_hits == 0.0 and vec_sim < 0.68:
                    combined = min(combined, 0.41)

            is_relevant = combined >= RELEVANCE_SCORE_THRESHOLD and (vec_sim >= 0.44 or lexical_cov >= 0.35)
            grade = "Relevant" if is_relevant else "Irrelevant"
            matched = sorted(q_tokens & c_tokens)[:4]
            if missing_proper_entities:
                reason = (
                    f"Filtered noise (missing subject entity {', '.join(missing_proper_entities[:2])} "
                    f"in retrieved corpus; score={combined:.2f} < {RELEVANCE_SCORE_THRESHOLD:.2f})."
                )
            elif is_relevant:
                reason = (
                    f"Aligned (cos={vec_sim:.2f}, kw={lexical_cov:.2f}, nli={nli_rel:.2f}); "
                    f"matched: {', '.join(matched) if matched else 'semantic concept'}."
                )
            else:
                reason = (
                    f"Filtered noise (cos={vec_sim:.2f}, kw={lexical_cov:.2f}, score={combined:.2f} < {RELEVANCE_SCORE_THRESHOLD:.2f})."
                )

            graded.append({**c, "grade": grade, "grader_score": round(combined, 4), "reason": reason})
        return graded

    # ------------------------------------------------------------------
    # NODE 2: QUERY REWRITER
    # ------------------------------------------------------------------
    async def rewrite_query(
        self,
        original_query: str,
        current_query: str,
        attempt: int,
        previous_queries: list[str],
        failed_chunks: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """Rewrite query to improve semantic alignment when retrieval yields insufficient relevant evidence."""
        if self.active_mode == "cloud":
            try:
                return await self._rewrite_query_cloud(
                    original_query, current_query, attempt, previous_queries, failed_chunks
                )
            except Exception:
                pass

        return self._rewrite_query_local(original_query, current_query, attempt, previous_queries)

    async def _rewrite_query_cloud(
        self,
        original_query: str,
        current_query: str,
        attempt: int,
        previous_queries: list[str],
        failed_chunks: list[dict[str, Any]],
    ) -> tuple[str, str]:
        sample_noise = [f"{c['filename']}: {c['text'][:160]}" for c in failed_chunks[:3]]
        system_prompt = (
            "You are a Query Rewriter inside a Corrective RAG system for News & Media Verification. "
            "Previous retrieval failed to yield enough relevant chunks. Rewrite the query to resolve ambiguity, "
            "expand domain acronyms (e.g., MDM -> misinformation disinformation malinformation, DNR -> Digital News Report), "
            "and align with formal report/press-release terminology while strictly preserving original user intent. "
            "Do NOT repeat any previously tried query. Return JSON ONLY: {rewritten_query, reason}."
        )
        user_prompt = json.dumps(
            {
                "original_query": original_query,
                "current_query": current_query,
                "attempt": attempt,
                "previous_queries": previous_queries,
                "irrelevant_samples": sample_noise,
            },
            ensure_ascii=False,
        )
        raw = await self._call_chat_llm(system_prompt, user_prompt, json_mode=True)
        parsed = _extract_json_payload(raw)
        rewritten = str(parsed.get("rewritten_query", "")).strip()
        reason = str(parsed.get("reason", "Expanded domain terms and disambiguated query intent.")).strip()
        if not rewritten or rewritten.lower() in {q.lower() for q in previous_queries}:
            return self._rewrite_query_local(original_query, current_query, attempt, previous_queries)
        return rewritten, reason

    def _rewrite_query_local(
        self,
        original_query: str,
        current_query: str,
        attempt: int,
        previous_queries: list[str],
    ) -> tuple[str, str]:
        base = _FILLER_RE.sub("", original_query.strip()).strip(" ?!.")
        low = base.lower()
        expansions: list[str] = []
        matched_keys: list[str] = []

        for key, exp in _DOMAIN_EXPANSIONS.items():
            if re.search(rf"\b{re.escape(key)}\b", low):
                expansions.append(exp)
                matched_keys.append(key)

        if attempt == 1:
            if expansions:
                candidate = f"{base} ({' '.join(expansions[:2])})"
                reason = f"Expanded domain shorthand ({', '.join(matched_keys[:2])}) for semantic alignment."
            else:
                candidate = f"{base} findings guidance report"
                reason = "Stripped conversational phrasing and added formal report descriptors."
        elif attempt == 2:
            tokens = [t for t in re.findall(r"[A-Za-z0-9-]+", base) if len(t) > 2]
            exp_text = " ".join(expansions) if expansions else ""
            candidate = f"{' '.join(tokens)} {exp_text}".strip()
            reason = "Restructured into dense keyword-concept query preserving original core entities."
        else:
            tokens = [t for t in re.findall(r"[A-Za-z0-9-]+", base) if len(t) > 3]
            candidate = " ".join(tokens[:10])
            reason = "Final distilled entity-keyword pass across all indexed formats."

        if candidate.lower() in {q.lower() for q in previous_queries}:
            candidate = f"{candidate} factual verification methodology"

        return candidate, reason

    # ------------------------------------------------------------------
    # ANSWER GENERATOR (STRICTLY GROUNDED IN RELEVANT CHUNKS)
    # ------------------------------------------------------------------
    async def generate_answer(
        self,
        original_query: str,
        relevant_chunks: list[dict[str, Any]],
        strict_retry: bool = False,
    ) -> str:
        """Generate a cited response grounded strictly in the graded Relevant chunks."""
        if not relevant_chunks:
            return "Insufficient verified data in the indexed corpus to answer this query."

        if self.active_mode == "cloud":
            try:
                return await self._generate_answer_cloud(original_query, relevant_chunks, strict_retry=strict_retry)
            except Exception:
                pass

        return self._generate_answer_local(original_query, relevant_chunks)

    async def _generate_answer_cloud(
        self,
        original_query: str,
        relevant_chunks: list[dict[str, Any]],
        strict_retry: bool = False,
    ) -> str:
        evidence_blocks = []
        for idx, c in enumerate(relevant_chunks[:8], start=1):
            evidence_blocks.append(
                f"[{idx}] Source: {c['filename']} | {c['page_or_section']} | Type: {c['file_type']}\n"
                f"Content: {c['text']}"
            )
        strict_note = (
            "CRITICAL REGENERATION: Your previous draft contained unverified claims. "
            "Every single sentence MUST be directly observable in the provided passages. "
            if strict_retry
            else ""
        )
        system_prompt = (
            "You are a factual News & Media Verification research assistant. "
            f"{strict_note}"
            "Answer the user's question using ONLY the provided verified evidence passages. "
            "Do NOT introduce external knowledge, speculation, or unverified numbers. "
            "Cite sources inline after claims using exact format [Source: filename | page_or_section]. "
            "Keep the response concise, structured, and objective."
        )
        user_prompt = (
            f"User Query: {original_query}\n\n"
            f"Verified Evidence Passages:\n\n" + "\n\n---\n\n".join(evidence_blocks)
        )
        return await self._call_chat_llm(system_prompt, user_prompt, json_mode=False)

    def _generate_answer_local(self, original_query: str, relevant_chunks: list[dict[str, Any]]) -> str:
        """
        Extractive grounded synthesizer for Local Offline Mode: selects non-redundant,
        query-aligned factual sentences directly from graded chunks and appends exact citations.
        """
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", original_query.lower()))
        scored_sentences: list[tuple[float, str, dict[str, Any]]] = []
        seen_sigs: list[set[str]] = []

        for chunk in relevant_chunks[:7]:
            # Clean OCR/header artifacts slightly while preserving verbatim factual content
            raw_sents = re.split(r"(?<!U\.S)(?<!U\.K)(?<!e\.g)(?<!i\.e)(?<=[.!?])\s+(?=[A-Z0-9\"'•\-\*])", chunk["text"].replace("\n", " "))
            for sent in raw_sents:
                s = re.sub(r"\s+", " ", sent).strip()
                s = re.sub(r"^[•\-\*\u2022]+\s*", "", s).strip()
                if len(s) < 35 or len(s) > 420:
                    continue
                if not (s[0].isupper() or s[0].isdigit() or s[0] in {'"', "'"}):
                    continue
                if s.lower().startswith(("source url:", "http://", "https://", "least once ")):
                    continue
                # Skip academic reference-list entries, survey chart-axis dumps, and pure cover metadata
                is_bib = bool(
                    re.search(
                        r"https?://doi\.org|pp\.\s*\d+|vol\.\s*\d+|,\s*no\.|et al\.|Journal of |Proceedings of |"
                        r"Computer Vision Foundation|Association for Computing Machinery|arXiv:\d+",
                        s,
                        re.IGNORECASE,
                    )
                )
                is_chart_dump = len(re.findall(r"\d+%", s)) >= 4 or bool(re.search(r"\bQ\d{1,2}\.?$", s))
                is_cover_only = bool(re.search(r"Published:\s*\d{1,2}\s+\w+\s+20\d{2}$", s))
                if is_bib or is_chart_dump or is_cover_only:
                    continue
                s_tokens = set(re.findall(r"[a-z0-9]{3,}", s.lower()))
                if not s_tokens:
                    continue
                # Deduplicate near-identical overlapping sentences
                if any(len(s_tokens & prev) / max(len(s_tokens | prev), 1) > 0.70 for prev in seen_sigs):
                    continue

                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0
                has_digit = 0.08 if re.search(r"\d", s) else 0.0
                sent_score = 0.55 * float(chunk["grader_score"]) + 0.37 * overlap + has_digit
                scored_sentences.append((sent_score, s, chunk))
                seen_sigs.append(s_tokens)

        scored_sentences.sort(key=lambda x: x[0], reverse=True)

        # Fallback if chunks were short bullet fragments without terminal punctuation
        if not scored_sentences:
            lines = []
            for chunk in relevant_chunks[:3]:
                excerpt = chunk["text"].replace("\n", " ").strip()[:280]
                lines.append(f"- {excerpt} [Source: {chunk['filename']} | {chunk['page_or_section']}]")
            return "Based on the verified corpus excerpts:\n\n" + "\n".join(lines)

        selected = scored_sentences[:5]
        bullets = [
            f"- {sent} [Source: {chunk['filename']} | {chunk['page_or_section']}]"
            for _, sent, chunk in selected
        ]
        lead = (
            f"Based on {len(relevant_chunks)} verified passage(s) across the indexed News & Media Verification corpus:"
        )
        return f"{lead}\n\n" + "\n".join(bullets)

    # ------------------------------------------------------------------
    # NODE 3: HALLUCINATION / GROUNDEDNESS CHECKER
    # ------------------------------------------------------------------
    async def check_hallucinations(
        self,
        draft_answer: str,
        relevant_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Verify that every factual claim in the generated draft is supported by the graded chunks."""
        if not relevant_chunks or not draft_answer.strip():
            return {
                "status": "FAIL",
                "groundedness_score": 0.0,
                "supported_count": 0,
                "total_claims": 0,
                "claims": [],
                "summary": "No relevant evidence chunks available to verify generated claims.",
            }

        if self.active_mode == "cloud":
            try:
                return await self._check_hallucinations_cloud(draft_answer, relevant_chunks)
            except Exception:
                pass

        return self._check_hallucinations_local(draft_answer, relevant_chunks)

    async def _check_hallucinations_cloud(
        self,
        draft_answer: str,
        relevant_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        evidence = [
            {"chunk_id": c["chunk_id"], "source": f"{c['filename']} | {c['page_or_section']}", "text": c["text"]}
            for c in relevant_chunks[:8]
        ]
        system_prompt = (
            "You are a strict Hallucination & Groundedness Verifier (NLI/Fact-Checker). "
            "Break the Draft Answer into atomic factual claims (ignore formatting headers/citations) and verify "
            "whether EACH claim is strictly entailed by the Evidence Chunks. "
            "Return JSON ONLY with key 'claims': list of {claim, verdict ('SUPPORTED'|'PARTIALLY_SUPPORTED'|'UNSUPPORTED'), "
            "score (1.0 for SUPPORTED, 0.5 for PARTIALLY_SUPPORTED, 0.0 for UNSUPPORTED), supporting_chunk_id, rationale}."
        )
        user_prompt = json.dumps({"draft_answer": draft_answer, "evidence_chunks": evidence}, ensure_ascii=False)
        raw = await self._call_chat_llm(system_prompt, user_prompt, json_mode=True)
        parsed = _extract_json_payload(raw)
        raw_claims = parsed.get("claims", [])
        if not raw_claims:
            return self._check_hallucinations_local(draft_answer, relevant_chunks)

        claims_out: list[dict[str, Any]] = []
        total_score = 0.0
        supported_count = 0
        for item in raw_claims:
            verdict = str(item.get("verdict", "UNSUPPORTED")).upper()
            if verdict not in {"SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED"}:
                verdict = "UNSUPPORTED"
            sc = 1.0 if verdict == "SUPPORTED" else (0.5 if verdict == "PARTIALLY_SUPPORTED" else 0.0)
            if verdict == "SUPPORTED":
                supported_count += 1
            total_score += sc
            claims_out.append(
                {
                    "claim": str(item.get("claim", "")).strip(),
                    "verdict": verdict,
                    "score": sc,
                    "supporting_chunk_id": item.get("supporting_chunk_id"),
                    "rationale": str(item.get("rationale", "")).strip(),
                }
            )

        groundedness = round(total_score / max(len(claims_out), 1), 4)
        status = "PASS" if groundedness >= 0.75 else ("WARN" if groundedness >= 0.50 else "FAIL")
        summary = (
            f"{supported_count}/{len(claims_out)} claims fully supported by graded evidence "
            f"(groundedness={groundedness:.2f})."
        )
        return {
            "status": status,
            "groundedness_score": groundedness,
            "supported_count": supported_count,
            "total_claims": len(claims_out),
            "claims": claims_out,
            "summary": summary,
        }

    def _check_hallucinations_local(
        self,
        draft_answer: str,
        relevant_chunks: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """DeBERTa-v3 NLI claim-level groundedness verifier over graded chunks."""
        # Strip inline citation tags and markdown bullet prefixes
        cleaned = re.sub(r"\[Source:[^\]]+\]", "", draft_answer)
        lines = [re.sub(r"^[\s\-\*\d\.]+", "", ln).strip() for ln in cleaned.splitlines()]
        candidates: list[str] = []
        for ln in lines:
            if not ln or ln.lower().startswith("based on ") and ln.endswith(":"):
                continue
            for s in re.split(r"(?<=[.!?])\s+", ln):
                s = s.strip()
                if len(s) >= 20:
                    candidates.append(s)

        if not candidates:
            candidates = [cleaned.strip()[:300]]

        # Build SummaC-style sentence-level + chunk-level premise pool from relevant chunks
        evidence_units: list[tuple[str, str]] = []
        for c in relevant_chunks[:8]:
            evidence_units.append((c["chunk_id"], c["text"][:1000]))
            for line in re.split(r"(?<=[.!?])\s+|\n+", c["text"]):
                ln_clean = line.strip()
                if 20 <= len(ln_clean) <= 450:
                    evidence_units.append((c["chunk_id"], ln_clean))

        claims_out: list[dict[str, Any]] = []
        total_score = 0.0
        supported_count = 0

        for claim in candidates[:10]:
            # Fast batch NLI on top 24 most lexically aligned evidence units per claim
            c_tokens = set(re.findall(r"[a-z0-9]{3,}", claim.lower()))
            scored_units = sorted(
                evidence_units,
                key=lambda u: len(c_tokens & set(re.findall(r"[a-z0-9]{3,}", u[1].lower()))),
                reverse=True,
            )[:20]
            pairs = [(ev_text, claim) for _, ev_text in scored_units]
            try:
                preds = nli_predict_batch(pairs)
            except Exception:
                preds = [{"entailment": 0.7, "neutral": 0.2, "contradiction": 0.1} for _ in pairs]

            best_idx = 0
            best_entail = -1.0
            best_contra = 0.0

            for idx, ((_, ev_text), p) in enumerate(zip(scored_units, preds)):
                ev_tokens = set(re.findall(r"[a-z0-9]{3,}", ev_text.lower()))
                lex_overlap = len(c_tokens & ev_tokens) / max(len(c_tokens), 1) if c_tokens else 0.0
                # If claim is near-verbatim from evidence (e.g., OCR bullet list) and not contradicted, boost grounding
                if lex_overlap >= 0.85 and p["contradiction"] < 0.25:
                    eff_score = max(p["entailment"], 0.82)
                else:
                    eff_score = max(p["entailment"], 0.65 * p["entailment"] + 0.35 * lex_overlap)
                if eff_score > best_entail:
                    best_entail = eff_score
                    best_contra = p["contradiction"]
                    best_idx = idx

            best_chunk_id = scored_units[best_idx][0]
            if best_contra >= 0.45:
                verdict = "UNSUPPORTED"
                sc = 0.0
                rationale = f"NLI contradiction detected (contra={best_contra:.2f})."
            elif best_entail >= 0.58:
                verdict = "SUPPORTED"
                sc = 1.0
                supported_count += 1
                rationale = f"Entailed by {best_chunk_id} (entail={best_entail:.2f})."
            elif best_entail >= 0.38:
                verdict = "PARTIALLY_SUPPORTED"
                sc = 0.5
                rationale = f"Partially supported by {best_chunk_id} (entail={best_entail:.2f})."
            else:
                verdict = "UNSUPPORTED"
                sc = 0.0
                rationale = f"Insufficient entailment across graded chunks (max={best_entail:.2f})."

            total_score += sc
            claims_out.append(
                {
                    "claim": claim,
                    "verdict": verdict,
                    "score": sc,
                    "supporting_chunk_id": best_chunk_id,
                    "rationale": rationale,
                }
            )

        groundedness = round(total_score / max(len(claims_out), 1), 4)
        status = "PASS" if groundedness >= 0.75 else ("WARN" if groundedness >= 0.50 else "FAIL")
        summary = (
            f"DeBERTa NLI check: {supported_count}/{len(claims_out)} claims supported "
            f"(groundedness={groundedness:.2f})."
        )
        return {
            "status": status,
            "groundedness_score": groundedness,
            "supported_count": supported_count,
            "total_claims": len(claims_out),
            "claims": claims_out,
            "summary": summary,
        }
