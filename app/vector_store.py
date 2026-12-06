"""Persistent ChromaDB Vector Store with BGE embeddings, hybrid lexical scoring, and MMR diversity."""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any

import chromadb

from app.config import CHROMA_PERSIST_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from app.schemas import CorpusStatsResponse, DocumentMetadata

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "why", "with", "does", "did",
}


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {t for t in tokens if t not in _STOPWORDS}


class VectorStoreManager:
    """Manages ChromaDB persistent storage, embeddings, and hybrid MMR retrieval."""

    def __init__(self, persist_dir: str | None = None, collection_name: str = COLLECTION_NAME) -> None:
        self.persist_dir = str(persist_dir or CHROMA_PERSIST_DIR)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=self.persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder: Any = None

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._embedder = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(EMBEDDING_MODEL)
        return self._embedder

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_embedder()
        vecs = model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        model = self._get_embedder()
        # BGE models use a query instruction prefix for asymmetric passage retrieval
        prefixed = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge" in EMBEDDING_MODEL.lower()
            else query
        )
        vec = model.encode([prefixed], normalize_embeddings=True, show_progress_bar=False)[0]
        return vec.tolist()

    def add_document_chunks(self, doc_meta: DocumentMetadata, chunk_records: list[dict[str, Any]]) -> int:
        """Delete any previous chunks with same filename/doc_id, then index new chunks."""
        if not chunk_records:
            return 0

        # Replace existing chunks from same filename so re-uploads remain idempotent
        existing = self._collection.get(where={"filename": doc_meta.filename}, include=[])
        if existing and existing.get("ids"):
            self._collection.delete(ids=existing["ids"])

        ids = [c["chunk_id"] for c in chunk_records]
        texts = [c["text"] for c in chunk_records]
        metadatas = []
        for c in chunk_records:
            md = dict(c["metadata"])
            md["char_count"] = doc_meta.char_count
            md["chunk_count"] = doc_meta.chunk_count
            md["ingested_at"] = doc_meta.ingested_at
            metadatas.append(md)

        embeddings = self.embed_passages(texts)

        # Upsert in batches of 100
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self._collection.upsert(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )
        return len(ids)

    def clear_corpus(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def delete_document(self, filename: str) -> int:
        """Delete all chunks belonging to a filename."""
        existing = self._collection.get(where={"filename": filename}, include=[])
        ids = existing.get("ids", []) if existing else []
        if ids:
            self._collection.delete(ids=ids)
        return len(ids)

    def get_corpus_stats(self) -> CorpusStatsResponse:
        """Aggregate document and chunk counts across all four required file categories."""
        total_chunks = self._collection.count()
        counts_by_type = {"long_pdf": 0, "short_pdf": 0, "txt": 0, "image": 0}
        chunks_by_type = {"long_pdf": 0, "short_pdf": 0, "txt": 0, "image": 0}
        docs_map: dict[str, DocumentMetadata] = {}

        if total_chunks > 0:
            data = self._collection.get(include=["metadatas"])
            for md in data.get("metadatas") or []:
                fname = str(md.get("filename", "unknown"))
                ftype = str(md.get("file_type", "txt"))
                if ftype not in chunks_by_type:
                    chunks_by_type[ftype] = 0
                    counts_by_type[ftype] = 0
                chunks_by_type[ftype] += 1

                if fname not in docs_map:
                    counts_by_type[ftype] += 1
                    docs_map[fname] = DocumentMetadata(
                        doc_id=str(md.get("doc_id", "")),
                        filename=fname,
                        file_type=ftype,  # type: ignore[arg-type]
                        page_count=int(md.get("page_count", 1)),
                        char_count=int(md.get("char_count", 0)),
                        chunk_count=int(md.get("chunk_count", 1)),
                        ocr_used=bool(md.get("ocr_used", False)),
                        source_url=md.get("source_url") or None,
                        ingested_at=str(md.get("ingested_at", datetime.now(timezone.utc).isoformat())),
                    )

        docs_list = sorted(docs_map.values(), key=lambda d: (d.file_type, d.filename))
        return CorpusStatsResponse(
            total_documents=len(docs_list),
            total_chunks=total_chunks,
            counts_by_type=counts_by_type,
            chunks_by_type=chunks_by_type,
            documents=docs_list,
        )

    def search(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
        """
        Retrieve top-k diverse chunks using ChromaDB dense cosine similarity +
        lightweight lexical overlap boost + Maximal Marginal Relevance (MMR).
        """
        total_chunks = self._collection.count()
        if total_chunks == 0:
            return []

        query_vec = self.embed_query(query)
        candidate_k = min(max(top_k * 3, 14), total_chunks)

        res = self._collection.query(
            query_embeddings=[query_vec],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances", "embeddings"],
        )

        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        embs = res["embeddings"][0] if res.get("embeddings") is not None else [None] * len(ids)

        q_tokens = _tokenize(query)
        candidates: list[dict[str, Any]] = []

        for cid, text, md, dist, emb in zip(ids, docs, metas, dists, embs):
            # Chroma cosine distance = 1 - cosine_similarity
            cosine_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            doc_tokens = _tokenize(text)
            lexical_cov = (len(q_tokens & doc_tokens) / max(len(q_tokens), 1)) if q_tokens else 0.0
            hybrid_score = 0.84 * cosine_sim + 0.16 * lexical_cov
            candidates.append(
                {
                    "chunk_id": cid,
                    "doc_id": str(md.get("doc_id", "")),
                    "filename": str(md.get("filename", "unknown")),
                    "file_type": str(md.get("file_type", "txt")),
                    "page_or_section": str(md.get("page_or_section", "Segment 1")),
                    "text": text,
                    "vector_score": round(cosine_sim, 4),
                    "hybrid_score": round(hybrid_score, 4),
                    "_emb": emb,
                }
            )

        # Lightweight MMR selection to avoid duplicate adjacent chunks crowding out multi-doc evidence
        selected: list[dict[str, Any]] = []
        remaining = list(candidates)
        lambda_mmr = 0.85

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_mmr = -math.inf
            for idx, cand in enumerate(remaining):
                rel = cand["hybrid_score"]
                max_sim_to_sel = 0.0
                if selected and cand["_emb"] is not None:
                    c_vec = cand["_emb"]
                    for sel in selected:
                        s_vec = sel.get("_emb")
                        if s_vec is not None:
                            dot = sum(float(a) * float(b) for a, b in zip(c_vec, s_vec))
                            max_sim_to_sel = max(max_sim_to_sel, dot)
                mmr_score = lambda_mmr * rel - (1.0 - lambda_mmr) * max_sim_to_sel
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            chosen = remaining.pop(best_idx)
            selected.append(chosen)

        for item in selected:
            item.pop("_emb", None)
        for rem in remaining:
            rem.pop("_emb", None)

        return selected
