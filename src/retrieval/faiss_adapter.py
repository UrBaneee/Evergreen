"""DEV_SPEC §2.3 — FAISSDirectAdapter: a FAISS vector index managed directly by Evergreen,
with SQLite metadata filtering on top.

Embeddings use a local sentence-transformers model (all-MiniLM-L6-v2), no external API call —
the Claude API itself doesn't expose an embeddings endpoint, and a real hosted-embedding
integration would mean picking Voyage/OpenAI; for now a local model gets Phase 2 working end to
end without incurring extra API cost.

Scaling note: the corpus is currently tiny (tens of items), so retrieval just scores similarity
against the full index, filters by status, and truncates to top-k — there's no "filter the index
to a status subset before searching" optimization. This needs a redesign once item counts grow
(e.g. per-status indexes, or a vector store with native metadata filtering) — explicitly flagged
here as not a long-term solution.
"""

import sqlite3

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from src.models.state_machine import ItemStatus, RETRIEVABLE_STATUSES
from src.retrieval.adapter import RetrievedItem
from src.store import dal

_MODEL_NAME = "all-MiniLM-L6-v2"


class FAISSDirectAdapter:
    def __init__(self, conn: sqlite3.Connection, model_name: str = _MODEL_NAME):
        self.conn = conn
        self.model = SentenceTransformer(model_name)
        self.item_ids: list[str] = []
        self.index: faiss.Index | None = None
        self.refresh()

    def refresh(self) -> None:
        """Full index rebuild. The corpus is small, so a rebuild is simpler and more reliable
        than incremental maintenance; revisit once item counts grow."""
        items = dal.list_items(self.conn, statuses=None)
        self.item_ids = [item.id for item in items]
        dim = self.model.get_embedding_dimension()
        self.index = faiss.IndexFlatIP(dim)  # inner product of normalized vectors = cosine similarity
        if items:
            vectors = self.model.encode([item.content for item in items], normalize_embeddings=True)
            self.index.add(np.asarray(vectors, dtype=np.float32))

    def _search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self.item_ids:
            return []
        qvec = self.model.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = self.index.search(qvec, min(k, len(self.item_ids)))
        return [(self.item_ids[i], float(s)) for s, i in zip(scores[0], indices[0]) if i != -1]

    def retrieve_with_metadata(
        self, query: str, k: int = 5,
        allowed_statuses: frozenset[ItemStatus] = RETRIEVABLE_STATUSES,
        strict_active_only: bool = False,
    ) -> list[RetrievedItem]:
        effective_statuses = {ItemStatus.ACTIVE} if strict_active_only else set(allowed_statuses)
        # Search a broad candidate pool over the full index first, then filter by status and
        # truncate to k (searching the full index is fine at this scale — see the class
        # docstring's scaling note).
        candidates = self._search(query, k=len(self.item_ids))
        results = []
        for item_id, score in candidates:
            item = dal.get_item(self.conn, item_id)
            if item is None or item.status not in effective_statuses:
                continue
            results.append(RetrievedItem(
                item_id=item.id, content=item.content, source_ref=item.source_ref,
                source_type=item.source_type.value, owner=item.owner,
                domain_tags=item.domain_tags, status=item.status.value,
                valid_until=item.valid_until, score=score,
            ))
            if len(results) >= k:
                break
        return results

    def retrieve(
        self, query: str, k: int = 5,
        allowed_statuses: frozenset[ItemStatus] = RETRIEVABLE_STATUSES,
        strict_active_only: bool = False,
    ) -> list[str]:
        return [r.content for r in self.retrieve_with_metadata(query, k, allowed_statuses, strict_active_only)]

    def record_usage(self, retrieved_ids: list[str], cited_ids: list[str] = ()) -> None:
        dal.record_usage(self.conn, retrieved_ids, cited_ids)
