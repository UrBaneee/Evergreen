"""DEV_SPEC §2.3 — the retrieval_adapter Protocol.

Upstream code (the QA pipeline, lifecycle patrol) only depends on this Protocol and doesn't care
whether the underlying implementation is FAISSDirectAdapter or a future MCPAdapter — this is
exactly what isolates the RAG-MCP-Server integration risk (see DEV_SPEC's risk table).

Semantics of the two query parameters (DEV_SPEC §1.2/2.3 hard constraints):
- allowed_statuses: QA defaults to {active, disputed, stale} — disputed/stale items are allowed to
  be retrieved, but when cited the tier must be capped at MEDIUM by the upstream QA logic
  (that's Phase 3's job, not this module's).
- strict_active_only: for special cases (e.g. an admin view of "currently valid knowledge", or
  certain eval scenarios) that want active items only.
"""

from dataclasses import dataclass
from typing import Protocol

from src.models.state_machine import ItemStatus, RETRIEVABLE_STATUSES


@dataclass
class RetrievedItem:
    item_id: str
    content: str
    source_ref: str
    source_type: str
    owner: str | None
    domain_tags: list[str]
    status: str
    valid_until: str | None
    score: float


class RetrievalAdapter(Protocol):
    def retrieve(
        self, query: str, k: int = 5,
        allowed_statuses: set[ItemStatus] = RETRIEVABLE_STATUSES,
        strict_active_only: bool = False,
    ) -> list[str]:
        """Lightweight form: returns only the plain-text content of hits, no metadata."""
        ...

    def retrieve_with_metadata(
        self, query: str, k: int = 5,
        allowed_statuses: set[ItemStatus] = RETRIEVABLE_STATUSES,
        strict_active_only: bool = False,
    ) -> list[RetrievedItem]:
        """Full form: Evergreen's Q&A/patrol paths should always use this, not retrieve() —
        without metadata there's no way to do tier capping or citation traceability."""
        ...

    def record_usage(self, retrieved_ids: list[str], cited_ids: list[str] = ()) -> None:
        """Write back usage stats after retrieval/citation (DEV_SPEC §2.5)."""
        ...
