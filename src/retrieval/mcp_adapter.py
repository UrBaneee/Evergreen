"""DEV_SPEC §2.2/2.3 — MCPAdapter: the RAG-MCP-Server integration, currently a placeholder.

RAG-MCP-Server hasn't been wired into this project yet (per the 2026-07-07 decision: ship
FAISSDirectAdapter first, defer the MCP spike). This class exists to pin down the Protocol
contract ahead of time — wiring it up for real only requires implementing the MCP calls inside
the three methods below; none of the upstream qa/lifecycle code needs to change. The only place
callers need to switch is "which adapter to instantiate" (see wherever retrieval_adapter selection
happens, typically an application-assembly layer like app/ or a factory function — this file
doesn't assume where).

When running the Phase 2.2 spike, validate against DEV_SPEC's three-item checklist:
  (a) can it filter by status / domain_tags / valid_until
  (b) can it reliably return source metadata
  (c) can it support usage write-back
All three pass → replace the NotImplementedError below with real MCP tool calls.
Any one fails → keep using FAISSDirectAdapter rather than forcing the MCP integration.
"""

import sqlite3

from src.models.state_machine import ItemStatus, RETRIEVABLE_STATUSES
from src.retrieval.adapter import RetrievedItem

_NOT_WIRED = (
    "MCPAdapter is not yet connected to a live RAG-MCP-Server (see DEV_SPEC Phase 2.2 spike). "
    "Use FAISSDirectAdapter for now, or wire this method to the actual MCP tool call "
    "(retrieve_with_metadata) once the spike confirms status/domain_tags/valid_until filtering, "
    "metadata, and usage write-back all work."
)


class MCPAdapter:
    def __init__(self, conn: sqlite3.Connection, mcp_server_url: str | None = None):
        self.conn = conn
        self.mcp_server_url = mcp_server_url

    def retrieve_with_metadata(
        self, query: str, k: int = 5,
        allowed_statuses: frozenset[ItemStatus] = RETRIEVABLE_STATUSES,
        strict_active_only: bool = False,
    ) -> list[RetrievedItem]:
        raise NotImplementedError(_NOT_WIRED)

    def retrieve(
        self, query: str, k: int = 5,
        allowed_statuses: frozenset[ItemStatus] = RETRIEVABLE_STATUSES,
        strict_active_only: bool = False,
    ) -> list[str]:
        raise NotImplementedError(_NOT_WIRED)

    def record_usage(self, retrieved_ids: list[str], cited_ids: list[str] = ()) -> None:
        raise NotImplementedError(_NOT_WIRED)
