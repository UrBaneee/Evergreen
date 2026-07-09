"""DEV_SPEC Phase 2 acceptance criterion: the same contract test runs against both adapter
implementations, verifying that status-filtering behavior is identical whether the backend is
FAISSDirectAdapter or MCPAdapter.

MCPAdapter is currently a placeholder implementation (see the note in
src/retrieval/mcp_adapter.py), so its test cases are marked xfail (NotImplementedError) — this
isn't skipping the test, it's explicitly recording "this contract isn't satisfied yet, but the
test is already here waiting; once the real MCP call is wired up, removing the xfail marker is
the acceptance check."
"""

import sqlite3

import pytest

from src.models.entities import ItemKind, KnowledgeItem, SourceType
from src.models.state_machine import ItemStatus
from src.retrieval.faiss_adapter import FAISSDirectAdapter
from src.retrieval.mcp_adapter import MCPAdapter
from src.store import dal
from src.store.db import init_db

# one item per status, each with distinct content, so assertions can key off the returned item_id
# rather than guessing based on semantic similarity
_FIXTURE_ITEMS = {
    ItemStatus.ACTIVE: "The Query API rate limit is 600 requests per minute per key.",
    ItemStatus.DISPUTED: "Production deploys go through Jenkins according to policy documentation.",
    ItemStatus.STALE: "The Pro plan costs 499 dollars per month billed annually.",
    ItemStatus.CANDIDATE: "Draft note about a possible new onboarding checklist, not reviewed yet.",
    ItemStatus.PENDING_REVIEW: "Extracted claim about webhook retry backoff, awaiting owner confirmation.",
    ItemStatus.REJECTED: "An incorrect extraction about refund approval that the owner rejected.",
    ItemStatus.DEPRECATED: "An old superseded policy about VPN access to staging.",
}


def build_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    init_db(conn)
    for status, content in _FIXTURE_ITEMS.items():
        dal.create_item(conn, KnowledgeItem(
            id=f"item-{status.value}", content=content, kind=ItemKind.BUSINESS_RULE,
            source_type=SourceType.WIKI, source_ref=f"w-{status.value}", source_excerpt=content,
            owner="maya", domain_tags=["test"], valid_until=None, status=status,
        ))
    return conn


def make_faiss_adapter():
    return FAISSDirectAdapter(build_conn())


def make_mcp_adapter():
    return MCPAdapter(build_conn())


ADAPTERS = [
    pytest.param(make_faiss_adapter, id="faiss_direct"),
    pytest.param(make_mcp_adapter, id="mcp", marks=pytest.mark.xfail(
        raises=NotImplementedError, reason="MCPAdapter not yet wired (DEV_SPEC Phase 2.2 spike deferred)")),
]


@pytest.mark.parametrize("make_adapter", ADAPTERS)
def test_default_statuses_exclude_non_retrievable(make_adapter):
    adapter = make_adapter()
    results = adapter.retrieve_with_metadata("query API rate limit deploy policy", k=10)
    returned_ids = {r.item_id for r in results}
    for status in (ItemStatus.CANDIDATE, ItemStatus.PENDING_REVIEW,
                    ItemStatus.REJECTED, ItemStatus.DEPRECATED):
        assert f"item-{status.value}" not in returned_ids, \
            f"{status.value} item leaked into default-status retrieval results"


@pytest.mark.parametrize("make_adapter", ADAPTERS)
def test_default_statuses_include_active_disputed_stale(make_adapter):
    adapter = make_adapter()
    results = adapter.retrieve_with_metadata("query API rate limit deploy policy Pro plan", k=10)
    returned_ids = {r.item_id for r in results}
    for status in (ItemStatus.ACTIVE, ItemStatus.DISPUTED, ItemStatus.STALE):
        assert f"item-{status.value}" in returned_ids, \
            f"{status.value} item missing from default-status retrieval results"


@pytest.mark.parametrize("make_adapter", ADAPTERS)
def test_strict_active_only_excludes_disputed_and_stale(make_adapter):
    adapter = make_adapter()
    results = adapter.retrieve_with_metadata(
        "query API rate limit deploy policy Pro plan", k=10, strict_active_only=True)
    returned_ids = {r.item_id for r in results}
    assert f"item-{ItemStatus.ACTIVE.value}" in returned_ids
    assert f"item-{ItemStatus.DISPUTED.value}" not in returned_ids
    assert f"item-{ItemStatus.STALE.value}" not in returned_ids


@pytest.mark.parametrize("make_adapter", ADAPTERS)
def test_record_usage_does_not_raise(make_adapter):
    adapter = make_adapter()
    adapter.record_usage([f"item-{ItemStatus.ACTIVE.value}"], cited_ids=[f"item-{ItemStatus.ACTIVE.value}"])
