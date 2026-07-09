"""DAL smoke tests: round-trip storage, state transitions going through the DAL are still caught
by the state machine, usage counters accumulate correctly. Each test uses an in-memory SQLite
(:memory:), fully isolated from the others.
"""

import sqlite3

import pytest

from src.models.entities import ItemKind, KnowledgeItem, SourceType
from src.models.state_machine import IllegalTransitionError, ItemStatus
from src.store import dal
from src.store.db import init_db


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    init_db(c)
    yield c
    c.close()


def make_item(item_id="item-1", status=ItemStatus.ACTIVE):
    return KnowledgeItem(
        id=item_id, content="Deploys must go through Flowdeck.", kind=ItemKind.BUSINESS_RULE,
        source_type=SourceType.WIKI, source_ref="w01", source_excerpt="Deploys must go through Flowdeck.",
        owner="maya", domain_tags=["deployment", "ci-cd"], valid_until=None, status=status,
    )


def test_create_and_get_item_roundtrip(conn):
    item = make_item()
    dal.create_item(conn, item)
    fetched = dal.get_item(conn, "item-1")
    assert fetched.id == "item-1"
    assert fetched.domain_tags == ["deployment", "ci-cd"]
    assert fetched.status == ItemStatus.ACTIVE


def test_get_missing_item_returns_none(conn):
    assert dal.get_item(conn, "does-not-exist") is None


def test_list_items_filters_by_status(conn):
    dal.create_item(conn, make_item("active-1", ItemStatus.ACTIVE))
    dal.create_item(conn, make_item("stale-1", ItemStatus.STALE))
    dal.create_item(conn, make_item("cand-1", ItemStatus.CANDIDATE))

    retrievable = dal.list_items(conn, statuses={ItemStatus.ACTIVE, ItemStatus.STALE})
    assert {i.id for i in retrievable} == {"active-1", "stale-1"}


def test_transition_via_dal_enforces_state_machine(conn):
    dal.create_item(conn, make_item("item-1", ItemStatus.ACTIVE))
    dal.transition_item_status(conn, "item-1", ItemStatus.DISPUTED)  # legal
    assert dal.get_item(conn, "item-1").status == ItemStatus.DISPUTED

    with pytest.raises(IllegalTransitionError):
        dal.transition_item_status(conn, "item-1", ItemStatus.REJECTED)  # illegal from disputed


def test_transition_missing_item_raises_keyerror(conn):
    with pytest.raises(KeyError):
        dal.transition_item_status(conn, "no-such-item", ItemStatus.ACTIVE)


def test_record_usage_increments_counts(conn):
    dal.create_item(conn, make_item("item-1"))
    dal.create_item(conn, make_item("item-2"))

    dal.record_usage(conn, retrieved_ids=["item-1", "item-2"], cited_ids=["item-1"])

    item1 = dal.get_item(conn, "item-1")
    item2 = dal.get_item(conn, "item-2")
    assert item1.retrieved_count == 1 and item1.cited_count == 1 and item1.last_cited_at is not None
    assert item2.retrieved_count == 1 and item2.cited_count == 0 and item2.last_cited_at is None

    dal.record_usage(conn, retrieved_ids=["item-1"])
    assert dal.get_item(conn, "item-1").retrieved_count == 2
