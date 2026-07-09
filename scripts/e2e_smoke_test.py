"""DEV_SPEC Phase 4.4 — end-to-end smoke test: raw JSON -> extract -> confirm -> stored ->
retrievable and citable by module ④.

A single, reproducible script that cleans up the test item it creates when it's done (leaves no
trace in the real KB).

Usage:
  python scripts/e2e_smoke_test.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from eval.corpus import load_corpus  # noqa: E402
from src.extraction.extract import extract_from_doc  # noqa: E402
from src.models.entities import ItemKind, KnowledgeItem, SourceType  # noqa: E402
from src.models.state_machine import ItemStatus  # noqa: E402
from src.qa.pipeline import call_model, finalize  # noqa: E402
from src.retrieval.faiss_adapter import FAISSDirectAdapter  # noqa: E402
from src.store import dal  # noqa: E402
from src.store.db import connect  # noqa: E402

TEST_DOC_ID = "s03"  # carries a seeded defect (stale-002), single-topic content that's easy to assert on
TEST_ITEM_ID = "smoketest-s03-x1"


def check(label: str, condition: bool):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    if not condition:
        raise SystemExit(f"smoke test failed at: {label}")


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()
    conn = connect()

    # clean up a test item possibly left over from a previous run
    if dal.get_item(conn, TEST_ITEM_ID) is not None:
        conn.execute("DELETE FROM knowledge_items WHERE id = ?", (TEST_ITEM_ID,))
        conn.commit()

    print(f"1. Extract from raw doc {TEST_DOC_ID}")
    docs = load_corpus("v1")
    extractions, _ = extract_from_doc(client, docs[TEST_DOC_ID])
    check("extraction produced at least one candidate", len(extractions) >= 1)
    e = extractions[0]
    print(f"   -> {e['statement'][:100]}...")

    print("\n2. Create as candidate, push to pending_review")
    item = KnowledgeItem(
        id=TEST_ITEM_ID, content=e["statement"], kind=ItemKind(e["kind"]),
        source_type=SourceType.SLACK, source_ref=TEST_DOC_ID, source_excerpt=e["statement"][:200],
        owner=e["owner"], domain_tags=e["domain_tags"], valid_until=None, status=ItemStatus.CANDIDATE,
    )
    dal.create_item(conn, item)
    dal.transition_item_status(conn, TEST_ITEM_ID, ItemStatus.PENDING_REVIEW)
    check("item is pending_review", dal.get_item(conn, TEST_ITEM_ID).status == ItemStatus.PENDING_REVIEW)

    print("\n3. Confirm (simulates a reviewer clicking Confirm)")
    dal.transition_item_status(conn, TEST_ITEM_ID, ItemStatus.ACTIVE)
    check("item is active", dal.get_item(conn, TEST_ITEM_ID).status == ItemStatus.ACTIVE)

    print("\n4. Retrieval: is the new item findable via FAISSDirectAdapter?")
    adapter = FAISSDirectAdapter(conn)  # rebuild the index so it picks up the item that just went active
    results = adapter.retrieve_with_metadata("What's our policy on Friday production deploys?", k=5)
    check("new item appears in retrieval results", any(r.item_id == TEST_ITEM_ID for r in results))

    print("\n5. QA pipeline: can it cite the new item in an answer?")
    raw, _ = call_model(client, adapter, "Can I deploy a small change to prod on Friday?", k=5)
    result = finalize(raw)
    check("answer cites the new item", TEST_ITEM_ID in result.cited_item_ids)
    check("answer is not empty (not refused)", not result.refused and len(result.answer) > 0)
    print(f"   tier={result.tier.value}, answer: {result.answer[:150]}...")

    print("\n6. Cleanup")
    conn.execute("DELETE FROM knowledge_items WHERE id = ?", (TEST_ITEM_ID,))
    conn.commit()
    check("test item removed", dal.get_item(conn, TEST_ITEM_ID) is None)

    print("\n=== ALL STEPS PASSED — raw JSON -> extract -> confirm -> active -> retrievable & citable ===")


if __name__ == "__main__":
    main()
