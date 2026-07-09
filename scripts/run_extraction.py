"""DEV_SPEC Phase 4.1 — runs extraction over the entire v1 Slack corpus; candidates advance to
pending_review.

New items use the id format {doc_id}-x{n}, a distinct KnowledgeItem from the whole-document item
loaded by Phase 2.4 (id={doc_id}) — deliberately not overwriting the existing whole-document items
that the golden set's citations still depend on (see the scope decision made earlier).

Usage:
  python scripts/run_extraction.py
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from eval.corpus import load_corpus  # noqa: E402
from src.corpus_dates import FICTIONAL_TODAY  # noqa: E402
from src.extraction.extract import extract_from_doc  # noqa: E402
from src.models.entities import ItemKind, KnowledgeItem, SourceType  # noqa: E402
from src.models.state_machine import ItemStatus  # noqa: E402
from src.store import dal  # noqa: E402
from src.store.db import connect  # noqa: E402


def compute_valid_until(days: int | None) -> str | None:
    if days is None:
        return None
    today = datetime.strptime(FICTIONAL_TODAY, "%Y-%m-%d")
    return (today + timedelta(days=days)).strftime("%Y-%m-%d")


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()
    conn = connect()

    docs = load_corpus("v1")
    slack_doc_ids = sorted(d for d in docs if docs[d]["type"] == "slack")

    log, usage_log = [], []
    for doc_id in slack_doc_ids:
        extractions, usage = extract_from_doc(client, docs[doc_id])
        usage_log.append(usage)
        for n, e in enumerate(extractions, 1):
            item_id = f"{doc_id}-x{n}"
            item = KnowledgeItem(
                id=item_id, content=e["statement"],
                kind=ItemKind(e["kind"]), source_type=SourceType.SLACK, source_ref=doc_id,
                source_excerpt=e["statement"][:200], owner=e["owner"], domain_tags=e["domain_tags"],
                valid_until=compute_valid_until(e["suggested_valid_until_days"]),
                status=ItemStatus.CANDIDATE,
            )
            dal.create_item(conn, item)
            dal.transition_item_status(conn, item_id, ItemStatus.PENDING_REVIEW)
            log.append({"item_id": item_id, "source": doc_id, "owner": e["owner"],
                        "domain_tags": e["domain_tags"], "valid_until": item.valid_until,
                        "statement": e["statement"]})
        print(f"{doc_id}: {len(extractions)} extraction(s) -> pending_review")

    total_in = sum(u.input_tokens + (u.cache_creation_input_tokens or 0) for u in usage_log)
    total_out = sum(u.output_tokens for u in usage_log)
    cost = total_in / 1e6 * 3.0 + total_out / 1e6 * 15.0
    print(f"\n{len(log)} candidates created across {len(slack_doc_ids)} threads")
    print(f"cost estimate: ${cost:.3f}")

    log_path = ROOT / "eval" / "reports" / "extraction_log.json"
    log_path.write_text(json.dumps(log, indent=2, ensure_ascii=False))
    print(f"log written to {log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
