"""Shared corpus loading/rendering utilities, used by both scripts/build_golden_set.py and
eval/pipelines/* — avoids "rendering a document back to readable text" being written twice and
quietly drifting out of sync.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def render_doc_text(doc: dict) -> str:
    """Renders generated corpus records back into human-readable full text, shared by retrieval,
    LLM extraction, and citation validation."""
    c = doc["content"]
    if doc["type"] == "expert_answer":
        # Phase 6 flywheel: a structured expert answer is written straight into SQLite, not into
        # the static corpus (data/generated/v1) — so citation validation
        # (judges._render_cited_docs) would look up the doc_id, fail to find it, and wrongly
        # flag it as "cited a nonexistent document." The caller wraps the new KnowledgeItem with
        # this type and stuffs it into docs_by_id so citation validation can see its real content
        # instead of treating it as a hallucination.
        return c["statement"]
    if doc["type"] == "slack":
        header = f"#{c['channel']} — {c['topic_summary']}\n\n"
        body = "\n".join(f"[{m['ts']}] {m['user']}: {m['text']}" for m in c["messages"])
        return header + body
    if doc["type"] == "wiki":
        return f"# {c['title']}\n(author: {c['author']}, last updated: {c['last_updated']})\n\n{c['content_markdown']}"
    if doc["type"] == "ticket":
        header = f"[{c['ticket_id']}] {c['title']} (requester: {c['requester']}, assignee: {c['assignee']}, status: {c['status']})\n\n"
        body = "\n".join(f"[{m['ts']}] {m['author']}: {m['text']}" for m in c["comments"])
        return header + body
    raise ValueError(doc["type"])


def load_corpus(version: str) -> dict[str, dict]:
    """The full corpus for a version, as {doc_id: full doc record (including seeded_defects/content)}."""
    out_root = DATA / "generated" / version
    manifest = json.loads((out_root / "manifest.json").read_text())
    docs = {}
    for entry in manifest:
        rec = json.loads((ROOT / entry["path"]).read_text())
        docs[rec["doc_id"]] = rec
    return docs
