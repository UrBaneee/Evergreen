"""DEV_SPEC Phase 2.4 — loads the Phase 0-generated corpus into SQLite, directly as active items.

This is a "pre-structured" shortcut: it skips ① knowledge capture (LLM extraction judgment) and
② confirm-into-store (the human review queue), treating each raw document in its entirety as one
KnowledgeItem — just to get ④ (retrieval Q&A) working end to end and let Phase 2's acceptance
metric (recall@5) run. owner/domain_tags are filled in wherever seeded_defects.yaml has them;
otherwise (non-seeded documents) left blank — those fields are properly Phase 4's extraction
agent's job, and this script doesn't do that work for it.

Usage:
  python scripts/load_phase0_corpus.py --version v1                 # load + build the index
  python scripts/load_phase0_corpus.py --version v1 --reset         # wipe the old DB first, then load
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import yaml

ROOT_PATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_PATH))

from eval.corpus import load_corpus, render_doc_text  # noqa: E402
from src.models.entities import ItemKind, KnowledgeItem, SourceType  # noqa: E402
from src.models.state_machine import ItemStatus
from src.store import dal
from src.store.db import DEFAULT_DB_PATH, connect, init_db

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

_KIND_BY_TYPE = {"slack": ItemKind.QA_PAIR, "ticket": ItemKind.QA_PAIR, "wiki": ItemKind.BUSINESS_RULE}
_SOURCE_TYPE_BY_TYPE = {"slack": SourceType.SLACK, "ticket": SourceType.TICKET, "wiki": SourceType.WIKI}


def doc_id_of(target: dict) -> str:
    return f"{target['type'][0]}{target['index']:02d}"


def build_metadata_index(defects: list[dict], version: str) -> dict[str, dict]:
    """doc_id -> {"owner": str, "domain_tags": [str]}, covering only documents referenced in
    seeded_defects.yaml."""
    meta: dict[str, dict] = {}

    def merge(did, owner, tags):
        entry = meta.setdefault(did, {"owner": owner, "domain_tags": set()})
        entry["domain_tags"].update(tags)
        entry.setdefault("owner", owner)  # when a document has multiple seeded defects, owner is whichever appeared first

    for d in defects:
        if version not in d["versions"]:
            continue
        if d["kind"] == "stale":
            merge(doc_id_of(d["target"]), d["owner"], d["domain_tags"])
        elif d["kind"] == "contradiction":
            for side in ("side_a", "side_b"):
                s = d[side]
                merge(doc_id_of(s["target"]), s["owner"], d["domain_tags"])
        elif d["kind"] == "duplicate":
            for t in d["targets"]:
                merge(doc_id_of(t), d["owner"], d["domain_tags"])

    return {did: {"owner": v["owner"], "domain_tags": sorted(v["domain_tags"])} for did, v in meta.items()}


def make_item(doc: dict, meta: dict) -> KnowledgeItem:
    doc_id, doc_type = doc["doc_id"], doc["type"]
    content = render_doc_text(doc)
    entry = meta.get(doc_id, {})
    return KnowledgeItem(
        id=doc_id,
        content=content,
        kind=_KIND_BY_TYPE[doc_type],
        source_type=_SOURCE_TYPE_BY_TYPE[doc_type],
        source_ref=doc_id,
        source_excerpt=content[:200],
        owner=entry.get("owner"),
        domain_tags=entry.get("domain_tags", []),
        valid_until=None,  # Phase 2.4 makes no staleness judgment, always None; expiry detection is Phase 5's job
        status=ItemStatus.ACTIVE,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--reset", action="store_true", help="delete the existing DB file before rebuilding")
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = ap.parse_args()

    db_path = Path(args.db)
    if args.reset and db_path.exists():
        db_path.unlink()
        print(f"removed existing db at {db_path}")

    conn = connect(db_path)
    init_db(conn)

    defects = yaml.safe_load((DATA / "seeded_defects.yaml").read_text())["defects"]
    meta = build_metadata_index(defects, args.version)

    docs = load_corpus(args.version)
    inserted, skipped = 0, 0
    for doc_id in sorted(docs):
        if dal.get_item(conn, doc_id) is not None:
            skipped += 1
            continue
        dal.create_item(conn, make_item(docs[doc_id], meta))
        inserted += 1

    print(f"loaded {inserted} items ({skipped} already present, skipped) into {db_path}")
    print(f"total items in db: {len(dal.list_items(conn))}")
    with_owner = sum(1 for i in dal.list_items(conn) if i.owner)
    print(f"items with known owner/domain_tags (from seeded_defects.yaml): {with_owner}")
    conn.close()


if __name__ == "__main__":
    main()
