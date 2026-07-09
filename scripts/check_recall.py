"""DEV_SPEC Phase 2 acceptance criterion: recall@5 >= 0.85 on the golden set's answerable
questions, computed using the real retrieval layer (FAISSDirectAdapter, not the TF-IDF used by
Phase 1's naive baseline).

Usage:
  python scripts/check_recall.py --version v1 --k 5
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics.retrieval import compute  # noqa: E402
from src.retrieval.faiss_adapter import FAISSDirectAdapter  # noqa: E402
from src.store.db import DEFAULT_DB_PATH, connect  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH))
    args = ap.parse_args()

    golden_path = ROOT / "eval" / f"golden_set.{args.version}.jsonl"
    items = [json.loads(line) for line in golden_path.read_text().splitlines() if line.strip()]

    conn = connect(Path(args.db))
    adapter = FAISSDirectAdapter(conn)

    records = []
    for item in items:
        retrieved = [r.item_id for r in adapter.retrieve_with_metadata(item["question"], k=args.k)]
        records.append({**item, "retrieved_doc_ids": retrieved})

    result = compute(records, k=args.k)
    print(json.dumps(result, indent=2))

    threshold = 0.85
    if result["recall_at_k"] is None:
        print("no scoped samples (all golden items have empty expected_citations)")
    elif result["recall_at_k"] >= threshold:
        print(f"PASS: recall@{args.k} = {result['recall_at_k']:.3f} >= {threshold}")
    else:
        print(f"FAIL: recall@{args.k} = {result['recall_at_k']:.3f} < {threshold} "
              f"— tune hybrid weights before moving to next phase (DEV_SPEC Phase 2 acceptance)")
        # list the missed questions to make debugging easier
        for r in records:
            if r["expected_citations"] and not set(r["expected_citations"]).issubset(set(r["retrieved_doc_ids"])):
                print(f"  MISS {r['id']}: expected {r['expected_citations']}, got {r['retrieved_doc_ids']}")


if __name__ == "__main__":
    main()
