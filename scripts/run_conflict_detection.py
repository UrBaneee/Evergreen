"""DEV_SPEC Phase 5.1 — runs one pass of conflict detection; dispositions are written straight
back to SQLite.

Usage:
  python scripts/run_conflict_detection.py --k 4
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.lifecycle.conflict_detection import run_conflict_detection  # noqa: E402
from src.retrieval.faiss_adapter import FAISSDirectAdapter  # noqa: E402
from src.store.db import connect  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()

    conn = connect()
    adapter = FAISSDirectAdapter(conn)

    result = run_conflict_detection(client, conn, adapter, k=args.k)

    print(f"examined {result['n_pairs_examined']} pairs")
    print("counts:", result["counts"])
    print()
    for line in result["log"]:
        print(" ", line)

    total_in = sum(u.input_tokens + (u.cache_creation_input_tokens or 0) for u in result["usage"])
    total_out = sum(u.output_tokens for u in result["usage"])
    cost = total_in / 1e6 * 3.0 + total_out / 1e6 * 15.0  # Sonnet 5 non-intro rate as safe upper bound
    print(f"\ncost estimate: ${cost:.3f}")

    log_path = ROOT / "eval" / "reports" / "conflict_detection_log.json"
    log_path.write_text(json.dumps({k: v for k, v in result.items() if k != "usage"}, indent=2, ensure_ascii=False))
    print(f"log written to {log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
