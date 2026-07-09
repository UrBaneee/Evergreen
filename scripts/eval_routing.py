"""DEV_SPEC Phase 6 acceptance criterion: routing match accuracy >= 90%.

Usage:
  python scripts/eval_routing.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    from src.routing.matcher import route_question

    client = anthropic.Anthropic()
    items = [json.loads(l) for l in (ROOT / "eval" / "golden_set.v1.jsonl").read_text().splitlines() if l.strip()]
    no_answer = [i for i in items if i["category"] == "no_answer_route"]

    results = []
    correct = 0
    for item in no_answer:
        routing, usage = route_question(client, item["question"])
        is_correct = routing["matched_handle"] == item["expected_route_to"]
        correct += is_correct
        results.append({"id": item["id"], "question": item["question"],
                         "expected": item["expected_route_to"], "got": routing["matched_handle"],
                         "inferred_tags": routing["domain_tags"], "correct": is_correct})
        print(f"[{'OK' if is_correct else 'MISS'}] {item['id']}: expected={item['expected_route_to']} "
              f"got={routing['matched_handle']} (tags={routing['domain_tags']})")

    accuracy = correct / len(no_answer)
    print(f"\nrouting accuracy: {accuracy:.1%} ({correct}/{len(no_answer)})")
    print(f"DEV_SPEC threshold >= 90%: {'PASS' if accuracy >= 0.9 else 'FAIL'}")

    out_path = ROOT / "eval" / "reports" / "routing_eval.json"
    out_path.write_text(json.dumps({"accuracy": accuracy, "results": results}, indent=2, ensure_ascii=False))
    print(f"written to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
