"""DEV_SPEC Phase 4.3 — extraction quality eval: precision and recall.

The judge uses opus-4-8 (a different model than the sonnet-5 used for extraction — anti-self-
preference, same principle as eval/judges.py).

Recall: out of 10 seeded defects on the Slack side (stale-002/004, conflict-001/side_a,
conflict-002/side_a, conflict-003/side_b, conflict-004/side_a, conflict-005/side_a&b, one target
each from dup-001/dup-002), did at least one extraction genuinely capture the substance of the
original statement.

Precision: out of all 67 extractions, how many are genuinely solid, specific institutional
knowledge (not noise/hallucination/too vague).

Usage:
  python scripts/eval_extraction.py
"""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

JUDGE_MODEL = "claude-opus-4-8"

_RECALL_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"captured": {"type": "boolean"}, "rationale": {"type": "string"}},
    "required": ["captured", "rationale"],
}

_PRECISION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"genuine": {"type": "boolean"}, "rationale": {"type": "string"}},
    "required": ["genuine", "rationale"],
}


def doc_id_of(target: dict) -> str:
    return f"{target['type'][0]}{target['index']:02d}"


def check_recall(client, ground_truth: str, candidate_statements: list[str]) -> dict:
    prompt = (f"GROUND TRUTH FACT:\n{ground_truth}\n\n"
              f"CANDIDATE EXTRACTIONS FROM THE SAME SOURCE THREAD:\n" +
              "\n".join(f"- {s}" for s in candidate_statements) +
              "\n\nDoes at least one candidate extraction capture the substance of the ground truth "
              "fact (doesn't need to be word-for-word, just substantively the same claim)?")
    resp = client.messages.create(
        model=JUDGE_MODEL, max_tokens=500,
        thinking={"type": "adaptive"}, output_config={"effort": "low", "format": {"type": "json_schema", "schema": _RECALL_SCHEMA}},
        system="You check whether a specific fact was captured by any of a set of candidate extractions.",
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text), resp.usage


def check_precision(client, statement: str, owner: str, domain_tags: list[str]) -> dict:
    prompt = (f"EXTRACTED STATEMENT: {statement}\nATTRIBUTED OWNER: {owner}\nDOMAIN TAGS: {domain_tags}\n\n"
              "Is this a genuine, specific, self-contained piece of institutional knowledge worth "
              "keeping in a company knowledge base? Answer false if it's vague, generic advice, "
              "chit-chat, or something that doesn't stand on its own without the original conversation.")
    resp = client.messages.create(
        model=JUDGE_MODEL, max_tokens=500,
        thinking={"type": "adaptive"}, output_config={"effort": "low", "format": {"type": "json_schema", "schema": _PRECISION_SCHEMA}},
        system="You grade whether an extracted knowledge item is genuine and specific enough to keep.",
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text), resp.usage


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()

    extraction_log = json.loads((ROOT / "eval" / "reports" / "extraction_log.json").read_text())
    defects = yaml.safe_load((ROOT / "data" / "seeded_defects.yaml").read_text())["defects"]

    by_source: dict[str, list[str]] = {}
    for e in extraction_log:
        by_source.setdefault(e["source"], []).append(e["statement"])

    # ── Recall: seeded defects on the Slack side ──
    slack_ground_truths = []  # (doc_id, statement)
    for d in defects:
        if "v1" not in d["versions"]:
            continue
        if d["kind"] == "stale" and d["target"]["type"] == "slack":
            slack_ground_truths.append((doc_id_of(d["target"]), d["statement"]))
        elif d["kind"] == "contradiction":
            for side in ("side_a", "side_b"):
                if d[side]["target"]["type"] == "slack":
                    slack_ground_truths.append((doc_id_of(d[side]["target"]), d[side]["statement"]))
        elif d["kind"] == "duplicate":
            for t in d["targets"]:
                if t["type"] == "slack":
                    slack_ground_truths.append((doc_id_of(t), d["statement"]))

    usage_log = []
    recall_hits = 0
    print(f"=== Recall: {len(slack_ground_truths)} seeded slack ground-truth facts ===")
    for doc_id, statement in slack_ground_truths:
        candidates = by_source.get(doc_id, [])
        if not candidates:
            print(f"  {doc_id}: NO EXTRACTIONS AT ALL from this doc — miss")
            continue
        result, usage = check_recall(client, statement, candidates)
        usage_log.append(usage)
        recall_hits += result["captured"]
        print(f"  {doc_id}: captured={result['captured']}")
    recall = recall_hits / len(slack_ground_truths)
    print(f"\nrecall: {recall:.1%} ({recall_hits}/{len(slack_ground_truths)})")

    # ── Precision: all extractions ──
    print(f"\n=== Precision: {len(extraction_log)} total extractions ===")
    genuine_count = 0
    not_genuine = []
    for e in extraction_log:
        result, usage = check_precision(client, e["statement"], e["owner"], e["domain_tags"])
        usage_log.append(usage)
        genuine_count += result["genuine"]
        if not result["genuine"]:
            not_genuine.append((e["item_id"], result["rationale"]))
    precision = genuine_count / len(extraction_log)
    print(f"precision: {precision:.1%} ({genuine_count}/{len(extraction_log)})")
    if not_genuine:
        print("not genuine:")
        for item_id, rationale in not_genuine:
            print(f"  {item_id}: {rationale}")

    total_in = sum(u.input_tokens + (u.cache_creation_input_tokens or 0) for u in usage_log)
    total_out = sum(u.output_tokens for u in usage_log)
    cost = total_in / 1e6 * 5.0 + total_out / 1e6 * 25.0
    print(f"\ncost estimate: ${cost:.3f}")

    print("\n=== DEV_SPEC acceptance ===")
    print(f"precision >= 85%: {'PASS' if precision >= 0.85 else 'FAIL'} ({precision:.1%})")
    print(f"recall >= 70%: {'PASS' if recall >= 0.70 else 'FAIL'} ({recall:.1%})")


if __name__ == "__main__":
    main()
