"""Fixes a mis-grading that came out of scripts/run_flywheel.py's first run: for the 8 answered
items in round 2, the judge's docs_by_id was the static corpus (eval/corpus.load_corpus), which
can't see expert answers (the expert-gs-* KnowledgeItems only live in SQLite), so every genuinely
correct citation was mis-graded as "cited a nonexistent document -> hallucination." On top of
that, the judge's ground truth was still the golden set's original notes ("not in the corpus,
should refuse and route") — a statement that's stale after the answer was captured, and shouldn't
be used to grade round 2.

This script doesn't rerun retrieval/generation (round1 and round2's retrieval+answer were both
fine — the problem was purely in grading); it only re-calls the judge for the 8 "answered" items
in round 2:
  1. extend docs_by_id with the real content of expert-gs-* (read from SQLite)
  2. swap the ground truth for the expert answer's statement, instead of the stale notes

Usage:
  python scripts/rejudge_flywheel.py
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

    from eval import judges
    from eval.corpus import load_corpus, render_doc_text
    from eval.metrics import citation, refusal
    from src.store import dal
    from src.store.db import connect

    client = anthropic.Anthropic()
    report = json.loads((ROOT / "eval" / "reports" / "flywheel_v1.json").read_text())
    golden_items = {json.loads(l)["id"]: json.loads(l)
                    for l in (ROOT / "eval" / "golden_set.v1.jsonl").read_text().splitlines() if l.strip()}

    docs_by_id = load_corpus("v1")
    conn = connect()
    expert_items = {it.id: it for it in dal.list_items(conn) if it.id.startswith("expert-")}
    for item_id, it in expert_items.items():
        docs_by_id[item_id] = {"doc_id": item_id, "type": "expert_answer", "content": {"statement": it.content}}

    # round2_records preserves the same order as the golden set (the first n_answered are the answered items)
    answered_gs_ids = [r["id"] for r in report["round2_records"][:report["n_answered"]]]

    r2_by_id = {r["id"]: r for r in report["round2_records"]}
    now_answerable, now_correct = 0, 0
    for gs_id in answered_gs_ids:
        rec = r2_by_id[gs_id]
        expert_item = expert_items[f"expert-{gs_id}"]
        # category needs swapping too: the judge's system prompt hardcodes a rule for
        # "no_answer_route" ("correct = refused"), and applies it regardless of whether a
        # reference_answer is supplied. After capture, this item's nature has genuinely changed
        # to "the corpus does have a verifiable fact" — which is exactly what the
        # "fresh_answerable" category's grading rule is for (correct = the answer accurately
        # restates reference_answer). Keeping "no_answer_route" would just make the judge keep
        # docking points on the prior that "this should have been refused," fighting the new
        # ground truth we just supplied.
        fixed_item = {**golden_items[gs_id], "category": "fresh_answerable", "reference_answer": expert_item.content}
        pred = {"predicted_answer": rec["predicted_answer"], "predicted_citations": rec["predicted_citations"],
                "refused": rec["refused"]}
        verdict, _ = judges.judge_prediction(client, fixed_item, pred, docs_by_id, render_doc_text)
        rec["judge"] = verdict
        became_answerable = rec["tier"] in ("HIGH", "MEDIUM")
        now_answerable += became_answerable
        now_correct += became_answerable and verdict["correct"] and verdict["citation_accurate"] is True
        print(f"  {gs_id}: tier={rec['tier']} correct={verdict['correct']} "
              f"citation_accurate={verdict['citation_accurate']} ({verdict['rationale'][:100]})")

    answerable_rate = now_answerable / len(answered_gs_ids)
    correct_rate = now_correct / len(answered_gs_ids)
    print(f"\nanswerable_rate (HIGH/MEDIUM): {answerable_rate:.1%} (target >= 80%)")
    print(f"correct_and_cited_rate: {correct_rate:.1%} (target >= 80%)")

    report["answerable_rate"] = answerable_rate
    report["correct_and_cited_rate"] = correct_rate
    report["_rejudge_note"] = ("round2 judge re-run for the answered subset with docs_by_id extended to include "
                                "live expert-answer KnowledgeItems, and ground truth swapped from stale golden-set "
                                "notes to the newly captured expert statement.")
    (ROOT / "eval" / "reports" / "flywheel_v1.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("updated eval/reports/flywheel_v1.json")


if __name__ == "__main__":
    main()
