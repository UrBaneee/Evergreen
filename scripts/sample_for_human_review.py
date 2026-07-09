"""Phase 1.4/1.5 — generates a human-review sample sheet (judge agreement validation +
judge-pass stratified sampling).

This script only handles sampling and layout — it never produces an "agreement rate" number
itself, since that has to come from a human filling in the sheet. DEV_SPEC's principle is
explicit: the judge's own trustworthiness cannot be self-validated by the judge; it needs
independent human labeling. After generating the sheet, open the CSV, fill in the
human_agrees_with_judge column with yes/no (human_notes is optional), then run
scripts/score_human_review.py to compute the agreement rate.

Usage:
  # 1.4(c): stratified sample of 30 verdicts across all categories, to validate overall judge trustworthiness
  python scripts/sample_for_human_review.py --report eval/reports/naive_v1.json \\
      --mode validation --n 30 --out eval/reviews/judge_validation_sample.csv

  # 1.5: sample only from judge-pass (correct=True) items, proportionally, to catch score inflation
  python scripts/sample_for_human_review.py --report eval/reports/naive_v1.json \\
      --mode stratified_pass --fraction 0.15 --out eval/reviews/stratified_pass_sample.csv
"""

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CSV_FIELDS = [
    "id", "category", "question", "expected_tier",
    "ground_truth", "refused", "predicted_answer", "predicted_citations",
    "judge_correct", "judge_citation_accurate", "judge_attribution", "judge_rationale",
    "human_agrees_with_judge", "human_notes",
]


def stratified_sample(records, n, seed):
    """Samples proportionally by category, rounding to assign quotas, trying to land at n total."""
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)
    total = len(records)
    quotas = {cat: max(1, round(len(items) / total * n)) for cat, items in by_cat.items()}
    sampled = []
    for cat, items in by_cat.items():
        k = min(quotas[cat], len(items))
        sampled += rng.sample(items, k)
    rng.shuffle(sampled)
    return sampled[:n] if len(sampled) > n else sampled


def to_row(r):
    return {
        "id": r["id"],
        "category": r["category"],
        "question": r["question"],
        "expected_tier": r["expected_tier"],
        "ground_truth": r.get("reference_answer") or r["notes"],
        "refused": r["refused"],
        "predicted_answer": r["predicted_answer"],
        "predicted_citations": ";".join(r["predicted_citations"]),
        "judge_correct": r["judge"]["correct"],
        "judge_citation_accurate": r["judge"]["citation_accurate"],
        "judge_attribution": r["judge"]["attribution"],
        "judge_rationale": r["judge"]["rationale"],
        "human_agrees_with_judge": "",  # filled in by hand: yes / no
        "human_notes": "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--mode", choices=["validation", "stratified_pass"], required=True)
    ap.add_argument("--n", type=int, help="validation mode: total sample size (default 30)")
    ap.add_argument("--fraction", type=float, help="stratified_pass mode: sampling fraction (default 0.15)")
    ap.add_argument("--seed", type=int, default=20260707)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    report = json.loads(Path(args.report).read_text())
    records = report["records"]

    if args.mode == "validation":
        pool = records
        n = args.n or 30
        sampled = stratified_sample(pool, n, args.seed)
    else:
        pool = [r for r in records if r["judge"]["correct"] is True]
        fraction = args.fraction or 0.15
        n = max(1, round(len(pool) * fraction))
        sampled = stratified_sample(pool, n, args.seed)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in sampled:
            writer.writerow(to_row(r))

    print(f"mode={args.mode}  pool_size={len(pool)}  sampled={len(sampled)}")
    print(f"wrote {out_path.relative_to(ROOT)}")
    print("-> open this CSV, fill in human_agrees_with_judge (yes/no) and human_notes row by row, "
          "then run scripts/score_human_review.py to compute the agreement rate.")


if __name__ == "__main__":
    main()
