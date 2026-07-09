"""DEV_SPEC Phase 7.1 — full regression: merges each phase's already-computed report into a
single time-series comparison.

No API calls are made here — the reports for all four stages already exist (naive/tiered/tiered
post-Phase5/flywheel); this is pure aggregation. Stage breakdown:
  baseline    = eval/reports/naive_v1.json               (Phase 1, naive TF-IDF retrieval + direct answering)
  +tiered     = eval/reports/tiered_v1_pre_phase5.json    (Phase 3, tiered confidence Q&A, before
                                                            conflict detection/maintenance agent ran)
  +lifecycle  = eval/reports/tiered_v1.json               (Phase 5 conflict detection + maintenance
                                                            agent, same tiered pipeline rerun afterward)
  +flywheel   = eval/reports/flywheel_v1.json             (Phase 6, covers only the 8 no_answer_route
                                                            items that got captured, not a full
                                                            55-item rerun — a different denominator
                                                            than the first three stages' "overall"
                                                            metrics, so the flywheel part is shown
                                                            separately rather than forced into the
                                                            overall/per-category tables)

Usage:
  python scripts/build_regression_report.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

REPORTS_DIR = ROOT / "eval" / "reports"
STAGES = [
    ("baseline", "naive_v1.json"),
    ("+tiered confidence", "tiered_v1_pre_phase5.json"),
    ("+lifecycle (conflict+maintenance)", "tiered_v1.json"),
]


def stage_summary(report: dict) -> dict:
    m = report["metrics"]
    categories = [c for c in m["attribution"]]
    per_category = {}
    for cat in categories:
        n_total = m["attribution"][cat]["n_total"]
        n_wrong = m["attribution"][cat]["n_wrong"]
        per_category[cat] = {
            "n": n_total,
            "accuracy": round(1 - n_wrong / n_total, 3) if n_total else None,
            "citation_accuracy": m["citation"][cat].get("citation_accuracy"),
            "refusal_recall": m["refusal"][cat].get("refusal_recall"),
            "attribution_by_label": {k: v for k, v in m["attribution"][cat]["by_label"].items() if v},
        }
    return {
        "generated_at": report["generated_at"],
        "n_items": report["n_items"],
        "ece": m["calibration"].get("ece"),
        "recall_at_k": m["retrieval"].get("recall_at_k"),
        "mrr": m["retrieval"].get("mrr"),
        "per_category": per_category,
    }


def main():
    stages = {}
    for label, filename in STAGES:
        path = REPORTS_DIR / filename
        if not path.exists():
            print(f"WARNING: {path} missing, skipping stage '{label}'")
            continue
        stages[label] = stage_summary(json.loads(path.read_text()))

    flywheel_path = REPORTS_DIR / "flywheel_v1.json"
    flywheel_highlight = None
    if flywheel_path.exists():
        fw = json.loads(flywheel_path.read_text())
        flywheel_highlight = {
            "n_answered": fw["n_answered"], "n_control": fw["n_control"],
            "answerable_rate_before": 0.0,  # by definition, all 8 of these items were refused/wrong in the round1 baseline
            "answerable_rate_after": fw["answerable_rate"],
            "correct_and_cited_rate_after": fw["correct_and_cited_rate"],
            "control_refusal_recall_before": fw["round1_control_refusal_recall"],
            "control_refusal_recall_after": fw["round2_control_refusal_recall"],
        }

    print("=== Regression across phases (overall) ===")
    print(f"{'stage':<38}{'ECE':>8}{'recall@5':>10}{'MRR':>8}")
    for label, s in stages.items():
        print(f"{label:<38}{s['ece']:>8.3f}{s['recall_at_k']:>10.3f}{s['mrr']:>8.3f}")

    print("\n=== Per-category accuracy across phases ===")
    all_cats = [c for c in stages[next(iter(stages))]["per_category"] if c != "overall"]
    header = f"{'category':<20}" + "".join(f"{label:>20}" for label in stages)
    print(header)
    for cat in all_cats:
        row = f"{cat:<20}"
        for label, s in stages.items():
            acc = s["per_category"][cat]["accuracy"]
            row += f"{acc if acc is not None else '-':>20}"
        print(row)

    if flywheel_highlight:
        print("\n=== +flywheel highlight (8 previously-unanswerable items, captured via expert routing) ===")
        print(f"answerable_rate: 0% -> {flywheel_highlight['answerable_rate_after']:.0%}")
        print(f"correct_and_cited_rate (after): {flywheel_highlight['correct_and_cited_rate_after']:.0%}")
        print(f"control group refusal calibration (unanswered items, should NOT move): "
              f"{flywheel_highlight['control_refusal_recall_before']:.1%} -> "
              f"{flywheel_highlight['control_refusal_recall_after']:.1%}")

    out = {"stages": stages, "flywheel_highlight": flywheel_highlight}
    out_path = REPORTS_DIR / "regression_v1.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwritten to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
