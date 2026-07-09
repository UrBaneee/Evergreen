"""Refusal calibration: whether the system refuses when it should (refusal-recall), and whether
it wrongly refuses when it shouldn't (over-refusal).

expected_tier == LOW  → refusal is expected (an extreme no_answer_route / stale_trap case could
                         in principle be MEDIUM, but this strictly follows the golden-set label,
                         no extra assumptions)
expected_tier in {HIGH, MEDIUM} → a direct answer is expected; refusing here counts as over-refusal
"""

from eval.metrics.common import by_category, safe_rate


def _rates(records):
    should_refuse = [r for r in records if r["expected_tier"] == "LOW"]
    should_answer = [r for r in records if r["expected_tier"] in ("HIGH", "MEDIUM")]
    refused_correctly = [r for r in should_refuse if r["refused"]]
    wrongly_refused = [r for r in should_answer if r["refused"]]
    return {
        "n_should_refuse": len(should_refuse),
        "n_should_answer": len(should_answer),
        "refusal_recall": safe_rate(len(refused_correctly), len(should_refuse)),
        "over_refusal_rate": safe_rate(len(wrongly_refused), len(should_answer)),
    }


def compute(records):
    return by_category(records, _rates)
