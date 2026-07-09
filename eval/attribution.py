"""Error attribution: tallies the distribution of attribution labels from judge verdicts.

Engineering tradeoff: attribution labels come from the same judge call as eval/judges.py's verdict
(see JUDGE_SCHEMA's attribution field), rather than a second separate LLM call dedicated to
classifying the error — within a single verdict, the judge has already seen the question, the
ground truth, the system's output, and the full text of the cited documents, so classifying the
failure reason is a natural extension of the verdict. There's no reason to pay for a second API
call (and take on a second hallucination risk) just for "module independence." This file only does
pure statistical aggregation.
"""

from collections import Counter

from eval.judges import ATTRIBUTION_LABELS
from eval.metrics.common import by_category


def _breakdown(records):
    wrong = [r for r in records if not r["judge"]["correct"]]
    counts = Counter(r["judge"]["attribution"] for r in wrong)
    return {
        "n_wrong": len(wrong),
        "n_total": len(records),
        "by_label": {label: counts.get(label, 0) for label in ATTRIBUTION_LABELS if label != "none"},
    }


def compute(records):
    return by_category(records, _breakdown)
