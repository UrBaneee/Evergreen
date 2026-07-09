"""Citation accuracy: when the system gives a citation, does it actually support the answer
(judged per-item by the judge, see eval/judges.py).

Two distinct things, kept as separate numbers rather than conflated into one:
- citation_coverage: whether a citation was given at all when answering (coverage, not correctness)
- citation_accuracy: among the ones that gave a citation, does it actually support the answer
  (this is the "citation accuracy" from DEV_SPEC's hard constraint)
"""

from eval.metrics.common import by_category, safe_rate


def _rates(records):
    answered = [r for r in records if not r["refused"]]
    cited = [r for r in answered if r["predicted_citations"]]
    accurate = [r for r in cited if r["judge"]["citation_accurate"] is True]
    return {
        "n_answered": len(answered),
        "n_cited": len(cited),
        "citation_coverage": safe_rate(len(cited), len(answered)),
        "citation_accuracy": safe_rate(len(accurate), len(cited)),
    }


def compute(records):
    return by_category(records, _rates)
