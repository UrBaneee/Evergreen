"""Confidence calibration: reliability diagram + ECE.

Computed only over samples where the model actually gave an answer (a refused sample has no
comparable "was it correct" label — refusals can't be shoehorned into the calibration curve
without distorting what the curve means).

confidence is in [0,1]; this module doesn't care whether it came from the linear formula
(Phase 3+) or the baseline's self-reported score (Phase 1) — it just needs the caller to pass in
the two aligned columns.
"""


def reliability_diagram(confidences, correct, n_bins=10):
    """confidences: List[float in 0..1]; correct: List[bool], same length, index-aligned."""
    bins = [[] for _ in range(n_bins)]
    for conf, ok in zip(confidences, correct):
        idx = min(int(conf * n_bins), n_bins - 1)
        bins[idx].append((conf, ok))

    diagram = []
    for i, b in enumerate(bins):
        lower, upper = i / n_bins, (i + 1) / n_bins
        if not b:
            diagram.append({"bin_lower": lower, "bin_upper": upper, "count": 0,
                             "avg_confidence": None, "empirical_accuracy": None})
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        acc = sum(1 for _, ok in b if ok) / len(b)
        diagram.append({"bin_lower": lower, "bin_upper": upper, "count": len(b),
                         "avg_confidence": avg_conf, "empirical_accuracy": acc})
    return diagram


def ece(confidences, correct, n_bins=10):
    """Expected Calibration Error: |accuracy-confidence| per bin, weighted by bin sample count."""
    diagram = reliability_diagram(confidences, correct, n_bins)
    total = sum(b["count"] for b in diagram)
    if total == 0:
        return None
    return sum(b["count"] * abs(b["empirical_accuracy"] - b["avg_confidence"])
               for b in diagram if b["count"] > 0) / total


def compute(records):
    """records: only keeps entries that weren't refused and have both self_reported_confidence
    and judge.correct."""
    usable = [r for r in records if not r["refused"] and r.get("self_reported_confidence") is not None]
    confidences = [r["self_reported_confidence"] for r in usable]
    correct = [r["judge"]["correct"] for r in usable]
    return {
        "n_calibration_samples": len(usable),
        "ece": ece(confidences, correct),
        "reliability_diagram": reliability_diagram(confidences, correct),
    }
