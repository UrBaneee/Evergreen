"""Shared small utilities: every metrics module operates on a list of records — see the comment
at the top of eval/runner.py for the record structure."""

from collections import defaultdict


def by_category(records, fn):
    """Groups by the golden set's category and runs fn(subset) on each, plus an overall total."""
    groups = defaultdict(list)
    for r in records:
        groups[r["category"]].append(r)
    out = {"overall": fn(records)}
    for cat, subset in groups.items():
        out[cat] = fn(subset)
    return out


def safe_rate(numerator, denominator):
    return numerator / denominator if denominator else None
