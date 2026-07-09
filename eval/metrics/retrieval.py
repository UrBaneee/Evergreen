"""Retrieval metrics: recall@k, MRR.

Computed only over questions with a non-empty expected_citations (no_answer_route /
out_of_domain items have no document they're supposed to hit in the first place, and shouldn't
drag down the retrieval metric's denominator).
"""

from eval.metrics.common import safe_rate


def recall_at_k(retrieved, expected, k):
    top_k = set(retrieved[:k])
    return set(expected).issubset(top_k)


def reciprocal_rank(retrieved, expected):
    expected_set = set(expected)
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in expected_set:
            return 1.0 / i
    return 0.0


def compute(records, k=5):
    scoped = [r for r in records if r["expected_citations"]]
    if not scoped:
        return {"n_samples": 0, "recall_at_k": None, "mrr": None, "k": k}
    hits = sum(recall_at_k(r["retrieved_doc_ids"], r["expected_citations"], k) for r in scoped)
    rr = [reciprocal_rank(r["retrieved_doc_ids"], r["expected_citations"]) for r in scoped]
    return {
        "n_samples": len(scoped),
        "recall_at_k": safe_rate(hits, len(scoped)),
        "mrr": sum(rr) / len(rr),
        "k": k,
    }
