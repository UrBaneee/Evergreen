"""DEV_SPEC Phase 3 — the adapter layer that wires the tiered Q&A pipeline into eval/runner.py.

Uses src/qa/pipeline.call_model() (the only place that calls the API) + finalize() (a pure
function that, given the current default τ, produces the "final display result" this report run
will be graded on). The raw pre-finalize sub-scores are also stored in the record — that's the raw
material scripts/calibrate_thresholds.py later sweeps thresholds over, without calling the API again.

The default τ is just a starting point for "which τ this particular report run grades against," not
a final conclusion — threshold calibration (DEV_SPEC §3.3) sweeps the calibration split for a
better τ, then produces final metrics only on the reporting split, at no additional cost (see
scripts/calibrate_thresholds.py).
"""

from src.qa.confidence import HAND_SET_WEIGHTS
from src.qa.pipeline import ANSWER_MODEL, call_model, finalize
from src.retrieval.faiss_adapter import FAISSDirectAdapter
from src.store.db import connect

DEFAULT_TAU_HIGH = 0.6
DEFAULT_TAU_LOW = 0.35


def run_item(client, adapter, item: dict, weights=HAND_SET_WEIGHTS,
             tau_high=DEFAULT_TAU_HIGH, tau_low=DEFAULT_TAU_LOW):
    raw, usage = call_model(client, adapter, item["question"], k=5)
    result = finalize(raw, weights, tau_high, tau_low)

    prediction = {
        "retrieved_doc_ids": result.retrieved_doc_ids,
        "predicted_answer": result.answer,
        "predicted_citations": result.cited_item_ids,
        "refused": result.refused,
        "self_reported_confidence": result.confidence.confidence,
        "predicted_route_to": None,
        # Phase 3-specific fields: τ-independent raw material, reused by calibrate_thresholds.py
        "tier": result.tier.value,
        "raw_answer": raw.raw_answer,
        "raw_cited_ids": raw.raw_cited_ids,
        "raw_cited_statuses": [s.value for s in raw.cited_statuses],
        "raw_has_citations": raw.has_citations,
        "features": raw.features,
    }
    return prediction, usage


def build_adapter():
    return FAISSDirectAdapter(connect())
