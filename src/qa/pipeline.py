"""DEV_SPEC Phase 3.1/3.2 — the tiered Q&A pipeline.

Retrieval (via retrieval_adapter) → a single structured generation call (answer + per-citation
support self-score + overall self-assessment) → confidence computed via src/qa/confidence.py's
explicit linear formula → bucketed against τ → hard rules applied (no citations forces LOW;
a disputed/stale hit caps at MEDIUM).

Split into two layers so threshold calibration (DEV_SPEC §3.3) doesn't need to re-hit the API:
- _call_model(): the only place that calls the API; produces the confidence sub-scores plus the
  model's raw answer/citations (no tier decision or suppression yet).
- finalize(): a pure function — given any τ/weights combination, it computes the tier and whether
  the answer should ultimately be shown or suppressed. Can be re-run against the same
  RawQAOutput for many different τ candidates at zero additional cost.
- answer_question(): the composition of both, for production/interactive use (e.g. the Streamlit
  demo) that wants the final result in one call.

Hard constraint (DEV_SPEC Phase 3 acceptance criterion): 100% of answers either carry a citation
or explicitly refuse — zero "answer body with no citation." This isn't enforced by asking the
model nicely in the prompt; finalize() forces it at the code level by clearing the answer whenever
tier==LOW (whether that's from having no citations, the model saying it doesn't know, or
confidence coming out below τ_low) — answer/citations get cleared unconditionally.
"""

import json
from dataclasses import dataclass

from src.models.state_machine import ItemStatus
from src.qa.confidence import (
    HAND_SET_WEIGHTS, ConfidenceBreakdown, Tier, apply_hard_caps, assign_tier,
    compute_confidence, status_penalty,
)
from src.retrieval.adapter import RetrievedItem

ANSWER_MODEL = "claude-sonnet-5"

_ANSWER_SYSTEM = """You are a workplace assistant. Answer the user's question using ONLY the
provided context documents — do not use outside knowledge, and do not assume anything not
stated in the context.

If the context does not contain enough information to answer confidently, set refused=true and
leave answer/citations empty.

Otherwise answer directly and specifically, and for EVERY context document you actually relied
on, add an entry to `citations` with:
- item_id: the document's id (must be one of the ids provided in the context, verbatim)
- support_score (0-100): how well this SPECIFIC document's content supports the specific claim(s)
  you drew from it — not a general relevance score, a "does it actually say this" score.

Report self_assessment (0-100): how confident you are that the answer is both factually correct
AND still current today. If a cited document shows a date, timestamp, or "last updated"/"last
reviewed" marker, weigh how old that looks — a policy stated in a doc that says it was last
reviewed a long time ago deserves lower confidence than one from a recently-touched document,
even if the text itself sounds authoritative. Confident-sounding phrasing in the source text is
not the same as the information being current."""

ANSWER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "refused": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "item_id": {"type": "string"},
                    "support_score": {"type": "integer"},
                },
                "required": ["item_id", "support_score"],
            },
        },
        "self_assessment": {"type": "integer"},
    },
    "required": ["refused", "answer", "citations", "self_assessment"],
}


@dataclass
class RawQAOutput:
    """The model's raw output plus the computed confidence sub-scores — no tier decision or
    answer suppression applied yet."""
    question: str
    retrieved_doc_ids: list[str]
    raw_answer: str            # the model's raw answer text, regardless of whether it's ultimately shown
    raw_cited_ids: list[str]   # genuine citations, with any hallucinated ids filtered out
    cited_statuses: list[ItemStatus]
    has_citations: bool
    features: dict[str, float]  # retrieval_score / citation_support_score / status_penalty / llm_self_assessment


@dataclass
class QAResult:
    question: str
    retrieved_doc_ids: list[str]
    refused: bool
    answer: str
    cited_item_ids: list[str]
    confidence: ConfidenceBreakdown
    tier: Tier


def _render_context(items: list[RetrievedItem]) -> str:
    return "\n\n".join(f"--- {it.item_id} (status={it.status}) ---\n{it.content}" for it in items)


def call_model(client, adapter, question: str, k: int = 5) -> tuple[RawQAOutput, object]:
    """The only function that calls the API. The returned RawQAOutput carries no τ-related
    decision — the threshold-calibration stage (eval/pipelines/tiered.py +
    scripts/calibrate_thresholds.py) calls only this, leaving the tier decision to finalize(),
    which can be re-run against different τ values afterward without calling the model again."""
    retrieved = adapter.retrieve_with_metadata(question, k=k)
    score_by_id = {r.item_id: r.score for r in retrieved}
    item_by_id = {r.item_id: r for r in retrieved}

    resp = client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=1500,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}},
        system=_ANSWER_SYSTEM,
        messages=[{"role": "user", "content": f"CONTEXT DOCUMENTS:\n{_render_context(retrieved)}\n\n"
                                                f"QUESTION: {question}"}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    out = json.loads(text)

    # Reject any id the model invented that isn't actually in the retrieval results
    citations = [] if out["refused"] else [c for c in out["citations"] if c["item_id"] in item_by_id]
    cited_ids = [c["item_id"] for c in citations]
    cited_statuses = [ItemStatus(item_by_id[i].status) for i in cited_ids]

    if not citations:
        features = {"retrieval_score": 0.0, "citation_support_score": 0.0,
                    "status_penalty": 0.0, "llm_self_assessment": out["self_assessment"] / 100.0}
        has_citations = False
    else:
        features = {
            "retrieval_score": sum(max(0.0, score_by_id[i]) for i in cited_ids) / len(cited_ids),
            "citation_support_score": sum(c["support_score"] / 100.0 for c in citations) / len(citations),
            "status_penalty": status_penalty(cited_statuses),
            "llm_self_assessment": out["self_assessment"] / 100.0,
        }
        has_citations = True

    raw = RawQAOutput(
        question=question, retrieved_doc_ids=[r.item_id for r in retrieved],
        raw_answer=out["answer"], raw_cited_ids=cited_ids, cited_statuses=cited_statuses,
        has_citations=has_citations, features=features,
    )
    return raw, resp.usage


def finalize(
    raw: RawQAOutput, weights: dict[str, float] = HAND_SET_WEIGHTS,
    tau_high: float = 0.6, tau_low: float = 0.35,
) -> QAResult:
    """A pure function, no API call. Given any τ/weights combination, decides the tier and
    whether the answer is ultimately shown or suppressed."""
    confidence = compute_confidence(raw.features, weights)
    raw_tier = assign_tier(confidence.confidence, tau_high, tau_low) if raw.has_citations else Tier.LOW
    tier = apply_hard_caps(raw_tier, raw.cited_statuses, has_citations=raw.has_citations)

    # tier==LOW means the system refuses (DEV_SPEC §1.4): whether that's from having no
    # citations, the model itself saying it doesn't know, or confidence computing below τ_low,
    # answer/citations get cleared unconditionally — a genuine citation doesn't earn a pass for
    # otherwise-low-confidence text.
    is_refused = tier == Tier.LOW
    return QAResult(
        question=raw.question, retrieved_doc_ids=raw.retrieved_doc_ids,
        refused=is_refused, answer="" if is_refused else raw.raw_answer,
        cited_item_ids=[] if is_refused else raw.raw_cited_ids,
        confidence=confidence, tier=tier,
    )


def answer_question(
    client, adapter, question: str, k: int = 5,
    weights: dict[str, float] = HAND_SET_WEIGHTS,
    tau_high: float = 0.6, tau_low: float = 0.35,
) -> tuple[QAResult, object]:
    """For production/interactive use: one call gets you the final result. For calibration
    scenarios, use call_model() + finalize() instead."""
    raw, usage = call_model(client, adapter, question, k=k)
    return finalize(raw, weights, tau_high, tau_low), usage
