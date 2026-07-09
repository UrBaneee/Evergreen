"""DEV_SPEC §1.4 — an explicit linear confidence formula; the LLM never emits a final number directly.

confidence = w1*retrieval_score + w2*citation_support_score + w3*status_penalty + w4*llm_self_assessment

Every sub-score is recorded individually (not just a black-box total), so error attribution can
point to exactly which signal was low. Tier is decided by bucketing confidence against
τ_high/τ_low, and a disputed/stale hit forces a hard cap to MEDIUM — that hard rule takes priority
over whatever the formula computes, so the formula's output can never fight the status semantics.
"""

from dataclasses import dataclass
from enum import Enum

from src.models.state_machine import ItemStatus, TIER_CAPPED_STATUSES

# First-cut hand-set weights (DEV_SPEC §1.4), used as an interpretable baseline;
# fit_weights() fits an alternative set via logistic regression against golden-set labels —
# see calibrate_thresholds.py for the comparison between the two.
HAND_SET_WEIGHTS = {"retrieval_score": 0.4, "citation_support_score": 0.3,
                     "status_penalty": 0.2, "llm_self_assessment": 0.1}

FEATURE_ORDER = ["retrieval_score", "citation_support_score", "status_penalty", "llm_self_assessment"]


class Tier(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


@dataclass
class ConfidenceBreakdown:
    retrieval_score: float
    citation_support_score: float
    status_penalty: float
    llm_self_assessment: float
    confidence: float


def compute_confidence(features: dict[str, float], weights: dict[str, float] = HAND_SET_WEIGHTS) -> ConfidenceBreakdown:
    confidence = sum(weights[f] * features[f] for f in FEATURE_ORDER)
    return ConfidenceBreakdown(confidence=confidence, **{f: features[f] for f in FEATURE_ORDER})


def status_penalty(cited_statuses: list[ItemStatus]) -> float:
    """DEV_SPEC: active=1 / disputed,stale=0. With no citations there's no status to speak of,
    so this scores 0 (shouldn't hand out a high score from nothing)."""
    if not cited_statuses:
        return 0.0
    return 1.0 if all(s == ItemStatus.ACTIVE for s in cited_statuses) else 0.0


def assign_tier(confidence: float, tau_high: float, tau_low: float) -> Tier:
    if confidence >= tau_high:
        return Tier.HIGH
    if confidence >= tau_low:
        return Tier.MEDIUM
    return Tier.LOW


_TIER_RANK = {Tier.LOW: 0, Tier.MEDIUM: 1, Tier.HIGH: 2}


def apply_hard_caps(tier: Tier, cited_statuses: list[ItemStatus], has_citations: bool) -> Tier:
    """Hard rules that take priority over the confidence formula's result (DEV_SPEC §1.2/1.4
    hard constraints)."""
    if not has_citations:
        return Tier.LOW  # §3.2: no answer body is allowed without a citable item — downgrade to LOW
    if any(s in TIER_CAPPED_STATUSES for s in cited_statuses):
        return Tier.MEDIUM if _TIER_RANK[tier] > _TIER_RANK[Tier.MEDIUM] else tier
    return tier
