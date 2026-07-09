from src.models.state_machine import ItemStatus
from src.qa.confidence import (
    HAND_SET_WEIGHTS, Tier, apply_hard_caps, assign_tier, compute_confidence, status_penalty,
)


def test_compute_confidence_matches_manual_weighted_sum():
    features = {"retrieval_score": 0.8, "citation_support_score": 0.9,
                "status_penalty": 1.0, "llm_self_assessment": 0.7}
    result = compute_confidence(features, HAND_SET_WEIGHTS)
    expected = 0.4 * 0.8 + 0.3 * 0.9 + 0.2 * 1.0 + 0.1 * 0.7
    assert abs(result.confidence - expected) < 1e-9
    assert result.retrieval_score == 0.8


def test_status_penalty_all_active_is_one():
    assert status_penalty([ItemStatus.ACTIVE, ItemStatus.ACTIVE]) == 1.0


def test_status_penalty_any_disputed_or_stale_is_zero():
    assert status_penalty([ItemStatus.ACTIVE, ItemStatus.STALE]) == 0.0
    assert status_penalty([ItemStatus.DISPUTED]) == 0.0


def test_status_penalty_no_citations_is_zero():
    assert status_penalty([]) == 0.0


def test_assign_tier_boundaries():
    assert assign_tier(0.9, tau_high=0.7, tau_low=0.4) == Tier.HIGH
    assert assign_tier(0.7, tau_high=0.7, tau_low=0.4) == Tier.HIGH  # boundary is inclusive of high
    assert assign_tier(0.69, tau_high=0.7, tau_low=0.4) == Tier.MEDIUM
    assert assign_tier(0.4, tau_high=0.7, tau_low=0.4) == Tier.MEDIUM  # boundary is inclusive of low
    assert assign_tier(0.39, tau_high=0.7, tau_low=0.4) == Tier.LOW


def test_hard_cap_no_citations_forces_low_regardless_of_tier():
    assert apply_hard_caps(Tier.HIGH, [], has_citations=False) == Tier.LOW
    assert apply_hard_caps(Tier.MEDIUM, [], has_citations=False) == Tier.LOW


def test_hard_cap_disputed_or_stale_citation_caps_at_medium():
    assert apply_hard_caps(Tier.HIGH, [ItemStatus.STALE], has_citations=True) == Tier.MEDIUM
    assert apply_hard_caps(Tier.HIGH, [ItemStatus.DISPUTED], has_citations=True) == Tier.MEDIUM


def test_hard_cap_does_not_raise_low_to_medium():
    """The cap only lowers, never raises: LOW hitting disputed/stale should stay LOW, not get
    "promoted" to MEDIUM."""
    assert apply_hard_caps(Tier.LOW, [ItemStatus.STALE], has_citations=True) == Tier.LOW


def test_hard_cap_active_only_does_not_change_tier():
    assert apply_hard_caps(Tier.HIGH, [ItemStatus.ACTIVE], has_citations=True) == Tier.HIGH
    assert apply_hard_caps(Tier.LOW, [ItemStatus.ACTIVE], has_citations=True) == Tier.LOW
