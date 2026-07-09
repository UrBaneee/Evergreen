"""DEV_SPEC Phase 2 acceptance criterion: state-machine unit tests cover every legal/illegal
transition; an illegal transition must raise."""

import pytest

from src.models.state_machine import ItemStatus, IllegalTransitionError, validate_transition

LEGAL = [
    (ItemStatus.CANDIDATE, ItemStatus.PENDING_REVIEW),
    (ItemStatus.PENDING_REVIEW, ItemStatus.ACTIVE),
    (ItemStatus.PENDING_REVIEW, ItemStatus.REJECTED),
    (ItemStatus.ACTIVE, ItemStatus.DISPUTED),
    (ItemStatus.ACTIVE, ItemStatus.STALE),
    (ItemStatus.DISPUTED, ItemStatus.ACTIVE),
    (ItemStatus.DISPUTED, ItemStatus.DEPRECATED),
    (ItemStatus.STALE, ItemStatus.ACTIVE),
    (ItemStatus.STALE, ItemStatus.DEPRECATED),
]

# Coverage: skipping an intermediate state, reviving a terminal state, reverse transitions,
# self-loops — each category needs a representative case
ILLEGAL = [
    (ItemStatus.CANDIDATE, ItemStatus.ACTIVE),        # skips pending_review
    (ItemStatus.CANDIDATE, ItemStatus.REJECTED),       # must go through pending_review before rejection
    (ItemStatus.CANDIDATE, ItemStatus.DISPUTED),
    (ItemStatus.PENDING_REVIEW, ItemStatus.CANDIDATE),  # reverse
    (ItemStatus.PENDING_REVIEW, ItemStatus.DISPUTED),   # skips active
    (ItemStatus.ACTIVE, ItemStatus.REJECTED),           # active can't be rejected directly
    (ItemStatus.ACTIVE, ItemStatus.PENDING_REVIEW),     # reverse
    (ItemStatus.ACTIVE, ItemStatus.DEPRECATED),         # must go through disputed/stale first
    (ItemStatus.ACTIVE, ItemStatus.ACTIVE),             # self-loop
    (ItemStatus.DISPUTED, ItemStatus.STALE),            # disputed and stale can't jump to each other
    (ItemStatus.DISPUTED, ItemStatus.REJECTED),
    (ItemStatus.STALE, ItemStatus.DISPUTED),
    (ItemStatus.STALE, ItemStatus.REJECTED),
    (ItemStatus.REJECTED, ItemStatus.CANDIDATE),        # reviving a terminal state
    (ItemStatus.REJECTED, ItemStatus.ACTIVE),
    (ItemStatus.DEPRECATED, ItemStatus.ACTIVE),         # reviving a terminal state
    (ItemStatus.DEPRECATED, ItemStatus.CANDIDATE),
]


@pytest.mark.parametrize("from_status,to_status", LEGAL)
def test_legal_transition_succeeds(from_status, to_status):
    validate_transition(from_status, to_status)  # passes as long as it doesn't raise


@pytest.mark.parametrize("from_status,to_status", ILLEGAL)
def test_illegal_transition_raises(from_status, to_status):
    with pytest.raises(IllegalTransitionError):
        validate_transition(from_status, to_status)


def test_every_status_covered_in_legal_or_illegal_table():
    """Guards against test gaps: every non-terminal status appears at least once in a
    legal-transition test, and every status appears at least once in an illegal-transition test."""
    all_statuses = set(ItemStatus)
    non_terminal = all_statuses - {ItemStatus.REJECTED, ItemStatus.DEPRECATED}
    covered_legal_sources = {f for f, _ in LEGAL}
    assert non_terminal <= covered_legal_sources, \
        f"missing legal-transition test coverage for: {non_terminal - covered_legal_sources}"

    covered_illegal_sources = {f for f, _ in ILLEGAL}
    assert all_statuses <= covered_illegal_sources, \
        f"missing illegal-transition test coverage for: {all_statuses - covered_illegal_sources}"
