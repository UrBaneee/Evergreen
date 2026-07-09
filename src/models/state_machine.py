"""KnowledgeItem state machine (DEV_SPEC §1.2).

Only responsible for whether a given transition is *legal* — not for the business logic that
triggers a transition (conflict detection / staleness patrol is Phase 5's job). Phase 2.4's bulk
load creates items directly with status=active, bypassing this module entirely — the state
machine only validates *transitions*, it doesn't care what status an item was created with.
"""

from enum import Enum


class ItemStatus(str, Enum):
    CANDIDATE = "candidate"
    PENDING_REVIEW = "pending_review"
    ACTIVE = "active"
    DISPUTED = "disputed"
    STALE = "stale"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


# Statuses eligible for retrieval (DEV_SPEC §1.2 hard constraint 1): anything other than
# active/disputed/stale is excluded from retrieval results.
# frozenset: passed around as a function default argument, must not be a mutable set
# (guards against it accidentally being .add()/.remove()'d somewhere down the line)
RETRIEVABLE_STATUSES = frozenset({ItemStatus.ACTIVE, ItemStatus.DISPUTED, ItemStatus.STALE})

# Statuses that force the confidence tier to cap at MEDIUM (DEV_SPEC §1.2/1.4 hard constraint 2)
TIER_CAPPED_STATUSES = frozenset({ItemStatus.DISPUTED, ItemStatus.STALE})

TERMINAL_STATUSES = frozenset({ItemStatus.REJECTED, ItemStatus.DEPRECATED})

_LEGAL_TRANSITIONS: dict[ItemStatus, set[ItemStatus]] = {
    ItemStatus.CANDIDATE: {ItemStatus.PENDING_REVIEW},
    ItemStatus.PENDING_REVIEW: {ItemStatus.ACTIVE, ItemStatus.REJECTED},
    ItemStatus.ACTIVE: {ItemStatus.DISPUTED, ItemStatus.STALE},
    ItemStatus.DISPUTED: {ItemStatus.ACTIVE, ItemStatus.DEPRECATED},
    ItemStatus.STALE: {ItemStatus.ACTIVE, ItemStatus.DEPRECATED},
    ItemStatus.REJECTED: set(),
    ItemStatus.DEPRECATED: set(),
}


class IllegalTransitionError(ValueError):
    def __init__(self, from_status: ItemStatus, to_status: ItemStatus):
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"illegal transition: {from_status.value} -> {to_status.value} "
            f"(legal targets from {from_status.value}: "
            f"{sorted(s.value for s in _LEGAL_TRANSITIONS[from_status]) or 'none (terminal state)'})"
        )


def validate_transition(from_status: ItemStatus, to_status: ItemStatus) -> None:
    if to_status not in _LEGAL_TRANSITIONS[from_status]:
        raise IllegalTransitionError(from_status, to_status)
