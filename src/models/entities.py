"""Entities for the four core tables (DEV_SPEC §1.1/1.3/1.5/1.6).

These are pure data classes with no business logic — business logic (state transition
validation, retrieval filtering) lives in state_machine.py and src/store/dal.py respectively.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from src.models.state_machine import ItemStatus


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ItemKind(str, Enum):
    QA_PAIR = "qa_pair"
    BUSINESS_RULE = "business_rule"


class SourceType(str, Enum):
    SLACK = "slack"
    WIKI = "wiki"
    TICKET = "ticket"
    EXPERT_ANSWER = "expert_answer"


@dataclass
class KnowledgeItem:
    id: str
    content: str
    kind: ItemKind
    source_type: SourceType
    source_ref: str          # original document/message ID, e.g. "s01"
    source_excerpt: str       # source snippet shown alongside the citation
    owner: Optional[str]
    domain_tags: list[str]
    valid_until: Optional[str]   # ISO date; None = valid indefinitely
    status: ItemStatus
    retrieved_count: int = 0
    cited_count: int = 0
    last_cited_at: Optional[str] = None
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    status_changed_at: str = field(default_factory=now_iso)
    embedding_id: Optional[str] = None


class ReviewType(str, Enum):
    INTAKE = "intake"
    CONFLICT = "conflict"
    EXPIRY = "expiry"


class ReviewTaskStatus(str, Enum):
    OPEN = "open"
    DONE = "done"
    DISMISSED = "dismissed"
    TIMEOUT = "timeout"


@dataclass
class ReviewTask:
    id: str
    item_id: str
    review_type: ReviewType
    assignee: str             # = owner
    payload: dict             # diff / conflicting pair / staleness reason, stored as JSON
    status: ReviewTaskStatus = ReviewTaskStatus.OPEN
    created_at: str = field(default_factory=now_iso)
    resolved_at: Optional[str] = None


class RoutingTicketStatus(str, Enum):
    OPEN = "open"
    ASSIGNED = "assigned"
    ANSWERED = "answered"
    STRUCTURED = "structured"
    EXPIRED = "expired"


@dataclass
class RoutingTicket:
    id: str
    question: str
    domain_tags: list[str]
    status: RoutingTicketStatus = RoutingTicketStatus.OPEN
    assignee: Optional[str] = None
    resulting_item_id: Optional[str] = None   # new KnowledgeItem created after structuring the expert's answer
    created_at: str = field(default_factory=now_iso)
    resolved_at: Optional[str] = None


class ConflictVerdict(str, Enum):
    CONTRADICTORY = "contradictory"
    COMPLEMENTARY = "complementary"
    DUPLICATE = "duplicate"


class ConflictResolution(str, Enum):
    PENDING = "pending"
    KEEP_OLD = "keep_old"
    KEEP_NEW = "keep_new"
    KEEP_BOTH = "keep_both"
    MERGED = "merged"


@dataclass
class ConflictCase:
    id: str
    new_item_id: str
    old_item_id: str
    judge_verdict: ConflictVerdict
    judge_rationale: str
    resolution: ConflictResolution = ConflictResolution.PENDING
    created_at: str = field(default_factory=now_iso)
    resolved_at: Optional[str] = None
