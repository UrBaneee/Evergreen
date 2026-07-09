"""Data access layer. Every status transition must go through transition_item_status() — never
bypass it with a direct UPDATE status. That function is the only place state-machine validation
(state_machine.validate_transition) is enforced.
"""

import json
import sqlite3
from datetime import datetime, timezone

from src.models.entities import (
    ConflictCase, ConflictResolution, ConflictVerdict,
    ItemKind, KnowledgeItem, ReviewTask, ReviewTaskStatus, ReviewType,
    RoutingTicket, RoutingTicketStatus, SourceType, now_iso,
)
from src.models.state_machine import ItemStatus, validate_transition


# ── KnowledgeItem ──────────────────────────────────────────────────

def _row_to_item(row: sqlite3.Row) -> KnowledgeItem:
    return KnowledgeItem(
        id=row["id"], content=row["content"], kind=ItemKind(row["kind"]),
        source_type=SourceType(row["source_type"]), source_ref=row["source_ref"],
        source_excerpt=row["source_excerpt"], owner=row["owner"],
        domain_tags=json.loads(row["domain_tags"]), valid_until=row["valid_until"],
        status=ItemStatus(row["status"]), retrieved_count=row["retrieved_count"],
        cited_count=row["cited_count"], last_cited_at=row["last_cited_at"],
        created_at=row["created_at"], updated_at=row["updated_at"],
        status_changed_at=row["status_changed_at"], embedding_id=row["embedding_id"],
    )


def create_item(conn: sqlite3.Connection, item: KnowledgeItem) -> None:
    conn.execute(
        """INSERT INTO knowledge_items
           (id, content, kind, source_type, source_ref, source_excerpt, owner,
            domain_tags, valid_until, status, retrieved_count, cited_count,
            last_cited_at, created_at, updated_at, status_changed_at, embedding_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (item.id, item.content, item.kind.value, item.source_type.value, item.source_ref,
         item.source_excerpt, item.owner, json.dumps(item.domain_tags), item.valid_until,
         item.status.value, item.retrieved_count, item.cited_count, item.last_cited_at,
         item.created_at, item.updated_at, item.status_changed_at, item.embedding_id),
    )
    conn.commit()


def get_item(conn: sqlite3.Connection, item_id: str) -> KnowledgeItem | None:
    row = conn.execute("SELECT * FROM knowledge_items WHERE id = ?", (item_id,)).fetchone()
    return _row_to_item(row) if row else None


def list_items(conn: sqlite3.Connection, statuses: set[ItemStatus] | None = None) -> list[KnowledgeItem]:
    if statuses is None:
        rows = conn.execute("SELECT * FROM knowledge_items").fetchall()
    else:
        placeholders = ",".join("?" * len(statuses))
        rows = conn.execute(
            f"SELECT * FROM knowledge_items WHERE status IN ({placeholders})",
            tuple(s.value for s in statuses),
        ).fetchall()
    return [_row_to_item(r) for r in rows]


def transition_item_status(conn: sqlite3.Connection, item_id: str, new_status: ItemStatus) -> None:
    """The only legal entry point for a status transition — an illegal transition raises
    IllegalTransitionError right here, before anything is written to the database."""
    item = get_item(conn, item_id)
    if item is None:
        raise KeyError(f"no such knowledge item: {item_id}")
    validate_transition(item.status, new_status)
    ts = now_iso()
    conn.execute(
        "UPDATE knowledge_items SET status=?, status_changed_at=?, updated_at=? WHERE id=?",
        (new_status.value, ts, ts, item_id),
    )
    conn.commit()


def record_usage(conn: sqlite3.Connection, retrieved_ids: list[str], cited_ids: list[str] = ()) -> None:
    """DEV_SPEC §2.5: retrieved_count / cited_count are incremented automatically along the
    retrieval and answering paths."""
    ts = now_iso()
    for item_id in retrieved_ids:
        conn.execute(
            "UPDATE knowledge_items SET retrieved_count = retrieved_count + 1, updated_at = ? WHERE id = ?",
            (ts, item_id),
        )
    for item_id in cited_ids:
        conn.execute(
            "UPDATE knowledge_items SET cited_count = cited_count + 1, last_cited_at = ?, updated_at = ? WHERE id = ?",
            (ts, ts, item_id),
        )
    conn.commit()


# ── ReviewTask ──────────────────────────────────────────────────────

def create_review_task(conn: sqlite3.Connection, task: ReviewTask) -> None:
    conn.execute(
        """INSERT INTO review_tasks (id, item_id, review_type, assignee, payload, status, created_at, resolved_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (task.id, task.item_id, task.review_type.value, task.assignee,
         json.dumps(task.payload), task.status.value, task.created_at, task.resolved_at),
    )
    conn.commit()


def list_review_tasks(conn: sqlite3.Connection, assignee: str | None = None,
                       status: ReviewTaskStatus | None = None) -> list[ReviewTask]:
    query, params = "SELECT * FROM review_tasks WHERE 1=1", []
    if assignee is not None:
        query += " AND assignee = ?"
        params.append(assignee)
    if status is not None:
        query += " AND status = ?"
        params.append(status.value)
    rows = conn.execute(query, params).fetchall()
    return [
        ReviewTask(id=r["id"], item_id=r["item_id"], review_type=ReviewType(r["review_type"]),
                   assignee=r["assignee"], payload=json.loads(r["payload"]),
                   status=ReviewTaskStatus(r["status"]), created_at=r["created_at"],
                   resolved_at=r["resolved_at"])
        for r in rows
    ]


# ── RoutingTicket ───────────────────────────────────────────────────

def create_routing_ticket(conn: sqlite3.Connection, ticket: RoutingTicket) -> None:
    conn.execute(
        """INSERT INTO routing_tickets (id, question, domain_tags, status, assignee,
           resulting_item_id, created_at, resolved_at) VALUES (?,?,?,?,?,?,?,?)""",
        (ticket.id, ticket.question, json.dumps(ticket.domain_tags), ticket.status.value,
         ticket.assignee, ticket.resulting_item_id, ticket.created_at, ticket.resolved_at),
    )
    conn.commit()


def update_routing_ticket(conn: sqlite3.Connection, ticket_id: str, status: RoutingTicketStatus,
                           assignee: str | None = None, resulting_item_id: str | None = None) -> None:
    """RoutingTicket doesn't have a validated state machine the way KnowledgeItem does (DEV_SPEC
    never defines an illegal-transition table for it) — this is just a plain field update. The
    caller (routing flow code) is responsible for calling it in the right order
    (open->assigned->answered->structured); no validation happens here."""
    fields, params = ["status = ?"], [status.value]
    if assignee is not None:
        fields.append("assignee = ?")
        params.append(assignee)
    if resulting_item_id is not None:
        fields.append("resulting_item_id = ?")
        params.append(resulting_item_id)
    if status in (RoutingTicketStatus.STRUCTURED, RoutingTicketStatus.EXPIRED):
        fields.append("resolved_at = ?")
        params.append(now_iso())
    params.append(ticket_id)
    conn.execute(f"UPDATE routing_tickets SET {', '.join(fields)} WHERE id = ?", params)
    conn.commit()


def list_routing_tickets(conn: sqlite3.Connection, status: RoutingTicketStatus | None = None) -> list[RoutingTicket]:
    if status is None:
        rows = conn.execute("SELECT * FROM routing_tickets").fetchall()
    else:
        rows = conn.execute("SELECT * FROM routing_tickets WHERE status = ?", (status.value,)).fetchall()
    return [
        RoutingTicket(id=r["id"], question=r["question"], domain_tags=json.loads(r["domain_tags"]),
                      status=RoutingTicketStatus(r["status"]), assignee=r["assignee"],
                      resulting_item_id=r["resulting_item_id"], created_at=r["created_at"],
                      resolved_at=r["resolved_at"])
        for r in rows
    ]


# ── ConflictCase ────────────────────────────────────────────────────

def create_conflict_case(conn: sqlite3.Connection, case: ConflictCase) -> None:
    conn.execute(
        """INSERT INTO conflict_cases (id, new_item_id, old_item_id, judge_verdict,
           judge_rationale, resolution, created_at, resolved_at) VALUES (?,?,?,?,?,?,?,?)""",
        (case.id, case.new_item_id, case.old_item_id, case.judge_verdict.value,
         case.judge_rationale, case.resolution.value, case.created_at, case.resolved_at),
    )
    conn.commit()


def list_conflict_cases(conn: sqlite3.Connection, resolution: ConflictResolution | None = None) -> list[ConflictCase]:
    if resolution is None:
        rows = conn.execute("SELECT * FROM conflict_cases").fetchall()
    else:
        rows = conn.execute("SELECT * FROM conflict_cases WHERE resolution = ?", (resolution.value,)).fetchall()
    return [
        ConflictCase(id=r["id"], new_item_id=r["new_item_id"], old_item_id=r["old_item_id"],
                     judge_verdict=ConflictVerdict(r["judge_verdict"]), judge_rationale=r["judge_rationale"],
                     resolution=ConflictResolution(r["resolution"]), created_at=r["created_at"],
                     resolved_at=r["resolved_at"])
        for r in rows
    ]
