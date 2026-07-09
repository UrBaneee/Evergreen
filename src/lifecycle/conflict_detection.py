"""DEV_SPEC §5.1 — conflict detection: a deterministic pipeline, not an agent.

Retrieve semantic near-neighbors → structured LLM three-way classification
(contradictory/complementary/duplicate, plus a not_related fallback so that "nearby but actually
unrelated" pairs aren't forced into a verdict) → dispose of the result per §1.6's rules. No step
in this flow has a branch that needs autonomous judgment — every input/output is deterministic,
so wrapping it in an agent would only make results harder to reproduce. That's why this module is
a plain structured LLM call rather than the Agent SDK (contrast with maintenance_agent.py, which
is where genuine autonomous decision-making actually belongs).
"""

import json
from dataclasses import dataclass

from src.models.entities import ConflictCase, ConflictResolution, ConflictVerdict, ReviewTask, ReviewTaskStatus, ReviewType
from src.models.state_machine import ItemStatus
from src.store import dal

CLASSIFY_MODEL = "claude-sonnet-5"

_CLASSIFY_SYSTEM = """You compare two internal knowledge items that were flagged as semantically
similar, and decide whether they represent a real conflict.

Set related=false if they're just topically adjacent but don't make claims about the same
specific fact, policy, or procedure (near-neighbor retrieval often surfaces loosely-related pairs
that aren't a real conflict at all — don't force a verdict on these).

If related=true, classify as exactly one of:
- contradictory: the two items make claims about the same specific fact/policy/procedure that
  CANNOT both be true at the same time (e.g. one says a process must go through X, the other says
  to skip X; one gives a number, the other gives a different number for the same thing).
- complementary: both discuss the same topic and are consistent with each other — one might add
  detail, context, or a related but distinct aspect. Not a conflict.
- duplicate: they describe essentially the same fact/procedure in different words — redundant,
  not conflicting.

Be conservative about "contradictory" — only use it when a reasonable reader would conclude the
two sources genuinely disagree, not just phrase things differently."""

CLASSIFY_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "related": {"type": "boolean"},
        "verdict": {"type": "string", "enum": ["contradictory", "complementary", "duplicate", "not_applicable"]},
        "rationale": {"type": "string"},
    },
    "required": ["related", "verdict", "rationale"],
}


@dataclass
class PairResult:
    item_a_id: str
    item_b_id: str
    related: bool
    verdict: str | None
    rationale: str


def find_candidate_pairs(conn, adapter, k: int = 4) -> list[tuple[str, str]]:
    """For each active item, find its k nearest neighbors (also active), deduped into unordered pairs."""
    active_items = dal.list_items(conn, statuses={ItemStatus.ACTIVE})
    pairs = set()
    for item in active_items:
        neighbors = adapter.retrieve_with_metadata(item.content, k=k + 1, strict_active_only=True)
        for n in neighbors:
            if n.item_id == item.id:
                continue
            pair = tuple(sorted([item.id, n.item_id]))
            pairs.add(pair)
    return sorted(pairs)


def classify_pair(client, item_a, item_b) -> PairResult:
    prompt = f"""ITEM A ({item_a.id}, owner={item_a.owner}):
{item_a.content}

ITEM B ({item_b.id}, owner={item_b.owner}):
{item_b.content}"""
    resp = client.messages.create(
        model=CLASSIFY_MODEL,
        max_tokens=500,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": CLASSIFY_SCHEMA}},
        system=_CLASSIFY_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    out = json.loads(text)
    verdict = out["verdict"] if out["related"] else None
    return PairResult(item_a_id=item_a.id, item_b_id=item_b.id, related=out["related"],
                       verdict=verdict, rationale=out["rationale"]), resp.usage


def apply_verdict(conn, result: PairResult) -> str:
    """Dispose of the pair per DEV_SPEC §1.6. Returns a human-readable description of what
    happened, for the patrol log."""
    if not result.related:
        return f"{result.item_a_id}/{result.item_b_id}: not related, skipped"

    item_a = dal.get_item(conn, result.item_a_id)
    item_b = dal.get_item(conn, result.item_b_id)

    if result.verdict == "duplicate":
        combined_retrieved = item_a.retrieved_count + item_b.retrieved_count
        combined_cited = item_a.cited_count + item_b.cited_count
        conn.execute("UPDATE knowledge_items SET retrieved_count=?, cited_count=? WHERE id IN (?,?)",
                     (combined_retrieved, combined_cited, item_a.id, item_b.id))
        conn.commit()
        dal.create_conflict_case(conn, ConflictCase(
            id=f"cc-{item_a.id}-{item_b.id}", new_item_id=item_a.id, old_item_id=item_b.id,
            judge_verdict=ConflictVerdict.DUPLICATE, judge_rationale=result.rationale,
            resolution=ConflictResolution.MERGED,
        ))
        return f"{item_a.id}/{item_b.id}: duplicate, usage stats merged (retrieved={combined_retrieved}, cited={combined_cited})"

    if result.verdict == "complementary":
        dal.create_conflict_case(conn, ConflictCase(
            id=f"cc-{item_a.id}-{item_b.id}", new_item_id=item_a.id, old_item_id=item_b.id,
            judge_verdict=ConflictVerdict.COMPLEMENTARY, judge_rationale=result.rationale,
            resolution=ConflictResolution.KEEP_BOTH,
        ))
        return f"{item_a.id}/{item_b.id}: complementary, both kept active"

    if result.verdict == "contradictory":
        dal.create_conflict_case(conn, ConflictCase(
            id=f"cc-{item_a.id}-{item_b.id}", new_item_id=item_a.id, old_item_id=item_b.id,
            judge_verdict=ConflictVerdict.CONTRADICTORY, judge_rationale=result.rationale,
            resolution=ConflictResolution.PENDING,
        ))
        for item in (item_a, item_b):
            if item.status == ItemStatus.ACTIVE:
                dal.transition_item_status(conn, item.id, ItemStatus.DISPUTED)
        dal.create_review_task(conn, ReviewTask(
            id=f"rt-conflict-{item_a.id}-{item_b.id}", item_id=item_a.id, review_type=ReviewType.CONFLICT,
            assignee=item_a.owner or item_b.owner or "unassigned",
            payload={"other_item_id": item_b.id, "item_a_owner": item_a.owner, "item_b_owner": item_b.owner,
                     "rationale": result.rationale},
            status=ReviewTaskStatus.OPEN,
        ))
        return (f"{item_a.id}/{item_b.id}: CONTRADICTORY — both -> disputed, "
                f"ReviewTask created for {item_a.owner or item_b.owner}")

    return f"{item_a.id}/{item_b.id}: verdict={result.verdict}, no action defined"


def run_conflict_detection(client, conn, adapter, k: int = 4) -> dict:
    pairs = find_candidate_pairs(conn, adapter, k=k)
    log, usage_log = [], []
    counts = {"contradictory": 0, "complementary": 0, "duplicate": 0, "not_related": 0}
    for item_a_id, item_b_id in pairs:
        item_a, item_b = dal.get_item(conn, item_a_id), dal.get_item(conn, item_b_id)
        result, usage = classify_pair(client, item_a, item_b)
        usage_log.append(usage)
        counts["not_related" if not result.related else result.verdict] = \
            counts.get("not_related" if not result.related else result.verdict, 0) + 1
        log.append(apply_verdict(conn, result))
    return {"n_pairs_examined": len(pairs), "counts": counts, "log": log, "usage": usage_log}
