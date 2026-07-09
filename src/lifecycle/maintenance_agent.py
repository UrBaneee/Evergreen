"""DEV_SPEC §5.3 — the maintenance agent: the one genuine agent in the whole project.

Unlike conflict_detection.py's deterministic pipeline, this genuinely needs autonomous judgment:
among "content that looks outdated," "data proving something has never actually been used," and
"a conflict-review backlog waiting on owners," the agent itself decides what to check this patrol,
in what order, and how thoroughly — not a hardcoded if/else script. Implemented as a manual
tool-use loop over the standard Messages API (not the heavier Managed Agents approach that spins
up a sandboxed container — the "autonomy" here is about decision ordering, it doesn't need
capabilities like executing bash or writing files).

Honest data-reality tradeoffs (recorded as-is, this is a demo-stage project):
- Items loaded in bulk by Phase 2.4 (whole-document items like w02/s03/w04/s07/w03/t02) all have
  valid_until = None — staleness detection for these can only fall back to assess_staleness
  reading the content for textual cues. Only the fine-grained items produced by Phase 4 extraction
  (e.g. s03-x1) actually carry a valid_until (a default review period assigned by knowledge type),
  and list_expired_by_date is built for that batch. Both check paths coexist; neither replaces the
  other — see the comparison note on list_expired_by_date vs. assess_staleness.
- **Honest limitation**: valid_until = extraction date + a suggested number of days, which is
  necessarily "how much longer this stays valid from today," not "since when has this fact been
  stale." Measured against 2026-07-01 (the company profile's fictional today), every item newly
  extracted in Phase 4 has a valid_until in the future, so list_expired_by_date finds zero truly
  expired items this patrol. That doesn't mean the mechanism is useless — it means it guards
  against *future* drift, not against catching up on a backlog of historical conversations from a
  one-time bulk import. During that cold-start phase, the thing actually doing the work is
  assess_staleness's content-cue detection, which has its own ceiling (see the 5.3 patrol log:
  statements like the Friday freeze / VPN policy / Pro plan price / SLA have no textual "might be
  outdated" signal at all, so there's nothing for it to read).
- The "90 days without being cited" idea is meaningless at demo timescales (the system has only
  existed for a few hours), so retrieved_count/cited_count being zero is used as a substitute
  signal — the comment there notes this is a timescale tradeoff.
"""

import json
from datetime import datetime

from src.corpus_dates import FICTIONAL_TODAY
from src.models.entities import ReviewTask, ReviewType
from src.models.state_machine import ItemStatus
from src.store import dal

AGENT_MODEL = "claude-sonnet-5"

_AGENT_SYSTEM = """You are Evergreen's maintenance agent. Each patrol, you review the knowledge
base and decide your own priorities among four concerns:

0. Items with an explicit valid_until date that has already passed — this is the most authoritative
   signal available (it's a real date comparison, not an inference), so check this first via
   list_expired_by_date. Not every item has a valid_until set (it depends on whether it went
   through the extraction pipeline that assigns one) — for those, fall back to concern 1.
1. Content that shows internal signs of being outdated (old "last reviewed" dates, policies that
   sound like they could have changed, specific numbers/limits that are commonly revised) — for
   items that have NO valid_until date to check against.
2. Items that have proven to have zero real-world usage (retrieved_count/cited_count both 0)
   despite being in the knowledge base — candidates for review, not automatic deletion.
3. An open backlog of conflict-review tasks (from the conflict detector) that owners haven't
   addressed yet — you don't resolve these yourself, but you should factor backlog size into how
   much time you spend on the other checks this patrol (e.g. if the backlog is already large,
   don't pile on many new stale-flags this round).

You have tools to inspect the knowledge base and to act. You decide which items to examine, in
what order, and how many to actually flag or transition — you do not need to exhaustively check
every item if you judge the patrol scope should be narrower. Use mark_item_stale to transition
genuinely stale-looking, past-due, or zero-usage items (this creates a review task for the owner —
it does NOT delete anything, the owner still confirms). When you're done, call finish_patrol with a
narrative summary of what you found, what you did, and why you scoped the patrol the way you did.
That summary is the patrol log a human will read afterward."""

TOOLS = [
    {
        "name": "get_kb_overview",
        "description": "Get a summary of the knowledge base: active item count, per-item metadata "
                        "(id, owner, domain_tags, retrieved_count, cited_count), and the count of "
                        "open conflict-review tasks awaiting owner action.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "list_expired_by_date",
        "description": "List active items whose valid_until date has already passed (a real date "
                        "comparison against today, not an inference). Only covers items that have a "
                        "valid_until set — items without one won't appear here at all, check those "
                        "via assess_staleness instead.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "assess_staleness",
        "description": "Have an LLM read the full content of the given items and flag which ones "
                        "show internal signs of being outdated (old dates, stale-sounding policies). "
                        "Use this for items that have no valid_until date to check against directly.",
        "input_schema": {
            "type": "object",
            "properties": {"item_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["item_ids"],
        },
    },
    {
        "name": "mark_item_stale",
        "description": "Transition an item from active to stale and create a review task for its "
                        "owner. Use this for items you've judged to be genuinely outdated or to have "
                        "proven zero usage.",
        "input_schema": {
            "type": "object",
            "properties": {"item_id": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["item_id", "reason"],
        },
    },
    {
        "name": "finish_patrol",
        "description": "End the patrol and record your summary log.",
        "input_schema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]

_STALENESS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "item_id": {"type": "string"},
                    "likely_stale": {"type": "boolean"},
                    "rationale": {"type": "string"},
                },
                "required": ["item_id", "likely_stale", "rationale"],
            },
        },
    },
    "required": ["verdicts"],
}

_STALENESS_SYSTEM = """For each document, decide if it shows internal signs of being outdated:
an old "last reviewed"/"last updated" date relative to other documents, a specific number/limit/
price that sounds like the kind of thing that gets revised periodically, or language suggesting
the policy might not reflect current reality. Be conservative — only flag likely_stale=true when
there's a real internal cue, not just because the topic is one that COULD change in general."""


def _tool_get_kb_overview(conn) -> dict:
    active = dal.list_items(conn, statuses={ItemStatus.ACTIVE})
    open_conflicts = dal.list_review_tasks(conn)
    open_conflicts = [t for t in open_conflicts if t.review_type == ReviewType.CONFLICT and t.status.value == "open"]
    return {
        "today": FICTIONAL_TODAY,
        "n_active": len(active),
        "open_conflict_review_tasks": len(open_conflicts),
        "items": [{"id": i.id, "owner": i.owner, "domain_tags": i.domain_tags,
                   "valid_until": i.valid_until,
                   "retrieved_count": i.retrieved_count, "cited_count": i.cited_count} for i in active],
    }


def _tool_list_expired_by_date(conn) -> dict:
    today = datetime.strptime(FICTIONAL_TODAY, "%Y-%m-%d")
    active = dal.list_items(conn, statuses={ItemStatus.ACTIVE})
    with_valid_until = [i for i in active if i.valid_until is not None]
    expired = [i for i in with_valid_until if datetime.strptime(i.valid_until, "%Y-%m-%d") < today]
    return {
        "today": FICTIONAL_TODAY,
        "n_active_with_valid_until_set": len(with_valid_until),
        "expired": [{"id": i.id, "owner": i.owner, "valid_until": i.valid_until} for i in expired],
    }


def _tool_assess_staleness(client, conn, item_ids: list[str]) -> dict:
    items = [dal.get_item(conn, i) for i in item_ids]
    items = [i for i in items if i is not None]
    prompt = "\n\n".join(f"--- {i.id} ---\n{i.content}" for i in items)
    resp = client.messages.create(
        model=AGENT_MODEL, max_tokens=2000,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _STALENESS_SCHEMA}},
        system=_STALENESS_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text), resp.usage


def _tool_mark_item_stale(conn, item_id: str, reason: str) -> dict:
    item = dal.get_item(conn, item_id)
    if item is None:
        return {"error": f"no such item: {item_id}"}
    if item.status != ItemStatus.ACTIVE:
        return {"error": f"{item_id} is {item.status.value}, not active — cannot mark stale"}
    dal.transition_item_status(conn, item_id, ItemStatus.STALE)
    dal.create_review_task(conn, ReviewTask(
        id=f"rt-expiry-{item_id}", item_id=item_id, review_type=ReviewType.EXPIRY,
        assignee=item.owner or "unassigned", payload={"reason": reason},
    ))
    return {"ok": True, "item_id": item_id, "new_status": "stale"}


def run_patrol(client, conn, max_turns: int = 12) -> dict:
    messages = [{"role": "user", "content": "Begin your patrol of the knowledge base."}]
    usage_log = []
    tool_call_log = []

    for _ in range(max_turns):
        resp = client.messages.create(
            model=AGENT_MODEL, max_tokens=2000,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            system=_AGENT_SYSTEM, tools=TOOLS, messages=messages,
        )
        usage_log.append(resp.usage)
        messages.append({"role": "assistant", "content": resp.content})

        tool_uses = [b for b in resp.content if b.type == "tool_use"]
        if not tool_uses:
            break  # the model called neither a tool nor finish_patrol — treat as an abnormal end

        tool_results = []
        finished_summary = None
        for call in tool_uses:
            tool_call_log.append({"tool": call.name, "input": call.input})
            if call.name == "get_kb_overview":
                result = _tool_get_kb_overview(conn)
            elif call.name == "list_expired_by_date":
                result = _tool_list_expired_by_date(conn)
            elif call.name == "assess_staleness":
                result, usage = _tool_assess_staleness(client, conn, call.input["item_ids"])
                usage_log.append(usage)
            elif call.name == "mark_item_stale":
                result = _tool_mark_item_stale(conn, call.input["item_id"], call.input["reason"])
            elif call.name == "finish_patrol":
                finished_summary = call.input["summary"]
                result = {"ok": True}
            else:
                result = {"error": f"unknown tool: {call.name}"}
            tool_results.append({"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(result)})

        messages.append({"role": "user", "content": tool_results})
        if finished_summary is not None:
            return {"summary": finished_summary, "tool_calls": tool_call_log, "usage": usage_log, "turns": _ + 1}

    return {"summary": "(patrol did not call finish_patrol within max_turns — truncated)",
            "tool_calls": tool_call_log, "usage": usage_log, "turns": max_turns}
