"""DEV_SPEC §6.2 — expert answer capture and structuring.

Different from src/extraction/extract.py: that module's input is a whole Slack thread (a
multi-person conversation that might contain 0-N knowledge items), whereas this input is a single
Q&A pair (already known to be valid knowledge — no "should this even be extracted" judgment
needed), just structuring it into the shape a KnowledgeItem needs. So it's an independent, simpler
prompt rather than reusing the same function.

simulate_expert_answer() is a demo/eval-only simulation layer (confirmed with the user: simulate
the expert's answer via LLM rather than requiring a real person to type an answer into
app/expert_inbox.py) — in production this step should be a real person typing into a Streamlit
inbox; this function only stands in for that during eval/demo scenarios.
"""

import json

from src.corpus_dates import FICTIONAL_TODAY
from src.routing.matcher import load_employees

CAPTURE_MODEL = "claude-sonnet-5"

_SIMULATE_SYSTEM = """You are role-playing a specific employee at Ternwave Analytics answering a
colleague's question in Slack, based on your stated role and expertise. Answer genuinely,
specifically, and with the confident, slightly informal tone of a real subject-matter expert
replying to a coworker — invent plausible, internally-consistent specifics (exact numbers,
command names, policy details) as a real expert would, rather than being vague or hedging.
Keep it to 2-4 sentences, like an actual Slack reply."""

_STRUCTURE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "statement": {"type": "string"},
        "kind": {"type": "string", "enum": ["qa_pair", "business_rule"]},
        "domain_tags": {"type": "array", "items": {"type": "string"}},
        "suggested_valid_until_days": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    },
    "required": ["statement", "kind", "domain_tags", "suggested_valid_until_days"],
}

_STRUCTURE_SYSTEM = """Rephrase this Q&A exchange into a SELF-CONTAINED knowledge statement —
someone reading only the statement (without seeing the question) should understand the fact
fully. Assign domain_tags and suggested_valid_until_days using the same judgment as general
knowledge extraction: pricing/rate-limits/numeric-threshold facts ~180 days, policy/ownership
facts ~365 days, pure how-to/troubleshooting steps not tied to a changeable number -> null."""


def simulate_expert_answer(client, question: str, expert_handle: str) -> tuple[str, object]:
    employees = {e["handle"]: e for e in load_employees()}
    emp = employees[expert_handle]
    prompt = (f"You are {emp['name']} ({emp['handle']}), {emp['role']} in {emp['department']}. "
              f"Your expertise: {', '.join(emp['expertise_tags'])}.\n\n"
              f"A colleague asks in Slack: \"{question}\"\n\nReply as {emp['handle']}:")
    resp = client.messages.create(
        model=CAPTURE_MODEL, max_tokens=400,
        thinking={"type": "adaptive"}, output_config={"effort": "low"},
        system=_SIMULATE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return text, resp.usage


def structure_expert_answer(client, question: str, answer: str) -> tuple[dict, object]:
    prompt = f"QUESTION: {question}\nANSWER: {answer}\n\nToday's date is {FICTIONAL_TODAY}."
    resp = client.messages.create(
        model=CAPTURE_MODEL, max_tokens=600,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _STRUCTURE_SCHEMA}},
        system=_STRUCTURE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text), resp.usage
