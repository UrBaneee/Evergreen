"""DEV_SPEC §4.1 — knowledge extraction: a structured LLM call, not an agent.

Single input (one Slack thread) → structured output (0-N candidate knowledge items, each with
owner/domain_tags/a suggested valid_until). This is a deterministic single-step task; wrapping it
in an agent adds no value — same design principle as Phase 5's conflict_detection.py.

suggested_valid_until_days is the real gap this closes: running the maintenance agent in Phase 5
found that without a valid_until, staleness detection can only guess from reading text, and
coverage was poor (2 out of 6 caught). This has the extraction stage assign a default review
period by knowledge type up front, instead of depending on the text happening to contain a
date stamp.
"""

import json

from src.corpus_dates import FICTIONAL_TODAY
from eval.corpus import render_doc_text

EXTRACTION_MODEL = "claude-sonnet-5"

_EXTRACTION_SYSTEM = """You extract durable institutional knowledge from a Slack thread for a
company knowledge base. Be conservative — only extract genuinely reusable facts, policies, or
how-tos that someone else would benefit from finding later. Skip pure chit-chat, one-off
troubleshooting specific to a single customer instance, or anything already vague/unconfirmed.
When in doubt, don't extract it (a cluttered review queue is worse than a missing fact).

For each extraction:
- statement: rephrase it as a SELF-CONTAINED fact/rule — someone reading only this statement
  (without the original thread) should understand it fully. Don't write "as discussed above" or
  reference the conversation.
- kind: "qa_pair" if it's most naturally framed as an answer to a specific question, "business_rule"
  if it's a standing policy/procedure.
- owner: the employee handle who stated this authoritatively (not whoever merely asked the
  question). Must be one of the handles that actually appears in the thread.
- domain_tags: 1-3 short tags describing the topic (e.g. deployment, api, pricing, database,
  support-sla, onboarding, refunds, troubleshooting, sdk, data-pipeline, compliance).
- suggested_valid_until_days: how many days from today this fact should be due for review, based
  on how likely this TYPE of fact is to change — not on any date mentioned in the thread itself.
  Use your judgment with these as rough anchors: pricing/rate-limits/quotas/numeric thresholds
  ~180 days (these get revised often); deployment/infra policy, SLAs, ownership/org-structure
  ~365 days (these change with reorgs/policy updates but less often); pure how-to/troubleshooting
  steps that aren't tied to a specific changeable number or policy → null (not usefully modeled as
  time-decaying). Use null whenever you're unsure rather than guessing a number."""

EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "extractions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "statement": {"type": "string"},
                    "kind": {"type": "string", "enum": ["qa_pair", "business_rule"]},
                    "owner": {"type": "string"},
                    "domain_tags": {"type": "array", "items": {"type": "string"}},
                    "suggested_valid_until_days": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                },
                "required": ["statement", "kind", "owner", "domain_tags", "suggested_valid_until_days"],
            },
        },
    },
    "required": ["extractions"],
}


def extract_from_doc(client, doc: dict) -> tuple[list[dict], object]:
    text = render_doc_text(doc)
    resp = client.messages.create(
        model=EXTRACTION_MODEL,
        max_tokens=2000,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": EXTRACTION_SCHEMA}},
        system=_EXTRACTION_SYSTEM,
        messages=[{"role": "user", "content": f"Slack thread ({doc['doc_id']}), today's date is "
                                                f"{FICTIONAL_TODAY}:\n\n{text}"}],
    )
    out_text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(out_text)["extractions"], resp.usage
