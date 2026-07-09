"""DEV_SPEC §6.1 — routing match: a RoutingTicket is matched to an expert by domain_tags.

Distinct from the expected_route_to label on golden-set no_answer_route items — this is what the
system genuinely does at inference time: given a refused question, infer its domain_tags, then
match against the best-fitting employee in company_profile.yaml. The golden-set label is only
used to score the result afterward; it never participates in the matching process itself.
"""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent.parent

_TAGS_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"domain_tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["domain_tags"],
}

# The actual vocabulary of employee expertise tags (see company_profile.yaml) — fed directly into
# the inference prompt to force it to pick from this known set, rather than inventing broad
# near-synonyms of its own (e.g. slapping a broad tag like "infra"/"deployment" on a question that
# should really get a precise tag like "database"/"postgres", which then lets an unrelated
# employee "steal" the match via a coincidental overlap on an irrelevant tag).
_KNOWN_TAGS = [
    "deployment", "infra", "ci-cd", "api", "rate-limits", "integrations", "webhooks",
    "database", "postgres", "backups", "data-pipeline", "warehouse", "scheduled-reports",
    "data-quality", "retention-policy", "compliance", "support-sla", "onboarding", "refunds",
    "troubleshooting", "sdk", "customer-config", "pricing", "plans", "contracts", "solutions",
]

_TAGS_SYSTEM = f"""Pick the 1-2 MOST SPECIFIC tags that describe what this question is really
about, from this exact vocabulary (don't invent new tags, and don't pick broad/generic ones when
a more specific one applies):

{", ".join(_KNOWN_TAGS)}

Prefer precision over coverage. A question about rotating Postgres credentials is about
"database"/"postgres" specifically — NOT "infra" or "deployment", even though those are
technically adjacent. Picking too many broad tags dilutes matching to the right specialist;
picking the single most specific tag is usually better than picking three loosely-related ones."""

TAGS_MODEL = "claude-sonnet-5"


def load_employees() -> list[dict]:
    profile = yaml.safe_load((ROOT / "data" / "company_profile.yaml").read_text())
    return profile["employees"]


def infer_domain_tags(client, question: str) -> tuple[list[str], object]:
    resp = client.messages.create(
        model=TAGS_MODEL, max_tokens=300,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _TAGS_SCHEMA}},
        system=_TAGS_SYSTEM,
        messages=[{"role": "user", "content": question}],
    )
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text)["domain_tags"], resp.usage


def match_expert(domain_tags: list[str], employees: list[dict] | None = None) -> str | None:
    """Scores each employee by overlap with expertise_tags and returns the top scorer. Returns
    None on zero overlap (routing to nobody genuinely happens sometimes, and callers should
    handle it — never force a match to someone who isn't actually a fit).

    Sort order: overlap *count* first, then overlap as a *fraction of that employee's total
    expertise tags* as a tiebreaker — so a specialist whose one matching tag represents most of
    their expertise beats someone who happens to share one broad tag that's just one of many
    unrelated specialties they have."""
    employees = employees or load_employees()
    scored = []
    tag_set = {t.lower() for t in domain_tags}
    for emp in employees:
        emp_tags = {t.lower() for t in emp["expertise_tags"]}
        overlap = len(tag_set & emp_tags)
        if overlap > 0:
            specialization_ratio = overlap / len(emp_tags)
            scored.append((overlap, specialization_ratio, emp["handle"]))
    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return scored[0][2]


def route_question(client, question: str) -> dict:
    """One-shot: infer tags + match an expert. Returns {domain_tags, matched_handle}."""
    domain_tags, usage = infer_domain_tags(client, question)
    matched = match_expert(domain_tags)
    return {"domain_tags": domain_tags, "matched_handle": matched}, usage
