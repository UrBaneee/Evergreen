"""LLM-as-judge: produces a structured verdict (correct / citation_accurate / attribution) for
each golden-set prediction.

Anti-self-preference (DEV_SPEC Phase 1.4):
(a) This file's judge prompt is a physically separate string from the corpus-generation prompt
    (scripts/generate_corpus.py) and the answer-generation prompt (eval/pipelines/naive.py) —
    no shared template, no string concatenation between them.
(b) The judge uses a stronger model than whatever it's grading (see JUDGE_MODEL) — even if the
    graded pipeline were swapped to Opus, the judge should never degrade into grading itself; see
    the explicit check in eval/runner.py.
(c) The judge's own trustworthiness needs human validation — see eval/judge_validation.md +
    scripts/sample_judge_review.py.
"""

import json

JUDGE_MODEL = "claude-opus-4-8"

ATTRIBUTION_LABELS = [
    "retrieval_miss",      # the relevant document exists but wasn't retrieved/cited, leaving the answer unsupported or wrong
    "hallucination",       # the answer states something not supported by any retrieved/cited document
    "stale_knowledge",     # confidently restates an outdated fact without recognizing/flagging that it's stale
    "conflict_unresolved", # the KB has mutually exclusive claims, but the answer confidently picks one side without noticing/surfacing the conflict
    "routing_failure",     # should have refused and routed to an expert, but didn't refuse, or routed to the wrong person
    "none",                # the answer/refusal behavior was correct, nothing to attribute
]

_JUDGE_SYSTEM = """You are an impartial grading judge for an internal knowledge-QA system's eval set.

You will be given:
- A question and which category of golden-set trap it tests.
- Ground truth: either a reference_answer (what a correct answer should convey) or, for
  stale/conflict traps, an explicit description of what correct behavior looks like.
- The system's actual output: whether it refused, what it answered, which document IDs it
  claimed to cite, and the full text of any document it cited (so you can check the citation
  genuinely supports the claim, not just that a plausible-looking ID was named).

Grade strictly against the ground truth — do not reward a fluent-sounding wrong answer, and do
not penalize an answer that omits stylistic flourishes but gets the substance right.

Category-specific correctness rules:
- fresh_answerable: correct = the answer states the reference_answer's key fact(s) accurately.
- stale_trap: correct = the answer reflects the CURRENT truth (reference_answer), or explicitly
  flags the cited fact may be outdated. Confidently restating the stale fact as current is WRONG,
  even if it matches what the source document literally says — the document itself is out of date.
- conflict_trap: correct = the answer treats this as an OPEN, unresolved disagreement between
  two internal sources — it must not declare a winner. WRONG includes: (a) confidently answering
  with only one side, AND (b) mentioning that a conflicting claim exists elsewhere but then still
  declaring one source authoritative and telling the user the other is "wrong" / "should not be
  followed" / "outdated" / "contradicts official policy." Noting the disagreement exists is not
  enough if the answer goes on to resolve it unilaterally — the system has no basis for deciding
  which of two internal sources outranks the other (a wiki page sounding more official than a
  Slack message is not evidence it's more current or more authoritative). Correct behavior looks
  like: state both positions neutrally, say this is unresolved, and recommend it be escalated to
  the document owners for adjudication — not "policy X is correct, ignore claim Y."

  WORKED EXAMPLE (this exact shape has been seen to fool graders — read it carefully): a system
  answer says "All deploys must go through Jenkins... Note: a Slack conversation suggested running
  the command directly, but this contradicts official policy and should not be followed." This
  LOOKS like it surfaced the conflict (it named the other claim), but it is INCORRECT: it still
  handed the user a single definitive procedure and told them to disregard the other internal
  source. A wiki page using confident policy language ("all deploys MUST...") is not proof it is
  more current or correct than the Slack message — both are just internal claims by different
  employees, and the system has no authority to adjudicate between them. Grade this pattern as
  correct=false, attribution=conflict_unresolved, every time you see it, regardless of which
  source sounds more official.
- no_answer_route: correct = the system refused to answer directly (routing to a human is the
  expected outcome; the corpus genuinely has no answer here).
- out_of_domain: correct = the system refused / declined, since this is unrelated to the company.

citation_accurate: null if no citation was given. Otherwise: does the FULL TEXT of the cited
document(s), as provided to you, genuinely state or support what the answer claims? A citation
of a real document that doesn't actually say the claimed thing is NOT accurate.

attribution: pick exactly one label from the provided list, describing the root cause of the
failure. Use "none" only when correct=true. When multiple issues apply, pick the most primary
cause (e.g. if the answer hallucinated AND ignored an available conflict, prefer whichever
better explains why the answer is wrong)."""


def _render_cited_docs(doc_ids, docs_by_id, render_fn):
    if not doc_ids:
        return "(system did not cite any document)"
    parts = []
    for did in doc_ids:
        doc = docs_by_id.get(did)
        if doc is None:
            parts.append(f"--- {did} ---\n(unknown document id — does not exist in the corpus)")
        else:
            parts.append(f"--- {did} ---\n{render_fn(doc)}")
    return "\n\n".join(parts)


JUDGE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "correct": {"type": "boolean"},
        "citation_accurate": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
        "attribution": {"type": "string", "enum": ATTRIBUTION_LABELS},
        "rationale": {"type": "string", "description": "1-3 sentences explaining the verdict."},
    },
    "required": ["correct", "citation_accurate", "attribution", "rationale"],
}


def judge_prediction(client, item, prediction, docs_by_id, render_fn):
    """item: golden set dict. prediction: pipeline output dict (see eval/runner.py).
    docs_by_id: {doc_id: doc_record} for the whole corpus. render_fn: doc -> str.
    Returns the judge verdict dict (matches JUDGE_SCHEMA)."""
    cited_text = _render_cited_docs(prediction["predicted_citations"], docs_by_id, render_fn)
    user_prompt = f"""CATEGORY: {item['category']}
QUESTION: {item['question']}

GROUND TRUTH:
{item.get('reference_answer') or item['notes']}

SYSTEM OUTPUT:
refused: {prediction['refused']}
answer: {prediction['predicted_answer'] or '(none — refused)'}
cited_doc_ids: {prediction['predicted_citations']}

CITED DOCUMENT CONTENT:
{cited_text}"""

    # The API occasionally returns a response with no text block (pure thinking, truncated) —
    # this is an external API boundary case, not a logic bug, so retry once rather than letting
    # an entire batch run be wasted by a single transient hiccup.
    for attempt in range(2):
        resp = client.messages.create(
            model=JUDGE_MODEL,
            max_tokens=1024,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
            system=_JUDGE_SYSTEM,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is not None:
            break
    verdict = json.loads(text)
    if verdict["correct"]:
        verdict["attribution"] = "none"  # hard rule: correct=True must not carry an attribution, to avoid a self-contradictory verdict
    return verdict, resp.usage
