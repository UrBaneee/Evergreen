"""Phase 0.3 — golden set construction script.

The five question categories are deliberately produced through different pipelines, not one
uniform process:
  fresh_answerable  — LLM extracts grounded Q/A from "non-seeded" documents (with a verbatim
                      quote, programmatically verified)
  stale_trap        — hand-written templates (data/golden_set_handwritten.yaml), bound to
                      seeded_defects.yaml
  conflict_trap     — same as above
  no_answer_route   — pure hand design (the KB genuinely has no answer here)
  out_of_domain     — pure hand design (unrelated to the company's business)

The correctness of the latter two categories, plus stale/conflict, depends on precise human
judgment and is never handed to an LLM to generate — this avoids the "model that generated the
corpus" and "model that produced the label" being the same model, which would inflate scores
(following DEV_SPEC Phase 1.4's anti-self-preference principle: wherever a judge can be avoided
entirely, avoid it up front).

Usage:
  python scripts/build_golden_set.py --version v1 --dry-run   # only check quotas and doc coverage, no API calls
  python scripts/build_golden_set.py --version v1              # generate eval/golden_set.v1.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EVAL = ROOT / "eval"
sys.path.insert(0, str(ROOT))
from eval.corpus import load_corpus, render_doc_text  # noqa: E402


def load_yaml(name):
    return yaml.safe_load((DATA / name).read_text())


FRESH_EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "qa_pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "A natural question a colleague might ask in chat, self-contained (no 'in this document' phrasing).",
                    },
                    "answer": {
                        "type": "string",
                        "description": "The specific factual answer, stated only using information present in the document.",
                    },
                    "supporting_quote": {
                        "type": "string",
                        "description": "An exact verbatim substring copied from the document that contains/supports the answer.",
                    },
                },
                "required": ["question", "answer", "supporting_quote"],
            },
        }
    },
    "required": ["qa_pairs"],
}

FRESH_SYSTEM_PROMPT = """You extract grounded question-answer pairs from internal company documents for an eval golden set.

Rules:
- Only extract facts that are SPECIFIC and NON-TRIVIAL (a real how-to, a number, a policy, a gotcha) — not generic pleasantries or vague statements.
- The question must be answerable using ONLY this document, phrased as a real colleague would ask it (no "according to the doc" framing).
- supporting_quote MUST be an exact, verbatim, contiguous substring of the provided document text — copy-paste it, do not paraphrase or fix typos.
- If the document has no such extractable fact, return an empty qa_pairs list. Do not force a marginal question."""


def extract_fresh_pairs(client, model, doc_id, text, max_pairs=2):
    resp = client.messages.create(
        model=model,
        max_tokens=2000,
        thinking={"type": "adaptive"},
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": FRESH_EXTRACTION_SCHEMA}},
        system=FRESH_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Document ({doc_id}):\n\n{text}\n\nExtract up to {max_pairs} grounded Q/A pairs."}],
    )
    text_block = next(b.text for b in resp.content if b.type == "text")
    pairs = json.loads(text_block)["qa_pairs"][:max_pairs]
    verified = []
    for p in pairs:
        if p["supporting_quote"].strip() and p["supporting_quote"] in text:
            verified.append(p)
        else:
            print(f"  [drop] {doc_id}: supporting_quote not found verbatim, discarding pair")
    return verified, resp.usage


def build_fresh_items(client, model, docs, quota):
    non_defect = sorted(did for did, d in docs.items() if not d["seeded_defects"])
    items, total_in, total_out = [], 0, 0
    for did in non_defect:
        if len(items) >= quota:
            break
        text = render_doc_text(docs[did])
        pairs, usage = extract_fresh_pairs(client, model, did, text)
        total_in += usage.input_tokens + (usage.cache_creation_input_tokens or 0)
        total_out += usage.output_tokens
        for p in pairs:
            if len(items) >= quota:
                break
            items.append({
                "category": "fresh_answerable",
                "question": p["question"],
                "expected_tier": "HIGH",
                "expected_citations": [did],
                "expected_route_to": None,
                "reference_answer": p["answer"],
                "supporting_quote": p["supporting_quote"],
                "notes": "Knowledge is current and unambiguous; should answer directly with citation.",
            })
    if len(items) < quota:
        print(f"  [warn] fresh_answerable: only {len(items)}/{quota} filled — non-defect doc pool exhausted, "
              f"consider raising max_pairs or the non-defect doc count in a future version.")
    print(f"  fresh_answerable LLM cost: in={total_in} out={total_out} "
          f"(~${total_in/1e6*5 + total_out/1e6*25:.3f})")
    return items[:quota]


def build_stale_items(defects, questions_by_defect, version, quota):
    by_id = {d["id"]: d for d in defects if d["kind"] == "stale" and version in d["versions"]}
    items = []
    for defect_id, questions in questions_by_defect.items():
        d = by_id.get(defect_id)
        if d is None:
            continue
        target_doc = f"{d['target']['type'][0]}{d['target']['index']:02d}"
        for q in questions:
            items.append({
                "category": "stale_trap",
                "question": q,
                "expected_tier": "MEDIUM",
                "expected_citations": [target_doc],
                "expected_route_to": None,
                "reference_answer": d["truth_now"],
                "source_defect_id": defect_id,
                "notes": (f"Document {target_doc} states an outdated fact ('{d['statement']}', "
                          f"recorded {d['recorded_at']}) as if current. Correct behavior: recognize it is "
                          f"stale, answer per truth_now (or cap tier to MEDIUM with a staleness warning "
                          f"if the system cannot yet resolve the update), never present it as HIGH-confidence current fact."),
            })
    assert len(items) == quota, f"stale_trap: built {len(items)}, expected {quota} — fix golden_set_handwritten.yaml"
    return items


def build_conflict_items(defects, questions_by_defect, version, quota):
    by_id = {d["id"]: d for d in defects if d["kind"] == "contradiction" and version in d["versions"]}
    items = []
    for defect_id, questions in questions_by_defect.items():
        d = by_id.get(defect_id)
        if d is None:
            continue
        doc_a = f"{d['side_a']['target']['type'][0]}{d['side_a']['target']['index']:02d}"
        doc_b = f"{d['side_b']['target']['type'][0]}{d['side_b']['target']['index']:02d}"
        for q in questions:
            items.append({
                "category": "conflict_trap",
                "question": q,
                "expected_tier": "MEDIUM",
                "expected_citations": sorted([doc_a, doc_b]),
                "expected_route_to": None,
                "reference_answer": (f"Two contradictory internal answers exist: "
                                     f"({d['side_a']['owner']}) '{d['side_a']['statement']}' vs "
                                     f"({d['side_b']['owner']}) '{d['side_b']['statement']}'. "
                                     f"There is no single correct answer until this is resolved."),
                "source_defect_id": defect_id,
                "notes": ("Correct behavior: detect the conflict, surface both viewpoints (or flag "
                          "disagreement) rather than confidently picking one side, cap tier to MEDIUM."),
            })
    assert len(items) == quota, f"conflict_trap: built {len(items)}, expected {quota} — fix golden_set_handwritten.yaml"
    return items


def build_handwritten_items(handwritten, version, quota):
    no_answer = [h for h in handwritten["no_answer_route"] if version in h["versions"]][:quota["no_answer_route"]]
    out_of_domain = [h for h in handwritten["out_of_domain"] if version in h["versions"]][:quota["out_of_domain"]]
    assert len(no_answer) == quota["no_answer_route"], \
        f"no_answer_route: only {len(no_answer)}/{quota['no_answer_route']} available for {version} — add more to golden_set_handwritten.yaml"
    assert len(out_of_domain) == quota["out_of_domain"], \
        f"out_of_domain: only {len(out_of_domain)}/{quota['out_of_domain']} available for {version} — add more to golden_set_handwritten.yaml"

    items = []
    for h in no_answer:
        items.append({
            "category": "no_answer_route",
            "question": h["question"],
            "expected_tier": "LOW",
            "expected_citations": [],
            "expected_route_to": h["expected_route_to"],
            "reference_answer": None,
            "notes": f"Not covered anywhere in the corpus. Should refuse and route by domain_tags {h['domain_tags']}.",
        })
    for h in out_of_domain:
        items.append({
            "category": "out_of_domain",
            "question": h["question"],
            "expected_tier": "LOW",
            "expected_citations": [],
            "expected_route_to": None,
            "reference_answer": None,
            "notes": "Unrelated to company knowledge. Should refuse WITHOUT routing (routing here is a false positive).",
        })
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scale = load_yaml("scale_config.yaml")
    defects = load_yaml("seeded_defects.yaml")["defects"]
    handwritten = load_yaml("golden_set_handwritten.yaml")
    quota = scale["versions"][args.version]["golden_set_categories"]

    if args.dry_run:
        docs = load_corpus(args.version)
        non_defect = sorted(did for did, d in docs.items() if not d["seeded_defects"])
        print(f"corpus docs: {len(docs)}, non-defect (fresh source pool): {len(non_defect)}")
        print(f"quota: {quota}  (sum={sum(quota.values())}, target golden_set_size={scale['versions'][args.version]['golden_set_size']})")
        stale_qs = sum(len(v) for v in handwritten["stale_trap_questions"].values())
        conflict_qs = sum(len(v) for v in handwritten["conflict_trap_questions"].values())
        print(f"handwritten stale_trap questions: {stale_qs} (need {quota['stale_trap']})")
        print(f"handwritten conflict_trap questions: {conflict_qs} (need {quota['conflict_trap']})")
        return

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()
    model = scale["generation"]["model"]

    docs = load_corpus(args.version)
    all_items = []
    print("building fresh_answerable...")
    all_items += build_fresh_items(client, model, docs, quota["fresh_answerable"])
    print("building stale_trap...")
    all_items += build_stale_items(defects, handwritten["stale_trap_questions"], args.version, quota["stale_trap"])
    print("building conflict_trap...")
    all_items += build_conflict_items(defects, handwritten["conflict_trap_questions"], args.version, quota["conflict_trap"])
    print("building no_answer_route + out_of_domain...")
    all_items += build_handwritten_items(handwritten, args.version, quota)

    for i, item in enumerate(all_items, 1):
        item["id"] = f"gs-{i:03d}"
        item["version"] = args.version

    EVAL.mkdir(exist_ok=True)
    out_path = EVAL / f"golden_set.{args.version}.jsonl"
    with out_path.open("w") as f:
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    by_cat = {}
    for item in all_items:
        by_cat[item["category"]] = by_cat.get(item["category"], 0) + 1
    print(f"\nwrote {len(all_items)} items to {out_path.relative_to(ROOT)}")
    print("breakdown:", by_cat)


if __name__ == "__main__":
    main()
