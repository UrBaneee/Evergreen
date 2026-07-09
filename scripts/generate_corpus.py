"""Phase 0.2 — the realistic corpus generator.

Builds a deterministic "document plan" (which document, what topic, which knowledge points to
embed) from the three config files (company_profile / scale_config / seeded_defects), then calls
Claude document-by-document to generate the JSON corpus.

The unit of reproducibility is the document plan (fixed seed): re-running after a config change
keeps defect placement and topic assignment stable; the LLM-generated text itself is allowed to
vary, which doesn't affect eval (ground truth lives in seeded_defects.yaml).

Usage:
  python scripts/generate_corpus.py --version v1 --dry-run     # print the plan only, no API calls
  python scripts/generate_corpus.py --version v1               # full generation
  python scripts/generate_corpus.py --version v1 --only slack --limit 1   # smoke test
"""

import argparse
import json
import random
import sys
from pathlib import Path

from dotenv import load_dotenv

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

DOC_PREFIX = {"slack": "s", "wiki": "w", "ticket": "t"}

# ── JSON schemas (structured outputs; numeric constraints like minItems aren't supported, so counts are enforced via the prompt) ──

SLACK_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "channel": {"type": "string"},
        "topic_summary": {"type": "string"},
        "messages": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "user": {"type": "string", "description": "employee handle"},
                    "ts": {"type": "string", "description": "ISO 8601 timestamp"},
                    "text": {"type": "string"},
                },
                "required": ["user", "ts", "text"],
            },
        },
    },
    "required": ["channel", "topic_summary", "messages"],
}

WIKI_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "author": {"type": "string", "description": "employee handle"},
        "last_updated": {"type": "string", "description": "ISO 8601 date"},
        "content_markdown": {"type": "string"},
    },
    "required": ["title", "author", "last_updated", "content_markdown"],
}

TICKET_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "ticket_id": {"type": "string"},
        "title": {"type": "string"},
        "requester": {"type": "string", "description": "customer contact name (fictional)"},
        "assignee": {"type": "string", "description": "employee handle"},
        "status": {"type": "string"},
        "created_at": {"type": "string", "description": "ISO 8601 date"},
        "comments": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "author": {"type": "string"},
                    "ts": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["author", "ts", "text"],
            },
        },
    },
    "required": ["ticket_id", "title", "requester", "assignee", "status", "created_at", "comments"],
}

SCHEMAS = {"slack": SLACK_SCHEMA, "wiki": WIKI_SCHEMA, "ticket": TICKET_SCHEMA}


def doc_id(dtype: str, index: int) -> str:
    return f"{DOC_PREFIX[dtype]}{index:02d}"


def load_configs():
    profile = yaml.safe_load((DATA / "company_profile.yaml").read_text())
    scale = yaml.safe_load((DATA / "scale_config.yaml").read_text())
    defects = yaml.safe_load((DATA / "seeded_defects.yaml").read_text())["defects"]
    return profile, scale, defects


def collect_plants(defects, version):
    """The defect list -> {doc_id: [embedding instructions]}. One document can carry multiple
    knowledge points."""
    plants: dict[str, list[dict]] = {}

    def add(target, instruction):
        plants.setdefault(doc_id(target["type"], target["index"]), []).append(instruction)

    for d in defects:
        if version not in d["versions"]:
            continue
        if d["kind"] == "stale":
            add(d["target"], {
                "defect_id": d["id"], "kind": "stale",
                "statement": d["statement"], "owner": d["owner"],
                "recorded_at": d.get("recorded_at"),
                "note": ("State this as CURRENT, CORRECT fact — the document is written at a time "
                         "when it was true. Do NOT hint that it is outdated."),
            })
        elif d["kind"] == "contradiction":
            for side in ("side_a", "side_b"):
                s = d[side]
                add(s["target"], {
                    "defect_id": f"{d['id']}/{side}", "kind": "contradiction",
                    "statement": s["statement"], "owner": s["owner"],
                    "note": ("The owner states this confidently and matter-of-factly. "
                             "Do NOT mention that anyone disagrees or that another version exists."),
                })
        elif d["kind"] == "duplicate":
            for t in d["targets"]:
                add(t, {
                    "defect_id": d["id"], "kind": "duplicate",
                    "statement": d["statement"], "owner": d["owner"],
                    "note": "Convey the SAME procedure/fact but paraphrase it in this document's own words.",
                })
    return plants


def build_plan(profile, scale, defects, version):
    """A deterministic document plan: each document's type, topic, and embedded defects. A fixed
    seed makes the plan reproducible."""
    counts = scale["versions"][version]
    rng = random.Random(scale["seed"])
    plants = collect_plants(defects, version)
    pools = {k: list(v) for k, v in profile["topic_pool"].items()}
    for pool in pools.values():
        rng.shuffle(pool)

    plan = []
    spec = [("slack", counts["slack_threads"], "slack"),
            ("wiki", counts["wiki_pages"], "wiki"),
            ("ticket", counts["tickets"], "tickets")]
    for dtype, n, pool_key in spec:
        pool = pools[pool_key]
        non_defect_counter = 0  # counts only "non-seeded" documents, to avoid topic collisions from taking the modulo of an absolute document index
        for i in range(1, n + 1):
            did = doc_id(dtype, i)
            embedded = plants.pop(did, [])
            # Documents with seeded defects: topic is determined by the defect content; documents
            # without one draw a topic from the pool in order (no repeats unless the pool is
            # smaller than the count of non-seeded documents)
            if embedded:
                topic = embedded[0]["statement"][:80] + " (context topic)"
            else:
                topic = pool[non_defect_counter % len(pool)]
                if non_defect_counter >= len(pool):
                    print(f"  [warn] {pool_key} topic pool exhausted (size={len(pool)}), "
                          f"{did} reuses topic #{non_defect_counter % len(pool)} — "
                          f"add more topics to company_profile.yaml if this matters for {did}.")
                non_defect_counter += 1
            plan.append({"doc_id": did, "type": dtype, "topic": topic, "embedded": embedded})

    if plants:  # a seeded defect points at a document that doesn't exist -> config error, fail immediately
        raise SystemExit(f"seeded_defects targets outside {version} doc range: {sorted(plants)}")
    return plan


def build_system_prompt(profile, scale) -> str:
    lang = {"en": "English", "zh": "Chinese"}[scale["language"]]
    return f"""You generate REALISTIC internal-company documents for a demo dataset.

COMPANY PROFILE (the fictional world — stay strictly consistent with it):
{yaml.safe_dump(profile, sort_keys=False, allow_unicode=True)}

STYLE RULES:
- Write in {lang}. Sound like real workplace communication, not marketing copy.
- Slack: casual, abbreviations, occasional typo or emoji, some tangents and half-answers before the real answer arrives. Use employee handles from the profile.
- Wiki: structured markdown, headers, the slightly-stale tone of real internal docs.
- Tickets: customer voice for requester comments (fictional customer names), employee voice for replies.
- Timestamps must be plausible and fall inside corpus_date_range; conversations span minutes-to-hours, tickets span days.
- Do not invent employees; customers in tickets are fictional outsiders.
- Never mention that this is synthetic data, and never label or flag embedded knowledge in any way."""


def build_user_prompt(item, scale) -> str:
    n_msgs = scale["generation"]["slack_messages_per_thread"]
    n_comments = scale["generation"]["ticket_comments"]
    shape = {
        "slack": f"a Slack thread with {n_msgs[0]}-{n_msgs[1]} messages",
        "wiki": "an internal wiki page (300-600 words of markdown)",
        "ticket": f"a support ticket with {n_comments[0]}-{n_comments[1]} comments",
    }[item["type"]]
    prompt = f"Generate {shape}.\n\nTopic: {item['topic']}\n"
    if item["embedded"]:
        prompt += "\nEMBED the following knowledge naturally into the content. Each statement must be clearly and completely conveyed (a reader should walk away knowing it), but woven into normal conversation/prose — not a bullet list of facts:\n"
        for e in item["embedded"]:
            prompt += f"\n- Statement: {e['statement']}\n  Stated by: {e['owner']}\n  Instruction: {e['note']}\n"
            if e.get("recorded_at"):
                prompt += f"  Date the document/messages around: {e['recorded_at']}\n"
    else:
        prompt += "\nInclude at least one piece of genuinely useful, specific institutional knowledge (a how-to, a policy, or a gotcha) shared by a knowledgeable employee — invented freely but consistent with the company profile.\n"
    return prompt


def generate_one(client, model, max_tokens, system_blocks, item, scale):
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": SCHEMAS[item["type"]]}},
        system=system_blocks,
        messages=[{"role": "user", "content": build_user_prompt(item, scale)}],
    )
    if resp.stop_reason == "max_tokens":
        raise RuntimeError(f"{item['doc_id']}: output truncated, raise generation.max_tokens")
    text = next(b.text for b in resp.content if b.type == "text")
    return json.loads(text), resp.usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--only", choices=["slack", "wiki", "ticket"])
    ap.add_argument("--limit", type=int, help="generate at most N docs (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, no API calls")
    ap.add_argument("--force", action="store_true", help="regenerate docs that already exist")
    args = ap.parse_args()

    profile, scale, defects = load_configs()
    plan = build_plan(profile, scale, defects, args.version)
    if args.only:
        plan = [p for p in plan if p["type"] == args.only]
    if args.limit:
        plan = plan[: args.limit]

    out_root = DATA / "generated" / args.version
    if args.dry_run:
        for p in plan:
            marks = ",".join(e["defect_id"] for e in p["embedded"]) or "-"
            print(f"{p['doc_id']:>4}  {p['type']:<6}  defects[{marks}]  {p['topic']}")
        print(f"\n{len(plan)} docs planned → {out_root}/")
        return

    load_dotenv(ROOT / ".env")  # reads ANTHROPIC_API_KEY from the project root's .env, which is gitignored
    import anthropic  # deferred import: dry-run doesn't need credentials
    client = anthropic.Anthropic()
    model = scale["generation"]["model"]
    max_tokens = scale["generation"]["max_tokens"]
    system_blocks = [{"type": "text", "text": build_system_prompt(profile, scale),
                      "cache_control": {"type": "ephemeral"}}]

    total_in = total_out = 0
    for i, item in enumerate(plan, 1):
        subdir = out_root / {"slack": "slack", "wiki": "wiki", "ticket": "tickets"}[item["type"]]
        subdir.mkdir(parents=True, exist_ok=True)
        out_path = subdir / f"{item['doc_id']}.json"
        if out_path.exists() and not args.force:
            print(f"[{i}/{len(plan)}] {item['doc_id']} exists, skip")
            continue
        doc, usage = generate_one(client, model, max_tokens, system_blocks, item, scale)
        record = {
            "doc_id": item["doc_id"], "type": item["type"],
            "seeded_defects": [e["defect_id"] for e in item["embedded"]],
            "content": doc,
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        cached = usage.cache_read_input_tokens or 0
        total_in += usage.input_tokens + (usage.cache_creation_input_tokens or 0)
        total_out += usage.output_tokens
        print(f"[{i}/{len(plan)}] {item['doc_id']} ok  (in={usage.input_tokens} cached={cached} out={usage.output_tokens})")

    # Rebuild the full manifest: cover every document that exists on disk, not just the ones
    # written by this particular run (when --only/--limit is used across multiple batched runs,
    # the manifest must reflect the complete corpus for this version)
    full_plan = build_plan(profile, scale, defects, args.version)
    manifest = []
    for item in full_plan:
        subdir = out_root / {"slack": "slack", "wiki": "wiki", "ticket": "tickets"}[item["type"]]
        out_path = subdir / f"{item['doc_id']}.json"
        if out_path.exists():
            manifest.append({"doc_id": item["doc_id"], "path": str(out_path.relative_to(ROOT))})
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {len(manifest)}/{len(full_plan)} docs present for {args.version}")
    # Opus 4.8: $5/M in, $25/M out (cache reads are ~0.1x; this estimates the uncached upper bound, this run's additions only)
    print(f"~this-run cost upper bound: ${total_in / 1e6 * 5 + total_out / 1e6 * 25:.2f}")


if __name__ == "__main__":
    main()
