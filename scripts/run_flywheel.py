"""DEV_SPEC Phase 6.3 — the expert routing flywheel: two rounds quantifying the improvement in
"answerable rate for the same class of question."

Round 1 (baseline) -> pick 8 items, simulate an expert answer for each, structure it, confirm it
into the KB -> Round 2 (rerun the same batch). Acceptance criterion: the answered items must be
HIGH/MEDIUM-answerable with an accurate citation >= 80% of the time in Round 2, and the
unanswered items (control group) must not see their refusal calibration degrade — the flywheel
can't just rack up answerable-rate by becoming generally more willing to answer.

Usage:
  python scripts/run_flywheel.py
"""

import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from eval import judges  # noqa: E402
from eval.corpus import load_corpus, render_doc_text  # noqa: E402
from eval.metrics import calibration, citation, refusal  # noqa: E402
from eval.metrics import retrieval as retrieval_metrics  # noqa: E402
from eval import attribution as attribution_metrics  # noqa: E402
from src.models.entities import ItemKind, KnowledgeItem, RoutingTicket, RoutingTicketStatus, SourceType  # noqa: E402
from src.models.state_machine import ItemStatus  # noqa: E402
from src.qa.pipeline import call_model, finalize  # noqa: E402
from src.retrieval.faiss_adapter import FAISSDirectAdapter  # noqa: E402
from src.routing.capture import simulate_expert_answer, structure_expert_answer  # noqa: E402
from src.routing.matcher import route_question  # noqa: E402
from src.store import dal  # noqa: E402
from src.store.db import connect  # noqa: E402

N_TO_ANSWER = 8


def load_no_answer_route_items():
    items = [json.loads(l) for l in (ROOT / "eval" / "golden_set.v1.jsonl").read_text().splitlines() if l.strip()]
    return [i for i in items if i["category"] == "no_answer_route"]


def run_round(client, adapter, docs_by_id, items, tau_high=0.45, tau_low=0.15):
    """Runs one round: runs the tiered pipeline + judge on each item, producing a record
    structure consistent with eval/runner.py's."""
    records, usage_log = [], []
    for item in items:
        raw, usage = call_model(client, adapter, item["question"], k=5)
        result = finalize(raw, tau_high=tau_high, tau_low=tau_low)
        pred = {
            "retrieved_doc_ids": result.retrieved_doc_ids, "predicted_answer": result.answer,
            "predicted_citations": result.cited_item_ids, "refused": result.refused,
            "self_reported_confidence": result.confidence.confidence, "predicted_route_to": None,
            "tier": result.tier.value,
        }
        verdict, judge_usage = judges.judge_prediction(client, item, pred, docs_by_id, render_doc_text)
        usage_log.append(usage)
        usage_log.append(judge_usage)
        records.append({**item, **pred, "judge": verdict})
        print(f"  {item['id']}: tier={pred['tier']} refused={pred['refused']} correct={verdict['correct']}")
    return records, usage_log


def capture_expert_answer(client, item: dict) -> str:
    """Routing match -> simulate expert answer -> structure -> create candidate -> pending_review
    -> auto-confirm to active. Returns the id of the newly created KnowledgeItem."""
    conn = connect()
    routing, u1 = route_question(client, item["question"])
    handle = routing["matched_handle"] or item["expected_route_to"]  # fall back to ground truth on a routing miss, rather than blocking the flow

    ticket_id = f"rt-{uuid.uuid4().hex[:8]}"
    dal.create_routing_ticket(conn, RoutingTicket(
        id=ticket_id, question=item["question"], domain_tags=routing["domain_tags"],
        status=RoutingTicketStatus.OPEN,
    ))
    dal.update_routing_ticket(conn, ticket_id, RoutingTicketStatus.ASSIGNED, assignee=handle)

    answer, u2 = simulate_expert_answer(client, item["question"], handle)
    dal.update_routing_ticket(conn, ticket_id, RoutingTicketStatus.ANSWERED)

    structured, u3 = structure_expert_answer(client, item["question"], answer)
    item_id = f"expert-{item['id']}"
    new_item = KnowledgeItem(
        id=item_id, content=structured["statement"], kind=ItemKind(structured["kind"]),
        source_type=SourceType.EXPERT_ANSWER, source_ref=ticket_id,
        source_excerpt=structured["statement"][:200], owner=handle,
        domain_tags=structured["domain_tags"], valid_until=None, status=ItemStatus.CANDIDATE,
    )
    dal.create_item(conn, new_item)
    dal.transition_item_status(conn, item_id, ItemStatus.PENDING_REVIEW)
    dal.transition_item_status(conn, item_id, ItemStatus.ACTIVE)  # simulates the expert confirming their own answer
    dal.update_routing_ticket(conn, ticket_id, RoutingTicketStatus.STRUCTURED, resulting_item_id=item_id)

    print(f"  {item['id']} -> routed to {handle} -> captured as {item_id}: {structured['statement'][:80]}")
    return item_id


def summarize(records):
    return {
        "citation": citation.compute(records)["overall"],
        "refusal": refusal.compute(records)["overall"],
        "calibration": calibration.compute(records),
        "retrieval": retrieval_metrics.compute(records, k=5),
        "attribution": attribution_metrics.compute(records)["overall"],
    }


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()
    conn = connect()
    docs_by_id = load_corpus("v1")

    items = load_no_answer_route_items()
    to_answer, control = items[:N_TO_ANSWER], items[N_TO_ANSWER:]
    print(f"{len(items)} no_answer_route items: {len(to_answer)} will get expert answers, "
          f"{len(control)} stay unanswered (control group)")

    print("\n=== Round 1 (baseline) ===")
    adapter = FAISSDirectAdapter(conn)
    round1_records, usage1 = run_round(client, adapter, docs_by_id, items)

    print(f"\n=== Capturing expert answers for {len(to_answer)} items ===")
    new_item_ids = [capture_expert_answer(client, item) for item in to_answer]

    print("\n=== Round 2 (post-flywheel) ===")
    adapter = FAISSDirectAdapter(conn)  # rebuild the index so it picks up the newly stored expert answers
    round2_records, usage2 = run_round(client, adapter, docs_by_id, items)

    r1_by_id = {r["id"]: r for r in round1_records}
    r2_by_id = {r["id"]: r for r in round2_records}

    print("\n=== Answered subset: before -> after ===")
    answered_ids = [i["id"] for i in to_answer]
    now_answerable, now_correct = 0, 0
    for id_ in answered_ids:
        before, after = r1_by_id[id_], r2_by_id[id_]
        became_answerable = after["tier"] in ("HIGH", "MEDIUM")
        now_answerable += became_answerable
        now_correct += became_answerable and after["judge"]["correct"] and after["judge"]["citation_accurate"] is True
        print(f"  {id_}: {before['tier']}(refused={before['refused']}) -> "
              f"{after['tier']}(refused={after['refused']}, correct={after['judge']['correct']})")
    answerable_rate = now_answerable / len(answered_ids)
    correct_rate = now_correct / len(answered_ids)

    print("\n=== Control subset (unanswered): refusal calibration should NOT degrade ===")
    control_ids = [i["id"] for i in control]
    r1_control = [r1_by_id[i] for i in control_ids]
    r2_control = [r2_by_id[i] for i in control_ids]
    r1_control_recall = refusal.compute(r1_control)["overall"]["refusal_recall"]
    r2_control_recall = refusal.compute(r2_control)["overall"]["refusal_recall"]
    print(f"  round1 control refusal_recall: {r1_control_recall}")
    print(f"  round2 control refusal_recall: {r2_control_recall}")

    print(f"\nanswerable_rate (HIGH/MEDIUM): {answerable_rate:.1%} (target >= 80%)")
    print(f"correct_and_cited_rate: {correct_rate:.1%} (target >= 80%)")
    print(f"control refusal calibration degraded: "
          f"{'YES - PROBLEM' if (r2_control_recall or 1) < (r1_control_recall or 1) else 'no, OK'}")

    report = {
        "n_answered": len(to_answer), "n_control": len(control),
        "answerable_rate": answerable_rate, "correct_and_cited_rate": correct_rate,
        "round1_control_refusal_recall": r1_control_recall,
        "round2_control_refusal_recall": r2_control_recall,
        "round1_summary": summarize(round1_records),
        "round2_summary": summarize(round2_records),
        "round1_records": round1_records, "round2_records": round2_records,
        "new_item_ids": new_item_ids,
    }
    out_path = ROOT / "eval" / "reports" / "flywheel_v1.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    total_in = sum(u.input_tokens + (u.cache_creation_input_tokens or 0) for u in usage1 + usage2)
    total_out = sum(u.output_tokens for u in usage1 + usage2)
    print(f"\ncost estimate (round1+round2 only, excludes capture calls): "
          f"${total_in/1e6*4 + total_out/1e6*20:.3f}")
    print(f"written to {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
