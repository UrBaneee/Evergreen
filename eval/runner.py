"""Phase 1.3 — the regression runner: golden set → pipeline → JSON report.

Record structure (the complete record for each item after running pipeline + judge; every
eval/metrics/* module consumes this):
{
  # from the golden set (see scripts/build_golden_set.py)
  "id", "category", "question", "expected_tier", "expected_citations",
  "expected_route_to", "reference_answer", "notes",
  # from the pipeline (see eval/pipelines/*.py)
  "retrieved_doc_ids", "predicted_answer", "predicted_citations",
  "refused", "self_reported_confidence", "predicted_route_to",
  # from the judge (see eval/judges.py)
  "judge": {"correct", "citation_accurate", "attribution", "rationale"},
}

Usage:
  python -m eval.runner --pipeline naive --version v1
  python -m eval.runner --pipeline tiered --version v1            # Phase 3, requires scripts/load_phase0_corpus.py to have been run first
  python -m eval.runner --pipeline naive --version v1 --limit 5   # smoke test
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from eval import attribution as attribution_metrics
from eval import judges
from eval.corpus import load_corpus
from eval.metrics import calibration, citation, refusal
from eval.metrics import retrieval as retrieval_metrics

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "eval" / "reports"

PIPELINE_ANSWER_MODELS = {
    "naive": __import__("eval.pipelines.naive", fromlist=["ANSWER_MODEL"]).ANSWER_MODEL,
    "tiered": __import__("eval.pipelines.tiered", fromlist=["ANSWER_MODEL"]).ANSWER_MODEL,
}


def load_golden_set(version: str) -> list[dict]:
    path = ROOT / "eval" / f"golden_set.{version}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_pipeline(client, pipeline_name, docs_by_id, items, k):
    if pipeline_name == "naive":
        from eval.pipelines.naive import TfidfRetriever, run_item
        retriever = TfidfRetriever(docs_by_id)
        predictions, usage_log = [], []
        for i, item in enumerate(items, 1):
            pred, usage = run_item(client, retriever, docs_by_id, item, k=k)
            predictions.append(pred)
            usage_log.append(usage)
            print(f"  [{i}/{len(items)}] {item['id']} answered (refused={pred['refused']})")
        return predictions, usage_log
    if pipeline_name == "tiered":
        from eval.pipelines.tiered import build_adapter, run_item
        adapter = build_adapter()  # SQLite + FAISSDirectAdapter, data loaded by scripts/load_phase0_corpus.py
        predictions, usage_log = [], []
        for i, item in enumerate(items, 1):
            pred, usage = run_item(client, adapter, item)
            predictions.append(pred)
            usage_log.append(usage)
            print(f"  [{i}/{len(items)}] {item['id']} answered "
                  f"(tier={pred['tier']}, refused={pred['refused']})")
        return predictions, usage_log
    raise ValueError(f"unknown pipeline: {pipeline_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default="naive", choices=["naive", "tiered"])
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--k", type=int, default=5, help="retrieval top-k")
    ap.add_argument("--limit", type=int, help="only run the first N golden-set items (smoke test)")
    ap.add_argument("--out", help="override output report path")
    args = ap.parse_args()

    answer_model = PIPELINE_ANSWER_MODELS[args.pipeline]
    if answer_model == judges.JUDGE_MODEL:
        raise SystemExit(
            f"refusing to run: pipeline answer model ({answer_model}) == judge model "
            f"({judges.JUDGE_MODEL}). This defeats the anti-self-preference design in "
            f"DEV_SPEC Phase 1.4 — pick a different judge model or a different pipeline."
        )

    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()

    items = load_golden_set(args.version)
    if args.limit:
        items = items[: args.limit]
    docs_by_id = load_corpus(args.version)

    print(f"running pipeline={args.pipeline} version={args.version} n_items={len(items)} k={args.k}")
    print(f"answer_model={answer_model}  judge_model={judges.JUDGE_MODEL}")

    predictions, answer_usage = run_pipeline(client, args.pipeline, docs_by_id, items, args.k)

    from eval.corpus import render_doc_text
    records, judge_usage = [], []
    for i, (item, pred) in enumerate(zip(items, predictions), 1):
        verdict, usage = judges.judge_prediction(client, item, pred, docs_by_id, render_doc_text)
        judge_usage.append(usage)
        records.append({**item, **pred, "judge": verdict})
        print(f"  [{i}/{len(items)}] {item['id']} judged (correct={verdict['correct']}, "
              f"attribution={verdict['attribution']})")

    metrics = {
        "citation": citation.compute(records),
        "refusal": refusal.compute(records),
        "calibration": calibration.compute(records),
        "retrieval": retrieval_metrics.compute(records, k=args.k),
        "attribution": attribution_metrics.compute(records),
    }

    def total_cost(usages, in_rate, out_rate):
        tin = sum(u.input_tokens + (u.cache_creation_input_tokens or 0) for u in usages)
        tout = sum(u.output_tokens for u in usages)
        return tin, tout, tin / 1e6 * in_rate + tout / 1e6 * out_rate

    a_in, a_out, a_cost = total_cost(answer_usage, 2.0, 10.0)     # Sonnet 5 intro pricing
    j_in, j_out, j_cost = total_cost(judge_usage, 5.0, 25.0)      # Opus 4.8

    report = {
        "pipeline": args.pipeline,
        "version": args.version,
        "answer_model": answer_model,
        "judge_model": judges.JUDGE_MODEL,
        "k": args.k,
        "n_items": len(items),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metrics": metrics,
        "cost_estimate_usd": {"answer_calls": round(a_cost, 3), "judge_calls": round(j_cost, 3),
                               "total": round(a_cost + j_cost, 3)},
        "records": records,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else REPORTS_DIR / f"{args.pipeline}_{args.version}.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print(f"\nreport written to {out_path.relative_to(ROOT)}")
    print(f"cost: answer=${a_cost:.3f} judge=${j_cost:.3f} total=${a_cost+j_cost:.3f}")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
