"""Phase 1.3 — the eval report page (Streamlit).

Reads eval/reports/*.json and renders metric cards + calibration curve + attribution breakdown +
badcase list. It never recomputes any metric — every number comes from what runner.py already
computed and wrote into the JSON; this file only displays it, so "the number in the report" and
"the number shown here" are always the same one.

Run it:
  streamlit run app/eval_report.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "eval" / "reports"

st.set_page_config(page_title="Evergreen Eval Report", layout="wide")


def load_report(path: Path) -> dict:
    return json.loads(path.read_text())


report_files = sorted(REPORTS_DIR.glob("*.json")) if REPORTS_DIR.exists() else []
if not report_files:
    st.error(f"No reports found in {REPORTS_DIR}. Run `python -m eval.runner` first.")
    st.stop()

st.sidebar.title("Evergreen Eval")
selected = st.sidebar.selectbox("Report", report_files, format_func=lambda p: p.name)
report = load_report(selected)

st.title(f"{report['pipeline']} · {report['version']}")
st.caption(
    f"answer_model={report['answer_model']}  judge_model={report['judge_model']}  "
    f"k={report['k']}  n_items={report['n_items']}  generated_at={report['generated_at']}"
)
st.caption(
    f"cost estimate: answer=USD {report['cost_estimate_usd']['answer_calls']:.3f}  "
    f"judge=USD {report['cost_estimate_usd']['judge_calls']:.3f}  "
    f"total=USD {report['cost_estimate_usd']['total']:.3f}"
)

m = report["metrics"]
records = report["records"]

# ── metric cards (overall) ──────────────────────────────────────────────
st.header("Overall")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Citation accuracy", f"{m['citation']['overall']['citation_accuracy']:.0%}"
          if m['citation']['overall']['citation_accuracy'] is not None else "—")
c2.metric("Refusal recall", f"{m['refusal']['overall']['refusal_recall']:.0%}"
          if m['refusal']['overall']['refusal_recall'] is not None else "—")
c3.metric("Over-refusal rate", f"{m['refusal']['overall']['over_refusal_rate']:.0%}"
          if m['refusal']['overall']['over_refusal_rate'] is not None else "—")
c4.metric("ECE (lower=better)", f"{m['calibration']['ece']:.3f}"
          if m['calibration']['ece'] is not None else "—")
c5.metric(f"Recall@{m['retrieval']['k']} / MRR",
          f"{m['retrieval']['recall_at_k']:.0%} / {m['retrieval']['mrr']:.2f}"
          if m['retrieval']['recall_at_k'] is not None else "—")

# ── per-category breakdown table (DEV_SPEC repeatedly stresses: look at categories, not just overall) ──────
st.header("Breakdown by category")
categories = [c for c in m["citation"] if c != "overall"]
rows = []
for cat in categories:
    n_total = m["attribution"][cat]["n_total"]
    n_wrong = m["attribution"][cat]["n_wrong"]
    rows.append({
        "category": cat,
        "n": n_total,
        "accuracy": round(1 - n_wrong / n_total, 2) if n_total else None,
        "citation_accuracy": m["citation"][cat]["citation_accuracy"],
        "refusal_recall": m["refusal"][cat]["refusal_recall"],
        "over_refusal_rate": m["refusal"][cat]["over_refusal_rate"],
        "top_error": max(m["attribution"][cat]["by_label"], key=m["attribution"][cat]["by_label"].get)
                     if n_wrong else "-",
    })
st.dataframe(pd.DataFrame(rows).set_index("category"), width="stretch")

# ── calibration curve ─────────────────────────────────────────────────────
st.header("Calibration curve")
diagram = m["calibration"]["reliability_diagram"]
diag_df = pd.DataFrame([
    {"bin_center": (b["bin_lower"] + b["bin_upper"]) / 2,
     "avg_confidence": b["avg_confidence"], "empirical_accuracy": b["empirical_accuracy"],
     "count": b["count"]}
    for b in diagram if b["count"] > 0
])
if not diag_df.empty:
    chart_df = diag_df.set_index("bin_center")[["avg_confidence", "empirical_accuracy"]]
    st.line_chart(chart_df)
    st.caption("Perfect calibration = the two lines overlap. Gap = model is over/under-confident "
               f"(n={m['calibration']['n_calibration_samples']} answered, non-refused items).")
    st.dataframe(diag_df, width="stretch")
else:
    st.info("No calibration samples (all items refused).")

# ── error attribution breakdown ─────────────────────────────────────────────────
st.header("Error attribution")
attr_rows = []
for cat, data in m["attribution"].items():
    if cat == "overall":
        continue
    for label, count in data["by_label"].items():
        if count:
            attr_rows.append({"category": cat, "label": label, "count": count})
if attr_rows:
    attr_df = pd.DataFrame(attr_rows)
    pivot = attr_df.pivot_table(index="category", columns="label", values="count", fill_value=0)
    st.bar_chart(pivot)
else:
    st.success("No errors attributed — every prediction was judged correct.")

# ── badcase list ─────────────────────────────────────────────────
st.header(f"Badcases ({sum(1 for r in records if not r['judge']['correct'])} / {len(records)})")
for r in records:
    if r["judge"]["correct"]:
        continue
    with st.expander(f"{r['id']} [{r['category']}] — {r['judge']['attribution']} — {r['question'][:80]}"):
        st.write("**Question:**", r["question"])
        st.write("**Ground truth:**", r.get("reference_answer") or r["notes"])
        st.write("**Refused:**", r["refused"])
        st.write("**Predicted answer:**", r["predicted_answer"] or "(refused)")
        st.write("**Predicted citations:**", r["predicted_citations"])
        st.write("**Retrieved docs:**", r["retrieved_doc_ids"])
        st.write("**Judge rationale:**", r["judge"]["rationale"])
