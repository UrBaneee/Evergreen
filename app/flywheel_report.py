"""Phase 6.3 — the expert routing flywheel: round1 (baseline) vs round2 (post-capture)
comparison report (Streamlit).

Kept as a separate page from app/eval_report.py, because eval/reports/flywheel_v1.json's
structure is completely different from a standard eval report (report['pipeline']/['metrics']/...)
— it's two rounds of records plus a set of flywheel-specific metrics. Forcing it into that page's
selectbox would just error out on missing fields.

Run it:
  streamlit run app/flywheel_report.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "eval" / "reports" / "flywheel_v1.json"

st.set_page_config(page_title="Evergreen Flywheel Report", layout="wide")

if not REPORT_PATH.exists():
    st.error(f"{REPORT_PATH} not found. Run `python scripts/run_flywheel.py` first.")
    st.stop()

report = json.loads(REPORT_PATH.read_text())

st.title("Phase 6 · Expert Routing Flywheel — round1 (baseline) vs round2 (post-capture)")
st.caption(
    f"{report['n_answered']} items routed to an expert and captured into the KB · "
    f"{report['n_control']} items left unanswered as a control group"
)

r1_by_id = {r["id"]: r for r in report["round1_records"]}
r2_by_id = {r["id"]: r for r in report["round2_records"]}
answered_ids = [r["id"] for r in report["round1_records"][:report["n_answered"]]]
control_ids = [r["id"] for r in report["round1_records"][report["n_answered"]:]]

# ── acceptance-criteria metric cards ───────────────────────────────────────────────────
st.header("DEV_SPEC acceptance criteria")
c1, c2, c3 = st.columns(3)
c1.metric("Answerable rate (HIGH/MEDIUM)", f"{report['answerable_rate']:.0%}", help="target >= 80%")
c2.metric("Correct & cited rate", f"{report['correct_and_cited_rate']:.0%}", help="target >= 80%")
degraded = (report["round2_control_refusal_recall"] or 1) < (report["round1_control_refusal_recall"] or 1)
c3.metric(
    "Control refusal calibration",
    f"{report['round1_control_refusal_recall']:.0%} → {report['round2_control_refusal_recall']:.0%}",
    delta="degraded" if degraded else "unchanged", delta_color="inverse" if degraded else "off",
    help="unanswered control-group items must keep refusing at the same rate — the flywheel "
         "should not become generally more willing to answer",
)
if report.get("_rejudge_note"):
    st.caption(f"⚠ {report['_rejudge_note']}")

# ── answered items: per-item before -> after ─────────────────────────────
st.header(f"Answered subset ({len(answered_ids)} items) — before → after")
rows = []
for id_ in answered_ids:
    before, after = r1_by_id[id_], r2_by_id[id_]
    rows.append({
        "id": id_, "question": before["question"][:70],
        "before_tier": before["tier"], "before_refused": before["refused"],
        "after_tier": after["tier"], "after_refused": after["refused"],
        "after_correct": after["judge"]["correct"], "after_citation_accurate": after["judge"]["citation_accurate"],
    })
df = pd.DataFrame(rows).set_index("id")
st.dataframe(df, width="stretch")

tier_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
chart_df = pd.DataFrame({
    "round1 (baseline)": [tier_order[r1_by_id[i]["tier"]] for i in answered_ids],
    "round2 (post-capture)": [tier_order[r2_by_id[i]["tier"]] for i in answered_ids],
}, index=answered_ids)
st.bar_chart(chart_df, stack=False)
st.caption("Bars: 0=LOW (refused), 1=MEDIUM, 2=HIGH. Every answered item should jump from LOW to HIGH/MEDIUM.")

# ── control group: unanswered items, refusal calibration must not degrade ─────────────────────────
st.header(f"Control subset ({len(control_ids)} items, unanswered) — refusal should be unchanged")
rows = []
for id_ in control_ids:
    before, after = r1_by_id[id_], r2_by_id[id_]
    rows.append({"id": id_, "question": before["question"][:70],
                  "round1_refused": before["refused"], "round2_refused": after["refused"]})
st.dataframe(pd.DataFrame(rows).set_index("id"), width="stretch")

# ── captured-answer detail ─────────────────────────────────────────────────────
st.header("Captured expert answers")
for id_ in answered_ids:
    after = r2_by_id[id_]
    with st.expander(f"{id_} — {after['question'][:80]}"):
        st.write("**Question:**", after["question"])
        st.write("**Round 2 answer:**", after["predicted_answer"])
        st.write("**Cited:**", after["predicted_citations"])
        st.write("**Judge rationale:**", after["judge"]["rationale"])
