"""Phase 3.4 — the tiered Q&A Streamlit demo page.

The τ thresholds default to reading scripts/calibrate_thresholds.py's calibrated result (the
hand_set portion of eval/reports/tiered_v1_calibrated.json); if calibration hasn't been run yet,
falls back to src/qa/pipeline's hardcoded defaults.

Run it:
  streamlit run app/qa_page.py
"""

import json
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

import anthropic  # noqa: E402

from src.qa.confidence import HAND_SET_WEIGHTS, Tier  # noqa: E402
from src.qa.pipeline import answer_question  # noqa: E402
from src.retrieval.faiss_adapter import FAISSDirectAdapter  # noqa: E402
from src.store.db import connect  # noqa: E402

st.set_page_config(page_title="Evergreen QA", layout="wide")


@st.cache_resource
def load_adapter():
    return FAISSDirectAdapter(connect())


@st.cache_resource
def load_client():
    return anthropic.Anthropic()


def load_calibrated_thresholds():
    path = ROOT / "eval" / "reports" / "tiered_v1_calibrated.json"
    if not path.exists():
        return 0.6, 0.35  # src/qa/pipeline.py's hardcoded defaults
    cal = json.loads(path.read_text())
    return cal["hand_set"]["tau_high"], cal["hand_set"]["tau_low"]


TIER_COLOR = {Tier.HIGH: "🟢", Tier.MEDIUM: "🟡", Tier.LOW: "🔴"}
TIER_LABEL = {Tier.HIGH: "HIGH confidence", Tier.MEDIUM: "MEDIUM confidence — verify before relying on this",
              Tier.LOW: "LOW confidence — refused"}

st.title("Evergreen · Tiered Q&A Demo")
tau_high, tau_low = load_calibrated_thresholds()
st.caption(f"τ_high={tau_high}, τ_low={tau_low} "
           f"({'calibrated' if (ROOT / 'eval' / 'reports' / 'tiered_v1_calibrated.json').exists() else 'default, not yet calibrated'})")

question = st.text_input("Ask a question about Ternwave's internal processes:",
                          placeholder="e.g. What's the current Query API rate limit?")

if st.button("Ask", type="primary") and question:
    adapter = load_adapter()
    client = load_client()
    with st.spinner("Retrieving and answering..."):
        result, usage = answer_question(client, adapter, question, weights=HAND_SET_WEIGHTS,
                                          tau_high=tau_high, tau_low=tau_low)

    st.markdown(f"### {TIER_COLOR[result.tier]} {TIER_LABEL[result.tier]}")

    if result.refused:
        st.warning(
            "This question can't be answered confidently from what's in the knowledge base right "
            "now. It's being routed to a subject-matter expert based on domain — the actual "
            "routing/expert-capture flow is Phase 6, not built yet, so this is a placeholder."
        )
    else:
        st.write(result.answer)

    with st.expander(f"Confidence breakdown ({result.confidence.confidence:.2f})"):
        st.json({
            "retrieval_score": round(result.confidence.retrieval_score, 3),
            "citation_support_score": round(result.confidence.citation_support_score, 3),
            "status_penalty": result.confidence.status_penalty,
            "llm_self_assessment": round(result.confidence.llm_self_assessment, 3),
        })

    if result.cited_item_ids:
        st.markdown("#### Citations")
        for item_id in result.cited_item_ids:
            item = next((r for r in adapter.retrieve_with_metadata(question, k=10)
                         if r.item_id == item_id), None)
            with st.expander(f"{item_id}" + (f" · status={item.status}" if item else "")):
                if item:
                    st.text(item.content)

    st.caption(f"retrieved: {result.retrieved_doc_ids}")
