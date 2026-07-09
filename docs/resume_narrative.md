# Résumé narrative — three-project framing

Target roles: AI/LLM Evaluation, Model Quality, GenAI Data Science, Forward-Deployed Engineer.
The pitch across all three projects is the same underlying skill (build the eval before you trust
the system), applied to three different layers of the stack. Evergreen's paragraph below is fully
grounded in what's actually implemented and measured in this repo; the RAG-MCP-Server and MAEDA
paragraphs are framing only — fill in their own concrete metrics/specifics from those repos before
using this on an actual résumé or in an interview.

---

**Evergreen — knowledge quality & lifecycle** (this repo). Built an enterprise knowledge-lifecycle
system where answering questions is the consumption layer, not the point — the actual system
manages capture, confirmation, tiered-confidence retrieval, conflict detection, staleness
maintenance, and an expert-routing flywheel that turns previously-unanswerable questions into
cited, correct answers. Eval was treated as a first-class deliverable from day zero: a golden set
with five distinct trap categories (fresh-answerable, stale, conflicting, no-answer, out-of-domain),
an LLM-as-judge harness with a hard anti-self-preference constraint (judge model always differs
from the model being graded) plus a human-reviewed judge-validation pass, and an explicit
(non-black-box) linear confidence formula so miscalibration could be attributed to a specific
sub-signal rather than shrugged off. Result: expected calibration error dropped ~65% relative
(0.381 → 0.132) once lifecycle infrastructure gave the confidence formula real status signals to
act on — and the flywheel mechanism was validated against a control group specifically to rule out
the confound of the system just becoming more answer-happy (100% answerable/correct-and-cited on
the treated set, 0pp change in refusal calibration on the untouched control set).

**RAG-MCP-Server — retrieval infrastructure**. Hybrid retrieval server exposed via MCP, built to be
reusable across projects rather than bolted to one chatbot — Evergreen consumes it through a
`retrieval_adapter` Protocol specifically so the retrieval backend (FAISS-direct vs. MCP-backed)
can be swapped without touching downstream QA/eval code. *(Fill in: specific hybrid-retrieval
technique, latency/recall numbers, what makes the MCP interface itself non-trivial.)*

**MAEDA — multi-agent orchestration**. LangGraph-based multi-agent system, a deliberate contrast to
Evergreen's single, narrowly-scoped agent (Evergreen's maintenance agent is the only node judged to
have genuine multi-step autonomous decision-making; everything else is a structured LLM call by
design). *(Fill in: what MAEDA's agents actually coordinate on, and what orchestration problem it
solves that a single-agent design couldn't.)*
