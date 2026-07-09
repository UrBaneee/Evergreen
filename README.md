# Evergreen — Enterprise Knowledge Lifecycle System

Evergreen is not another RAG chatbot demo. It's a system for managing the **lifecycle of
institutional knowledge**: capture → confirm into a store → tiered-confidence Q&A → conflict
detection → expiry/staleness maintenance → expert-routing flywheel. Answering questions is just
the consumption layer; the actual bet is that knowledge-system accuracy is bottlenecked less by
retrieval or generation quality, and more by whether the system honestly knows **whether a given
fact still holds** at query time.

Full design rationale, phase breakdown, and acceptance criteria: [DEV_SPEC.md](DEV_SPEC.md).
Ready-to-run demo walkthrough: [DEMO_SCRIPT.md](DEMO_SCRIPT.md).
Résumé framing across this and two other portfolio projects: [docs/resume_narrative.md](docs/resume_narrative.md).

## Architecture

![architecture](docs/architecture.svg)

Six modules, all evaluated by one cross-cutting eval harness:

| # | Module | What it does | Code |
|---|---|---|---|
| ① | Knowledge Capture | Structured LLM extraction from Slack threads → candidate knowledge items | `src/extraction/` |
| ② | Review Queue | Human confirm / edit / reject before anything goes live | `app/review_queue.py` |
| ③ | Storage + Retrieval | SQLite state machine + FAISS (swappable via `retrieval_adapter` Protocol) | `src/store/`, `src/retrieval/` |
| ④ | Tiered Q&A | HIGH/MEDIUM/LOW confidence, explicit linear formula (not an opaque LLM self-score) | `src/qa/`, `app/qa_page.py` |
| ⑤ | Expert Routing Flywheel | Refused questions route to the right domain expert, answers get captured back into the KB | `src/routing/` |
| ⑥ | Lifecycle Maintenance | Deterministic conflict detection + an autonomous maintenance agent (Claude Agent SDK) that flags stale/disputed items | `src/lifecycle/` |

**Framework division of labor** (the deliberate part): the Claude Agent SDK is used in exactly one
place — the maintenance agent, the only node with genuine multi-step autonomous decisions
(how large a batch to patrol, what to prioritize between staleness/conflict-backlog/low-usage).
Extraction and conflict classification are structured LLM calls with a JSON schema, not agents —
wrapping a deterministic single-step transform in an agent loop would only add debugging cost, not
agentic value. Knowing where *not* to reach for an agent is treated as seriously as building one.

**Anti-self-preference in eval**: the judge model (`claude-opus-4-8`) is always different from the
model producing the answer being graded (`claude-sonnet-5`), enforced by a hard assertion in
`eval/runner.py`, plus a human-reviewed judge-validation pass (`eval/judge_validation.md`) rather
than trusting the judge blind.

## Key results (full regression: `app/regression_report.py`)

| Stage | ECE ↓ | stale_trap accuracy | conflict_trap accuracy |
|---|---|---|---|
| baseline (naive TF-IDF retrieval) | 0.381 | 0% (0/9) | 14.3% (1/7) |
| +tiered confidence (Phase 3) | 0.280 | 11.1% (1/9) | 0% (0/7) |
| +lifecycle: conflict detection + maintenance agent (Phase 5) | **0.132** | 22.2% (2/9) | 28.6% (2/7) |

ECE dropped ~65% relative from baseline to the lifecycle stage — but only *after* Phase 5 actually
populated real `disputed`/`stale` item statuses. The tiered-confidence infrastructure alone
(Phase 3) wasn't sufficient; the hard status-aware confidence cap needed something downstream
actually setting those statuses to have any effect. `stale_trap`/`conflict_trap` accuracy is
reported un-rounded on purpose — it is not yet near 100%, and that gap is left visible rather than
hidden, because measuring the gap honestly is the point of the project.

**Phase 6 flywheel** (`app/flywheel_report.py`): 8 previously-unanswerable golden-set questions
were routed to the matching domain expert, captured, and structured into the KB. Result: **100%
answerable rate, 100% correct+cited rate** post-capture, while a 6-item unanswered control group's
refusal calibration stayed exactly unchanged (83.3% → 83.3%) — confirming the improvement came from
genuinely added knowledge, not from the system becoming generally more willing to answer.

Routing accuracy (expert-matching by inferred domain tags against a known vocabulary):
**92.9%** (13/14), against a ≥90% acceptance bar.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in ANTHROPIC_API_KEY
```

Regenerating the aggregated regression report (pure aggregation of already-computed eval reports,
no new API calls):

```bash
python scripts/build_regression_report.py
```

Streamlit pages (see `.claude/launch.json` for the full list / ports):

```bash
streamlit run app/qa_page.py            # ask a question, see tiered confidence + citations
streamlit run app/review_queue.py       # confirm/edit/reject extracted candidate knowledge
streamlit run app/eval_report.py        # per-report metric cards, calibration curve, badcases
streamlit run app/flywheel_report.py    # Phase 6 before/after comparison
streamlit run app/regression_report.py  # Phase 7 full regression across all phases
```

Tests (no API calls, all mocked/deterministic):

```bash
pytest tests/
```

Re-running a full eval pass costs real Anthropic API spend (judge model is Opus, answer model is
Sonnet) — see each script's docstring for the specific command and an approximate cost estimate
before running.

## Repo structure

```
evergreen/
├── DEV_SPEC.md          # design spec, phase breakdown, acceptance criteria
├── DEMO_SCRIPT.md        # 15-minute walkthrough script
├── docs/architecture.svg
├── data/                 # company profile, seeded corpus, golden set inputs
├── eval/                 # golden set, metrics, judges, attribution, runner — first-class citizen
├── src/
│   ├── models/            # KnowledgeItem entity + state machine
│   ├── store/              # SQLite DAL
│   ├── retrieval/          # retrieval_adapter Protocol + FAISSDirectAdapter / MCPAdapter stub
│   ├── extraction/         # structured extraction from Slack threads
│   ├── qa/                 # tiered confidence Q&A pipeline
│   ├── lifecycle/          # conflict detection + maintenance agent
│   └── routing/            # expert routing + answer capture (flywheel)
├── app/                   # Streamlit: Q&A / review queue / eval reports / flywheel / regression
├── scripts/               # one-shot runners for each eval/pipeline stage
└── tests/
```

## Known limitations

These are left visible rather than smoothed over, in keeping with the project's actual premise —
honestly reporting where a knowledge system stands is the point, not a footnote:

- **Small golden set.** 55 items split across five categories (as few as 7 in some categories) —
  a single item flipping can move a category's accuracy by double digits (see `+tiered
  confidence`'s conflict_trap dipping below baseline in the regression report, a small-sample
  artifact, not a regression in the underlying mechanism). A production eval set would need to be
  much larger before its per-category numbers are load-bearing.
- **Expiry-detection coverage is incomplete.** The maintenance agent mostly relies on textual cues
  (dates, version numbers) in content to infer staleness, because `valid_until` isn't populated for
  the bulk-loaded Phase 2 corpus. Statements with no textual staleness marker (e.g. a Slack thread
  stating a policy conversationally, no timestamp) are invisible to it. The real fix is assigning
  `valid_until` by knowledge type at ingestion time (Phase 4 does this for newly-extracted items),
  not asking an agent to infer staleness from prose alone.
- **Conflict resolution only caps confidence, it doesn't resolve anything.** Once a disputed pair is
  flagged, a human still has to act on the ReviewTask — the system has no mechanism to adjudicate
  which of two internal claims is authoritative, by design (it shouldn't have that authority).
- **LLM-as-judge, not a ground truth oracle.** Mitigated with anti-self-preference (different
  judge/answer models) and two rounds of human validation that caught two real judge-prompt gaps —
  but it's still a model judging a model, and any serious deployment needs a larger, ongoing human
  calibration loop, not a one-time validation pass.
- **Synthetic corpus, not real company data.** The realism of seeded defects (stale facts,
  contradictions) was manually spot-checked, but a synthetic corpus is inherently "cleaner" than
  real historical Slack — real deployments will have messier, more ambiguous cases than this
  demo's.
- **No hybrid retrieval, no real MCP integration.** `FAISSDirectAdapter` is local dense-vector-only
  retrieval; `MCPAdapter` is a placeholder (see `src/retrieval/mcp_adapter.py`) behind the same
  Protocol, never wired up to a real RAG-MCP-Server in this project.
- **No real Slack/IM integration, no auth, no multi-tenancy** — explicit Non-Goals in
  [DEV_SPEC.md](DEV_SPEC.md), deliberately cut to keep scope on eval depth rather than
  infrastructure breadth.

## Where this fits in a broader project matrix

Three portfolio projects, deliberately differentiated in what each one is meant to demonstrate:

- **RAG-MCP-Server** — retrieval infrastructure (hybrid search, MCP server), reused as Evergreen's
  retrieval layer via the `retrieval_adapter` Protocol.
- **MAEDA** — multi-agent orchestration (LangGraph), a different framework and a different kind of
  agentic complexity than Evergreen's single deliberately-scoped agent.
- **Evergreen** (this repo) — knowledge quality and lifecycle: calibration, error attribution,
  refusal calibration, conflict/staleness handling. This is the one built for roles centered on
  eval, model quality, and applied GenAI data science — the eval harness is treated as a
  first-class deliverable, not an afterthought bolted onto a chatbot demo.
