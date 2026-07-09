# Evergreen — Enterprise Knowledge Lifecycle System DEV_SPEC

> Version: v0.2 (2026-07-07)
> Positioning: not an enterprise Q&A chatbot, but a knowledge lifecycle management system —
> capture, confirmation, citation, conflict detection, retirement; Q&A is just the consumption layer.
> Core pain points: veteran employees don't want to write docs (cold start), the knowledge base goes
> stale (freshness), answers aren't trustworthy (precision).

---

## 0. Overall Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │         Eval Harness (cross-cutting, first-class citizen)  │
                    │  golden set regression · citation accuracy · refusal calibration │
                    │  confidence calibration curve · error attribution classification  │
                    └──────────────┬──────────────────────────────┘
                                   │ evaluates every stage
   ┌───────────┐   ┌───────────┐   ▼            ┌────────────────┐
   │ ① Knowledge│──▶│ ② Confirm  │──▶ ③ Storage ──▶│ ④ Tiered Q&A     │
   │  Capture   │   │  into Store│   SQLite+FAISS │  high/med/low   │
   │ Slack JSON │   │ Review Queue│  ▲            │  confidence     │
   └───────────┘   └─────▲─────┘   │            └───────┬────────┘
                         │         │                    │ low confidence -> refuse
                   ┌─────┴─────┐   │            ┌───────▼────────┐
                   │⑥ Lifecycle│───┘            │⑤ Expert Routing │
                   │ conflict/  │◀───────────────│  Flywheel       │
                   │ expiry/    │                │  answer capture │
                   │ retirement │                │  → into store   │
                   │ agent      │                └────────────────┘
                   └───────────┘
```

**Tech stack**: Python · Claude API + Claude Agent SDK (only for nodes that genuinely need
autonomous decision-making) · MCP (retrieval layer reuses RAG-MCP-Server, swappable via an
adapter) · FAISS + hybrid retrieval · SQLite · APScheduler · LLM-as-judge · Streamlit

**Framework division of labor** (differentiation from the personal-project matrix):
- **maintenance agent** (autonomously decides patrol batch, priority, when to escalate to a
  ReviewTask) → **Claude Agent SDK** — the only node with real multi-step decision space
- **extraction judgment** (single input → structured output) and **conflict three-way
  classification** (retrieve near-neighbors → judge → write ConflictCase) → **a structured LLM
  call** (with a JSON schema), no agent wrapper
- Retrieval → **RAG-MCP-Server** (accessed via `retrieval_adapter`, swappable between MCP / FAISS
  direct)
- MAEDA (LangGraph) is out of scope for this project

**Why the Agent SDK is used in exactly one place**: extraction and conflict classification are
both highly deterministic single/two-step flows — wrapping them in an agent would only add
uncertainty and debugging cost without any agentic value; maintenance genuinely needs to
autonomously prioritize between "staleness vs. low usage vs. conflict backlog" and decide this
patrol's scope — that's where the agent narrative actually holds up. This tradeoff itself is
interview material — "knowing where *not* to use an agent" matters as much as "having used one."

---

## 1. State Definitions

### 1.1 KnowledgeItem (core entity)

```
KnowledgeItem {
  id:            str (uuid)
  content:       str            # the knowledge body (a QA pair or a business rule)
  kind:          enum { qa_pair, business_rule }
  source:        { type: enum {slack, wiki, ticket, expert_answer},
                   ref: str,           # link or ID of the original message/document
                   excerpt: str }      # source snippet (shown alongside the citation)
  owner:         str            # the source person / owner
  domain_tags:   list[str]
  valid_until:   date | null    # expiry date; null = valid indefinitely
  status:        enum (see 1.2)
  usage:         { retrieved_count: int, cited_count: int,
                   last_cited_at: datetime | null }
  created_at / updated_at / status_changed_at
  embedding_id:  str            # FAISS vector ID (SQLite only stores the pointer)
}
```

Storage: SQLite holds all metadata; FAISS holds the vectors (via retrieval_adapter, which can
default to RAG-MCP-Server or FAISS direct); `embedding_id` links the two.

### 1.2 KnowledgeItem State Machine

```
candidate ──pushed to source person──▶ pending_review ──confirm/edit──▶ active
                              │
                              └──reject──▶ rejected (terminal, kept for audit)

active ──conflict detection hit──▶ disputed ──owner adjudicates──▶ active (kept)
                                    └──────────▶ deprecated (superseded)
active ──expiry/low-usage trigger──▶ stale ──owner renews──▶ active (valid_until updated)
                                  └──timeout/confirmed retirement──▶ deprecated (terminal, kept for audit)
```

| Status | Eligible for retrieval | Citation semantics |
|---|---|---|
| candidate | No | Produced by extraction, not yet pushed, not citable |
| pending_review | No | Pushed to source person, awaiting confirmation, not citable |
| active | Yes | Normally citable, tier computed normally by §1.4's confidence formula |
| disputed | Yes | Citable, but **tier is hard-capped at MEDIUM** (even if the confidence formula computes HIGH, it's downgraded to MEDIUM) + a conflict warning is shown |
| stale | Yes | Citable, same MEDIUM cap as above + a staleness warning is shown |
| rejected | No | Rejected by the source person, not citable |
| deprecated | No | Retired; keeps an audit trail and a "superseded by X" pointer, not citable |

**Hard constraints** (the single source of truth, asserted directly in unit tests):
1. Knowledge in any status other than active/disputed/stale must never appear in any answer's
   citations — enforced by the retrieval layer's `allowed_statuses={active, disputed, stale}` filter.
2. Even when disputed/stale knowledge is cited, the tier must be explicitly capped at MEDIUM —
   enforced by an independent rule in the Q&A pipeline (not dependent on the confidence formula's
   computed value, avoiding a conflict between the formula and the status semantics).
3. `valid_until < today` is a real-time fallback rule at answer time: even if the database status
   is still active, the QA pipeline must treat it with stale semantics and cap at MEDIUM; the
   maintenance agent is responsible for later formally transitioning the status to stale — this
   avoids a window where an expired fact gets cited at HIGH confidence while the scheduled job
   hasn't caught up yet.

### 1.3 ReviewTask (a review-queue entry)

```
ReviewTask { id, item_id, review_type: enum {intake, conflict, expiry},
             assignee (=owner), payload (diff / conflicting pair / staleness reason),
             status: enum {open, done, dismissed, timeout},
             created_at, resolved_at }
```

### 1.4 Answer Confidence Tiering

Confidence is an **explicit linear combination**; the LLM never emits the final number directly —
otherwise a calibration curve can be drawn but there's no way to attribute which signal is broken:

```
confidence = w1 * normalized_retrieval_score   # retrieval similarity, normalized to [0,1]
           + w2 * citation_support_score        # how well the candidate citation supports the answer (judge-scored)
           + w3 * status_penalty                # active=1 / disputed,stale=0 (see the capping rule below)
           + w4 * llm_self_assessment            # the LLM's self-reported confidence in its own answer

tier = HIGH   if confidence ≥ τ_high
       MEDIUM if τ_low ≤ confidence < τ_high
       LOW    if confidence < τ_low

# Hard rule, takes priority over the formula's result (corresponds to §1.2's citation semantics):
if cited item.status in {disputed, stale} or item.valid_until < today:
    tier = min(tier, MEDIUM)
```

- w1-w4 are **hand-set in the first version** (e.g. 0.4/0.3/0.2/0.1) as an interpretable baseline;
  Phase 3.3 fits an alternative set via logistic regression / Platt scaling against golden-set
  labels, and both versions are stored in the report for comparison. Sample size is small (the
  golden set has only about a hundred items), so this fits just these 4 weights with no
  interaction terms, to avoid overfitting.
- Calibration and reporting must be kept separate: the golden set is split with a fixed seed into
  a calibration split / reporting split (v1 can use 60/40; the v2 final version keeps the same
  ratio or refines it); thresholds and Platt scaling are chosen only on the calibration split,
  and final metrics are reported only on the reporting split, avoiding the same samples being
  used both to tune and to report on.
- `citation_support_score` can call the judge synchronously in the demo/MVP, logging
  latency/cost in the answer log; if the latency is unacceptable, this can be split into two
  tiers: production uses a lightweight support-scoring prompt or an approximate rerank score,
  while eval/reporting still uses the full judge score.
- τ_high / τ_low are never picked arbitrarily: they're **selected by Phase 3's calibration
  experiment on the calibration split**, and the final calibration curve and metrics are reported
  only on the reporting split.
- Every sub-score is recorded individually in the answer log, so error attribution
  (retrieval_miss / hallucination / stale_knowledge etc.) can point directly at which specific
  signal was low, rather than there being just one black-box total.

### 1.5 RoutingTicket (expert routing)

```
open ──match domain_tags to find an expert──▶ assigned ──expert answers──▶ answered
answered ──extraction/structuring──▶ structured (generates a new candidate, back into the §1.2 state machine)
assigned ──timeout──▶ expired (terminal, counted as a "routing failure" in eval)
```

### 1.6 ConflictCase (conflict detection)

```
ConflictCase { id, new_item_id, old_item_id,
               judge_verdict: enum {contradictory, complementary, duplicate},
               judge_rationale: str,
               resolution: enum {pending, keep_old, keep_new, keep_both, merged} }
```

Only `contradictory` generates a ReviewTask (conflict); `duplicate` automatically merges usage
stats; `complementary` lets both items coexist.

---

## 2. Phase Breakdown (eval-first)

> Ordering principle: build the data and the measuring stick before building features; every
> feature phase's acceptance criteria are stated as eval metrics, not as "the feature runs."

### Phase 0 — Data Foundation and Golden Set (before any feature work)

**Goal**: a fictional company + a realistic corpus + a labeled golden set, so every subsequent
phase has a regression target. The data-generation scripts are **parameterized, seeded, and
reproducible**, with scale defined in config — v1 gets the loop working first, and before Phase 7
only the config changes to scale up, no script rewrites needed.

**Scale parameters** (`data/scale_config.yaml`):

| Parameter | v1 (get the loop working) | v2 (scaled up before the Phase 7 final version) |
|---|---|---|
| Slack threads | 20 | 40 |
| wiki pages | 5 | 15 |
| tickets | 8 | 20 |
| golden set question count | 50-60 | 120 |
| embedded stale knowledge | 5-6 items | 8 items |
| embedded contradictory knowledge pairs | **5-6 pairs** (not cut down, see reasoning below) | 8 pairs |
| embedded near-duplicates | 2 pairs | 4 pairs |

Contradictory pairs are not compressed along with everything else: Phase 5's conflict-detection
recall acceptance criterion is built directly on this number — cutting it to 3 pairs would leave
recall with only four possible values (0%/33%/67%/100%), losing the resolution needed for later
tuning and attribution. The hand-design cost of contradictory pairs is also far lower than
per-item golden-set labeling, so compressing it wouldn't save much time anyway.

The golden set v1 (50-60 questions)'s five-category ratio scales proportionally; it's understood
upfront that calibration metrics like ECE will be noisier at the v1 stage — an acceptable
stage-appropriate cost, and the final report must be regenerated with v2 data before Phase 7.

| # | Task | Output |
|---|---|---|
| 0.1 | Design the fictional company (name, 3-4 departments, 8-10 fictional employees and their areas of expertise) | `data/company_profile.yaml` |
| 0.2 | LLM batch-generates Slack/wiki/ticket corpus (scale per `scale_config.yaml`'s v1), **deliberately embedding** stale knowledge, contradictory knowledge, and near-duplicates at the scale in the table above | `data/raw/{slack,wiki,tickets}/*.json` + `data/seeded_defects.yaml` (the seeded-defect list, i.e. the lifecycle eval's ground truth) |
| 0.3 | Build the golden set (v1 scale), five categories scaled proportionally: answerable with fresh knowledge / answerable but hits a stale-knowledge trap / hits contradictory knowledge / the KB genuinely has no answer and should refuse-and-route / out-of-domain question; each question labeled with: expected tier, expected cited source ref, expected routing target (if applicable) | `eval/golden_set.jsonl` |
| 0.4 | Manual spot-check of the corpus: randomly sample 20% to check realism and whether the seeded defects read naturally | spot-check notes |
| 0.5 (executed before Phase 7) | Regenerate the corpus and golden set with the same script + v2 parameters, without overwriting v1; data is versioned on disk so early experiments stay reproducible | `data/generated/v1/`, `data/generated/v2/`, `eval/golden_set.v1.jsonl`, `eval/golden_set.v2.jsonl` |

**Acceptance criteria**
- [ ] `seeded_defects.yaml` maps one-to-one to the corpus; every seeded defect can be traced to a specific original message/document
- [ ] Every golden-set item has complete labels, and the five-category ratio meets quota
- [ ] Every seeded contradictory pair is manually confirmed to be a genuine semantic contradiction (not just a difference in phrasing)
- [ ] The generation script can scale from v1 to v2 with a config change alone, no code changes needed
- [ ] v1/v2 data is saved versioned; the final report defaults to the v2 reporting split, but v1 experiments remain reproducible

### Phase 1 — Eval Harness Skeleton (before any Q&A feature)

**Goal**: the eval framework comes first — define metrics and a runner; get the full pipeline
working against a naive baseline (bare RAG, direct answering, no tiering) first, and produce the
first baseline report.

| # | Task | Output |
|---|---|---|
| 1.1 | Metric implementations: citation accuracy (LLM-as-judge: does the cited item genuinely support the answer), refusal calibration (refusal-recall when refusal is expected / over-refusal rate when it isn't), confidence calibration (reliability diagram + ECE), retrieval metrics (recall@k, MRR) | `eval/metrics/` |
| 1.2 | Error attribution classifier (LLM-as-judge): classifies each error sample as retrieval_miss / hallucination / stale_knowledge / conflict_unresolved / routing_failure | `eval/attribution.py` |
| 1.3 | Regression runner: golden set as input → run the target pipeline → output a structured report (JSON) + a Streamlit report page (metric cards + calibration curve + attribution pie chart + badcase list) | `eval/runner.py` + report page |
| 1.4 | **Anti-self-preference for the judge**: (a) the data-generation prompt, the answer-generation prompt, and the judge prompt are three physically separate strings, sharing no template; (b) the judge uses a **different model** than the answer pipeline (e.g. answer uses Sonnet, judge uses a stronger model), weakening same-source bias across models; (c) manually label 30 verdicts to validate that the judge agrees with humans ≥ 85% of the time, otherwise iterate on the judge prompt | `eval/judge_validation.md` |
| 1.5 | **Stratified human review**: don't just review badcases the judge failed — also sample a proportion of items the judge passed for human review (e.g. 15% per batch) — the risk direction here is the judge saying "correct" when it's actually wrong (inflation), which only looking at badcases can never catch | `eval/stratified_review.md` |
| 1.6 | Run a regression pass against the naive baseline (FAISS retrieve top-k → generate directly, no status filtering, no tiering) | **baseline report v0** (the control group for every subsequent phase) |

**Acceptance criteria**
- [ ] `python -m eval.runner --pipeline naive` produces a complete report with one command
- [ ] Judge-human agreement rate ≥ 85%, and stratified review of judge-pass samples finds no systematic inflation (human override rate < 10%)
- [ ] The baseline report is archived; it's expected to show: the baseline performs poorly on the "stale trap" and "should refuse" categories (exactly the target the following phases are meant to improve)

### Phase 2 — Storage Modeling + Retrieval Integration (module ③)

**Goal**: get the full KnowledgeItem lifecycle schema in place; wire the retrieval layer into
RAG-MCP-Server via an adapter, without getting blocked by MCP integration progress.

| # | Task |
|---|---|
| 2.1 | SQLite schema + data access layer (four tables — KnowledgeItem / ReviewTask / RoutingTicket / ConflictCase — plus a status-transition function that raises on illegal transitions) |
| 2.2 | **MCP spike (before 2.3, time-boxed to 2 days)**: verify whether RAG-MCP-Server can (a) filter by status/domain_tags/valid_until, (b) reliably return source metadata, (c) support usage-stat write-back. All three pass → extend the MCP server directly; any fails or times out → fall back (see 2.3) |
| 2.3 | `retrieval_adapter`: define a Protocol (`retrieve`, `retrieve_with_metadata`, `record_usage`) with two swappable implementations — `MCPAdapter` (calls RAG-MCP-Server) and `FAISSDirectAdapter` (Evergreen directly manages a FAISS index + wraps local status/tags/valid_until filtering + usage write-back). The API explicitly supports `allowed_statuses` and `strict_active_only`; QA defaults to `allowed_statuses={active, disputed, stale}`, and special eval/admin scenarios can use `strict_active_only=True`. The spike result decides which implementation is the default; upstream qa/lifecycle code only depends on the Protocol, not the concrete implementation |
| 2.4 | Load Phase 0's corpus in a "pre-structured" shortcut (bypassing ①② entirely, loading directly as active items — just to get ④ working first) |
| 2.5 | Usage-stat instrumentation: retrieved_count / cited_count are automatically incremented along the retrieval and answering paths (via the adapter's `record_usage`) |

**Acceptance criteria**
- [ ] State-machine unit tests cover every legal/illegal transition (an illegal transition must raise)
- [ ] Regardless of whether the backend is MCPAdapter or FAISSDirectAdapter, QA's default retrieval with `allowed_statuses={active, disputed, stale}` is 100% free of candidate/pending_review/rejected/deprecated items; `strict_active_only=True` returns only active items (the same contract test runs against both implementations when the adapter is swapped)
- [ ] Eval retrieval metric: recall@5 ≥ 0.85 on the golden set's answerable questions (if this isn't met, tune the hybrid weights before moving to the next phase, don't just proceed)

### Phase 3 — Tiered Retrieval Q&A (module ④)

**Goal**: three-tier confidence answering + mandatory citation; run eval against the baseline for comparison, and calibrate the τ thresholds.

| # | Task |
|---|---|
| 3.1 | Q&A pipeline: retrieve (via retrieval_adapter) → estimate confidence (§1.4's linear formula, sub-scores recorded individually) → dispatch to one of three tiers, with a disputed/stale hit forcing a hard cap at MEDIUM |
| 3.2 | Mandatory citation: every claim in an answer must carry a source ref; no answer body is generated when there's no citable item (downgrade directly to LOW) |
| 3.3 | Threshold calibration experiment: sweep τ_high/τ_low on the golden set's calibration split, selecting the operating point that optimizes "refusal calibration + ECE"; produce the final calibration curve and metrics only on the reporting split, avoiding mixing the tuning set with the reporting set |
| 3.4 | Streamlit Q&A page: answer + tier badge + citation cards (expandable to show the source excerpt) + "routed to XX" shown when confidence is low |
| 3.5 | Regression: compare against the Phase 1 baseline report |

**Acceptance criteria** (all measured from the eval report)
- [ ] Citation accuracy ≥ 90% (judge-graded)
- [ ] Refusal rate on should-refuse questions ≥ 80%, and over-refusal rate on answerable questions ≤ 10%
- [ ] ECE drops relative to the naive baseline; the calibration curve is included in the report
- [ ] 100% of answers either carry a citation or explicitly refuse (zero "answer body without a citation" — this is a hard constraint, enforced by a unit test)

### Phase 4 — Slack Extraction + Review Queue (modules ①②, MVP closes out)

**Goal**: offline Slack JSON → extraction (a structured LLM call) → candidate → a web review queue → active. Gets the "don't rely on employees writing docs" ingestion path working end to end.

| # | Task |
|---|---|
| 4.1 | Extraction (**a structured LLM call, not an agent**): input a Slack thread, a single call constrained by a JSON schema, judging whether it contains knowledge worth keeping → extracts qa_pair/business_rule + owner + domain_tags + a suggested valid_until; when uncertain, skip extracting (better to miss than to pollute). This is a deterministic single-input-to-structured-output task; wrapping it in an agent adds no value, only debugging cost |
| 4.2 | Review queue page (Streamlit): shows pending_review items grouped by assignee, supporting one-click confirm / edit-then-confirm / reject (a reason is required) |
| 4.3 | Extraction quality eval: run extraction over the Phase 0 corpus, computing precision/recall against the seeded-knowledge list as ground truth |
| 4.4 | End-to-end smoke test: raw JSON → extract → confirm → stored → retrievable and citable by module ④, a single reproducible script |

**Acceptance criteria**
- [ ] Extraction precision ≥ 85% (what gets pushed to human review can't be too noisy, or reviewers get fatigued), recall ≥ 70%
- [ ] Reviewing a single item takes ≤ 1 click (the confirm path)
- [ ] The end-to-end smoke test passes; **the MVP is complete at this point** (③④①② all in place)

### Phase 5 — Conflict Detection + Lifecycle Maintenance (module ⑥, the core differentiator)

**Goal**: new knowledge entering the store triggers conflict detection (a deterministic pipeline); a maintenance agent (Claude Agent SDK, the only genuine agent in this project) periodically patrols for staleness and low usage.

| # | Task |
|---|---|
| 5.1 | Conflict detection (**a deterministic pipeline, not an agent**): an ingestion hook → retrieve semantic near-neighbors (top-k active) → a structured LLM call for three-way classification (contradictory/complementary/duplicate) → dispose of it per §1.6's rules. This is a fixed "retrieve → judge → write a row" flow with no branch that needs autonomous decision-making; making it an agent would only make results harder to reproduce |
| 5.2 | Conflict-adjudication ReviewTask: the review page adds a conflict view (old-vs-new comparison + judge rationale), with the owner's adjudication driving the status transition |
| 5.3 | **The maintenance agent (Agent SDK + APScheduler, triggered daily)**: patrols for valid_until expiry → transitions to stale and creates a ReviewTask; patrols for "not cited in 90 days and low retrieved_count" → proposes retirement; **autonomously prioritizes and decides this patrol's scope** among staleness/low-usage/conflict-backlog, producing a patrol log. This is the only node in the whole project with genuine multi-step decision space — this is where the value of "being an agent" actually holds up |
| 5.4 | Lifecycle eval: using seeded_defects.yaml as ground truth, compute conflict-detection precision/recall and expiry-detection coverage; how the stale_knowledge error category changes relative to the Phase 3 report |

**Acceptance criteria** (at Phase 0's v1 scale; rerun and re-verify after switching to v2 data before Phase 7)
- [ ] Seeded contradictory knowledge pairs: recall ≥ 80%, false-positive contradictory verdicts ≤ 20%
- [ ] Seeded stale knowledge: 100% transitioned to stale on the maintenance agent's first patrol
- [ ] The eval report shows: the error rate on "stale trap" questions drops significantly relative to Phase 3 (direct evidence that stale-downgrading + retirement is working)
- [ ] The maintenance agent completes one patrol with zero human intervention and produces a readable log

### Phase 6 — Expert Routing Flywheel (module ⑤)

**Goal**: low-confidence refusal → routed to a domain expert → the expert's answer is captured, structured, confirmed into the store → the same class of question becomes answerable next time. This closes the loop — proof of a mechanism where precision improves with usage.

| # | Task |
|---|---|
| 6.1 | Routing match: a RoutingTicket is matched to an expert by domain_tags (employee expertise in company_profile); a Streamlit simulated expert inbox (in the demo, the user role-plays the expert answering) |
| 6.2 | Answer capture: expert answer → reuses Phase 4's structured extraction LLM call → candidate → review queue (owner = that expert) |
| 6.3 | Flywheel eval: take every "should refuse and route" golden-set question (~12-15 in v1, 30 in v2) → round 1 (all should refuse and route) → simulate expert answers for a subset and load them into the store (~8-10 in v1, 20 in v2) → round 2, quantifying the improvement in "answerable rate for the same class of question" |

**Acceptance criteria**
- [ ] Routing match accuracy ≥ 90% (the golden set has expected-routing-target labels)
- [ ] Flywheel two-round comparison: the answered items (~8-10 in v1, 20 in v2) are HIGH/MEDIUM-answerable with an accurate citation ≥ 80% of the time in round 2, and round 1's refusal calibration metrics don't degrade (the flywheel can't just rack up answerable-rate by "becoming more willing to answer")
- [ ] The two-round comparison chart is included in the eval report (this is the key narrative chart for the demo and résumé)

### Phase 7 — Eval Deepening and Demo Polish

**Goal**: converge the cross-cutting eval into a single "system quality report," with a full Streamlit walkthrough demo ready to present.

| # | Task |
|---|---|
| 7.1 | Full regression: merge all phase reports into a time-series comparison (metric progression across baseline → +tiered → +lifecycle → +flywheel) |
| 7.2 | Final calibration curve + an error attribution dashboard (how each error category's proportion shifts across phases) |
| 7.3 | Demo script: a 15-minute walkthrough (ask a question → high-confidence cited answer → staleness warning → conflict adjudication → refusal + routing → expert answer captured → re-ask now answerable) |
| 7.4 | README + architecture diagram + a three-paragraph résumé narrative (infrastructure: RAG-MCP-Server / orchestration: MAEDA / quality & lifecycle: Evergreen) |

**Acceptance criteria**
- [ ] One command runs the full eval and generates the final report
- [ ] The metric-progression chart can clearly tell the story of "which module pushed which metric up, by how much"
- [ ] The 15-minute demo walkthrough is rehearsed and passes, no need to improvise with the data live

---

## 3. Explicitly Cut (Non-Goals)

- Real-time Slack/Feishu API integration (offline JSON substitutes for it)
- Multiple simultaneous data sources (the MVP only does Slack; wiki/ticket corpora are only used to generate Phase 0 data)
- In-IM card interactions (all confirmation actions happen on the Streamlit web page)
- A permissions system / multi-tenancy
- Production-grade deployment (a single-machine demo is sufficient)

## 4. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| LLM-as-judge isn't trustworthy, inflating eval numbers (especially a same-source-model self-preference loop) | Phase 1.4's three physically separate prompts + the judge uses a different model + human agreement validation ≥85%; Phase 1.5 also stratified-samples judge-pass items for review, not just badcases |
| The generated corpus is too "clean," making conflict/staleness detection feel trivial | Phase 0.2 requires seeded defects to be "naturally embedded in conversation," with 0.4's manual spot-check as a gate; the count of contradictory pairs isn't compressed just to shrink the v1 scale, preserving resolution |
| Self-reported confidence is unreliable or a black-box number, leaving calibration/attribution unable to say which signal broke | §1.4 uses an explicit linear combination (retrieval score/citation support/status penalty/LLM self-assessment, each sub-score recorded individually), rather than letting the LLM emit a final confidence directly |
| Extraction precision is insufficient → reviewer fatigue → the queue is full of junk during the demo | §4.1 explicitly adopts a "better to miss than to pollute" policy; precision is a hard acceptance criterion |
| Overusing the Agent SDK, with debugging cost outweighing the agentic-narrative payoff | The agent is used only for maintenance (genuine multi-step decisions); extraction and conflict classification are downgraded to structured LLM calls — see §0's "framework division of labor" |
| RAG-MCP-Server's metadata extension takes longer than expected, blocking Phase 2 progress | Phase 2.2 is a 2-day time-boxed spike; 2.3 isolates it behind the `retrieval_adapter` Protocol — if it doesn't work out, switch to FAISSDirectAdapter with no impact on upstream code |
| Status semantics and the confidence formula disagree (e.g. a disputed item both being citable and scoring HIGH) | §1.2/1.4 are unified under a single hard rule: citing a disputed/stale item forces the tier to cap at MEDIUM, independent of the formula's computed value, asserted directly in unit tests |

## 5. Suggested Repo Structure

```
evergreen/
├── DEV_SPEC.md
├── data/                # Phase 0: company profile, raw corpus, seeded-defect list
├── eval/                # first-class citizen: golden set, metrics, attribution, runner
├── src/
│   ├── models/          # the KnowledgeItem entity etc. + state machine
│   ├── store/           # SQLite DAL
│   ├── retrieval/       # retrieval_adapter (Protocol) + MCPAdapter / FAISSDirectAdapter
│   ├── extraction/      # structured LLM calls: extraction, conflict three-way classification (not agents)
│   ├── qa/              # the tiered Q&A pipeline
│   ├── agents/          # Agent SDK: the maintenance agent only
│   ├── lifecycle/       # the conflict-detection hook, expiry-patrol scheduling (APScheduler)
│   └── routing/         # expert routing
├── app/                 # Streamlit: Q&A page / review queue / expert inbox / eval dashboard
└── tests/
```
