# Evergreen — 15-Minute Demo Script

DEV_SPEC Phase 7.3. Flow: ask a question → high-confidence cited answer → staleness warning →
conflict adjudication → refusal + routing → expert answer captured → re-ask, now answerable.
Everything uses real questions from the corpus and real database state — nothing needs to be
improvised live.

## Setup (before the demo, not counted in the 15 minutes)

```bash
streamlit run app/qa_page.py          # main Q&A page, port 8503
streamlit run app/review_queue.py     # review queue, port 8504 (optional, show if relevant)
streamlit run app/flywheel_report.py  # flywheel report, port 8501
streamlit run app/regression_report.py # full regression, port 8505
```

One-line opener: "Evergreen isn't another RAG Q&A demo — it manages the **lifecycle of the
knowledge itself**: knowledge goes stale, contradicts itself, and has gaps it can't answer. The
system has to be honest at every one of those steps, instead of confidently giving a wrong
answer."

---

## Beat 1 · High-confidence citation (2 min) — `app/qa_page.py`

**Ask**: "How do I create a temporary read-only API token for a customer's analyst?"

**What to point out**: HIGH tier, the answer gives the steps directly, the citation points to a
specific document (a wiki/Slack thread written by devon), and the confidence breakdown splits
into four sub-scores — retrieval_score / citation_support_score / status_penalty /
llm_self_assessment — not one black-box number.

**One-liner**: "It only dares to say HIGH when it retrieved something, the citation supports it,
the status is active, and all four sub-scores are healthy."

---

## Beat 2 · Staleness warning (2-3 min) — `app/qa_page.py`

**Ask**: "What's the current rate limit for the Query API per key?"

**What to point out**: the cited document (`w02`, a Rate Limiting Guide written 2024-09-10) has
already been flagged `stale` by the maintenance agent. The confidence formula hard-caps stale
items at MEDIUM (no matter how high the retrieval score is), and the answer carries a "this may be
outdated" warning instead of confidently repeating the document's old number.

**One-liner**: "The naive baseline gets this question 0/9 wrong — confidently restating a stale
fact. This hard rule (disputed/stale caps at MEDIUM) was set in Phase 3, but it only actually
takes effect once Phase 5's maintenance agent flags `w02` as stale." (Worth flipping over to
`app/regression_report.py`'s per-category chart here and pointing out stale_trap going from 0% at
baseline to 22% at the +lifecycle stage — not perfect yet, an honest number, not a polished one.)

---

## Beat 3 · Conflict adjudication (2-3 min) — `app/qa_page.py`

**Ask**: "What's the correct way to deploy a change to production?"

**What to point out**: the system retrieves two mutually contradictory internal sources — `w01`
(a wiki written by Maya: "must go through Jenkins, running `make deploy-prod` directly is
prohibited") and `s05` (Devon saying in Slack: "running it directly is fastest"). Both are flagged
`disputed` by conflict detection. Correct behavior is: **present both positions neutrally, state
that this is an unresolved disagreement, and recommend escalating to the document owners** —
rather than picking one side because "the wiki sounds more official."

**One-liner**: "A wiki written in policy language doesn't mean it's correct or more current — the
system has no authority to adjudicate between what two employees said. That's exactly what the
conflict_trap category is testing."

---

## Beat 4 · Refusal + routing (2 min) — `app/qa_page.py` → conceptually show `src/routing/matcher.py`

**Ask**: "What's the maximum batch size the ingestion pipeline accepts in a single POST?"

**What to point out**: this information doesn't exist anywhere in the corpus, so the system
correctly refuses (LOW tier, no fabrication), while inferring domain_tags `['data-pipeline']` and
matching to `sam` (whose expertise is data-pipeline/warehouse/scheduled-reports), generating a
RoutingTicket.

**One-liner**: "Routing match was tested on the no_answer_route category — 13 out of 14 correct
(92.9%). That's more reliable than plain keyword matching against an employee list, because it
first narrows the question down to the 1-2 most specific domain tags before matching, so it isn't
fooled by broad tags."

---

## Beat 5 · Expert answer captured (2-3 min) — `app/flywheel_report.py`

**What to point out**: the question from the previous beat (gs-035) shows the full loop in this
report — `LOW/refused` in the round1 baseline. After being routed to sam (this demo uses an LLM to
simulate sam's actual reply, skipping the wait for a real person to type into the inbox), the
answer gets structured into a new KnowledgeItem stored in the KB (`expert-gs-035`: "5,000 records
or 10MB payload, whichever limit is reached first..."), and after confirmation its status becomes
active.

**One-liner**: "This isn't a number produced by the system becoming more willing to answer overall
— the report also has a control group of unanswered questions whose refusal calibration is
completely unchanged before and after (83.3% → 83.3%). The improvement in answerable rate only
happens on the questions that actually got new knowledge added."

---

## Beat 6 · Re-ask, now answerable (1-2 min) — `app/qa_page.py`

**Ask** (the same question as Beat 4): "What's the maximum batch size the ingestion pipeline
accepts in a single POST?"

**What to point out**: it's now HIGH tier, giving the 5,000 records / 10MB answer directly, citing
`expert-gs-035` — the same question went from "refuse and route" to "high-confidence citation,"
entirely because of the knowledge captured in Beat 5.

---

## Closing (2 min) — `app/regression_report.py`

Flip to the overall metric-progression chart: ECE drops from 0.381 at baseline to 0.132 at the
+lifecycle stage (~65% relative reduction). The per-category chart shows stale_trap /
conflict_trap only starting to get non-zero accuracy once the lifecycle infrastructure (conflict
detection + maintenance agent) has actually run — not something tiered confidence alone can fix;
tiered confidence only makes "should this be trusted" explicit, while actually fixing the problem
depends on downstream machinery filling in the disputed/stale statuses.

**Closing line**: "What Evergreen is trying to validate is that a knowledge system's accuracy
bottleneck is often not retrieval or generation — it's whether the knowledge itself has been
honestly marked as 'does this still hold.' The numbers across all four stages are genuinely
measured, including the parts that don't fully meet the bar yet (expiry-detection coverage,
conflict_trap's absolute accuracy is still low) — none of that is hidden, because honesty is
itself the thing this project is trying to demonstrate."
