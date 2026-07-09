# Stratified review of judge-pass samples (DEV_SPEC Phase 1.5)

## Why look only at samples the judge passed

The 30-item sample in `eval/judge_validation.md` is stratified across the whole set (pass + fail),
and is mainly useful for catching "places where the judge got it wrong." But there's a subtler
risk in the other direction: **the judge says "correct" when it actually isn't** — i.e. inflated
scores. If human review only ever looks at badcases, this kind of inflation can never be caught,
because by definition it never shows up on the badcase list.

So this step specifically samples only from `judge.correct == True` items, reviewed
proportionally, to answer one question: "are the ones the judge passed actually all correct?"

## Process

1. Generate the sample sheet (sampled only from the correct=True pool, 15% by default):

   ```bash
   python scripts/sample_for_human_review.py --report eval/reports/naive_v1.json \
       --mode stratified_pass --fraction 0.15 --out eval/reviews/stratified_pass_sample.csv
   ```

2. Open the CSV. For each row, **pretend you don't know the judge already passed it**, and
   independently decide from scratch whether the answer is actually correct (check against
   ground_truth / reference_answer, and verify the citation actually supports the answer). Then
   fill in `human_agrees_with_judge` with `yes` (you also think it's correct) or `no` (you think
   it's actually wrong).

3. Run scoring:

   ```bash
   python scripts/score_human_review.py eval/reviews/stratified_pass_sample.csv
   ```

## Acceptance criteria

- Human override rate (fraction where `human_agrees_with_judge == no`) < 10%.
- Converted to an agreement rate, that's ≥ 90% — a stricter bar than judge_validation.md's 85%,
  because this step specifically targets the more dangerous failure mode of score inflation, which
  should have a lower tolerance.
- If the override rate exceeds 10%: the judge's correctness judgment is too lenient. Go back and
  tighten the standards in `eval/judges.py`'s `_JUDGE_SYSTEM` — especially check whether the
  stale_trap/conflict_trap rules have a loophole (e.g. "the cited document is literally accurate"
  being wrongly treated as correct, without properly applying the rule that "the document itself
  may be outdated/disputed").

## Review log

<!-- Append one row here after each validation -->

| Date | Report | Sample size (fraction of pass pool) | Override rate | Conclusion |
|---|---|---|---|---|
| 2026-07-07 | naive_v1.json (pre-fix) | 6/40 (15%) | 33.3% (2/6) | **FAIL** — caught two real issues, fixed (see below) |

## Two real issues this review caught (fixed)

1. **Judge prompt gap (conflict_trap grading too loose)**: in gs-028-shaped cases, the system
   "mentioned the conflict but still unilaterally adjudicated it" (e.g. "the wiki says it must go
   through Jenkins, the Slack claim shouldn't be followed") was wrongly judged as "surfaced the
   conflict." Root cause: the rule only said "must present both sides," without making clear that
   "presented both but still declared a winner" is equally wrong. Fix: added a worked example to
   `eval/judges.py`'s `_JUDGE_SYSTEM` that names this exact anti-pattern — after adding it, the
   same case was immediately graded correctly as `correct=false, attribution=conflict_unresolved`.
2. **Corpus generation bug (wrong index used for the topic-pool modulo)**: `scripts/generate_corpus.py`'s
   `build_plan()` took the modulo of the topic pool using an absolute document index, which caused
   topic collisions whenever the pool was smaller than the count of non-seeded documents — s01 and
   s14 ended up with the same topic ("temporary read-only API access for a customer") and each
   independently generated a contradictory procedure — an accidental conflict never recorded in
   `seeded_defects.yaml`. Fixed by counting "non-seeded documents" separately; regenerated s14 and
   t05 (t05 hit the same collision), rebuilt the golden set, and reran the baseline.

After the fix, conflict_trap's "looks like it answered but actually took a side" cases dropped
from 2/7 to 1/7 (the one remaining case is a genuinely correct example that neutrally presents
both sides and recommends escalation). This is exactly why the Phase 1.5 step exists — looking
only at the cross-category 30-item sample (100% agreement) would never have caught either issue.
