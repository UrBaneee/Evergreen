# Judge agreement validation (DEV_SPEC Phase 1.4c)

## Why this step is needed

`eval/judges.py`'s judge (claude-opus-4-8) produces three verdicts per prediction — correct /
citation_accurate / attribution — and every downstream report number (citation accuracy, refusal
calibration, confidence calibration, error attribution) is built on top of these verdicts. If the
judge itself is systematically wrong or systematically too lenient, all of those numbers are
computed on a broken foundation — so the judge's trustworthiness has to be validated by a human
first; it can't validate itself.

## Process

1. Generate the sample sheet (stratified proportionally across all five categories, not pure
   random — this guarantees every category is represented and none gets drowned out by a large
   category like fresh_answerable):

   ```bash
   python scripts/sample_for_human_review.py --report eval/reports/naive_v1.json \
       --mode validation --n 30 --out eval/reviews/judge_validation_sample.csv
   ```

2. Open `eval/reviews/judge_validation_sample.csv` (Excel/Numbers/Sheets all work). Each row is
   one question plus the judge's full verdict (correct/citation_accurate/attribution/rationale).
   **You don't need to re-derive the judgment from scratch — just decide whether you agree with
   the judge's verdict** by checking the question / ground_truth / predicted_answer against
   whether the judge's rationale holds up.

3. Fill in the `human_agrees_with_judge` column with `yes` or `no` (must be exactly one of these
   two words — the script validates this). If you disagree, jot a short reason in `human_notes`
   (this makes it easier to later pin down which rule in the judge prompt is the problem).

4. Once everything is filled in, run:

   ```bash
   python scripts/score_human_review.py eval/reviews/judge_validation_sample.csv
   ```

   This prints the agreement rate and lists every disagreement for you to go through one by one.

## Acceptance criteria

- Agreement rate ≥ 85% (DEV_SPEC hard requirement).
- Below 85%: go through the disagreement list and look for patterns (is it concentrated in one
  category? is a specific correctness rule ambiguously worded?), go back and edit
  `eval/judges.py`'s `_JUDGE_SYSTEM` prompt, re-run the runner to generate a new report, and
  re-validate on a fresh sample — don't trust any other number from this judge until it passes.
- Once it passes, record the final agreement rate and sampling date at the bottom of this file
  (see the log below) — any future change to the judge prompt or judge model needs to go through
  this process again.

## Validation log

<!-- Append one row here after each validation, format: date | report | sample size | agreement rate | conclusion -->

| Date | Report | Sample size | Agreement rate | Conclusion |
|---|---|---|---|---|
| 2026-07-07 | naive_v1.json (pre-fix) | 30 | 100% (30/30) | PASS |
