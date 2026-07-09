"""DEV_SPEC Phase 3.3 — threshold calibration experiment.

Reuses the already-paid-for raw material in eval/reports/tiered_v1.json (features/
raw_has_citations/raw_cited_statuses/judge verdict), sweeping τ_high/τ_low (and optionally fitted
weights) on the calibration split — without calling the API again. Tier assignment is a pure
function (src.qa.confidence), and judge.correct/citation_accurate are τ-independent content
judgments (see the module comment in src/qa/pipeline.py: "is this content correct" and "should it
be shown" are two different questions — the former doesn't change with τ, only the latter does).

Final metrics are produced only on the reporting split, keeping the tuning set and the reporting
set separate.

Usage:
  python scripts/calibrate_thresholds.py --version v1
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.calibration_split import get_or_build_split  # noqa: E402
from eval.metrics import calibration as calibration_metrics  # noqa: E402
from eval.metrics import citation as citation_metrics  # noqa: E402
from eval.metrics import retrieval as retrieval_metrics  # noqa: E402
from eval.metrics.common import safe_rate  # noqa: E402
from eval import attribution as attribution_metrics  # noqa: E402
from eval import judges  # noqa: E402
from src.models.state_machine import ItemStatus  # noqa: E402
from src.qa.confidence import FEATURE_ORDER, HAND_SET_WEIGHTS, Tier, apply_hard_caps, assign_tier, compute_confidence  # noqa: E402

TAU_HIGH_GRID = [0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]
TAU_LOW_GRID = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]


def recompute_record(record: dict, weights: dict, tau_high: float, tau_low: float) -> dict:
    """Given τ/weights, recomputes tier/refused from the stored raw sub-scores, deriving the
    "final display" record under this τ. judge.correct/citation_accurate reuse the original
    verdict (a τ-independent content judgment — see the note at the top of this module)."""
    features = record["features"]
    has_citations = record["raw_has_citations"]
    cited_statuses = [ItemStatus(s) for s in record["raw_cited_statuses"]]

    confidence = compute_confidence(features, weights)
    raw_tier = assign_tier(confidence.confidence, tau_high, tau_low) if has_citations else Tier.LOW
    tier = apply_hard_caps(raw_tier, cited_statuses, has_citations=has_citations)
    refused = tier == Tier.LOW

    out = dict(record)
    out["self_reported_confidence"] = confidence.confidence
    out["tier"] = tier.value
    out["refused"] = refused
    out["predicted_answer"] = "" if refused else record["raw_answer"]
    out["predicted_citations"] = [] if refused else record["raw_cited_ids"]
    return out


def objective(records: list[dict]) -> float:
    """DEV_SPEC: "select the operating point that optimizes refusal calibration + ECE." Refusal
    calibration = missed refusal-recall + wrongful over-refusal; both terms and ECE are all on a
    [0,1] scale, so they're simply added — no arbitrary weighting scheme."""
    refusal = __import__("eval.metrics.refusal", fromlist=["compute"]).compute(records)["overall"]
    calib = calibration_metrics.compute(records)
    recall = refusal["refusal_recall"] if refusal["refusal_recall"] is not None else 1.0
    over = refusal["over_refusal_rate"] if refusal["over_refusal_rate"] is not None else 0.0
    ece = calib["ece"] if calib["ece"] is not None else 1.0
    return (1 - recall) + over + ece


def sweep_thresholds(calib_records: list[dict], weights: dict) -> tuple[float, float, float]:
    best = None
    for tau_high in TAU_HIGH_GRID:
        for tau_low in TAU_LOW_GRID:
            if tau_low >= tau_high:
                continue
            recomputed = [recompute_record(r, weights, tau_high, tau_low) for r in calib_records]
            score = objective(recomputed)
            if best is None or score < best[2]:
                best = (tau_high, tau_low, score)
    return best


def fit_weights(calib_records: list[dict]) -> dict:
    """Phase 3.3: besides the hand-set weights, also fit an alternative set via logistic
    regression against golden-set labels, and store both versions in the report for comparison.
    Sample size is small (the calib split is only a few dozen items), so this fits just these 4
    features with no interaction terms."""
    X = np.array([[r["features"][f] for f in FEATURE_ORDER] for r in calib_records])
    y = np.array([1 if r["judge"]["correct"] else 0 for r in calib_records])
    if len(set(y.tolist())) < 2:
        print("  [warn] calib split has only one class for judge.correct — skipping weight fitting, "
              "keeping hand-set weights only")
        return dict(HAND_SET_WEIGHTS)
    clf = LogisticRegression()
    clf.fit(X, y)
    raw_coefs = clf.coef_[0]
    coefs = np.clip(raw_coefs, 0, None)  # every sub-score in the confidence formula should be "bigger is better" — clip negative coefficients
    if coefs.sum() == 0:
        print(f"  [warn] all fitted coefficients were <= 0 (raw: "
              f"{dict(zip(FEATURE_ORDER, raw_coefs.round(3).tolist()))}) — every confidence signal "
              f"is NEGATIVELY correlated with judge.correct in this calib split. This usually means "
              f"the model is systematically MORE confident on items it gets WRONG (e.g. stale/conflict "
              f"traps it doesn't recognize as traps), not a fitting bug. Falling back to hand-set "
              f"weights, but this is worth reporting as a finding, not silently ignoring.")
        return dict(HAND_SET_WEIGHTS)
    normalized = coefs / coefs.sum()  # normalize to the same scale as the hand-set weights (sums to 1)
    return dict(zip(FEATURE_ORDER, normalized.tolist()))


def compute_full_metrics(records: list[dict], k: int) -> dict:
    return {
        "citation": citation_metrics.compute(records),
        "refusal": __import__("eval.metrics.refusal", fromlist=["compute"]).compute(records),
        "calibration": calibration_metrics.compute(records),
        "retrieval": retrieval_metrics.compute(records, k=k),
        "attribution": attribution_metrics.compute(records),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--report", help="defaults to eval/reports/tiered_{version}.json")
    args = ap.parse_args()

    report_path = Path(args.report) if args.report else ROOT / "eval" / "reports" / f"tiered_{args.version}.json"
    report = json.loads(report_path.read_text())
    records = report["records"]

    assignment = get_or_build_split(records, args.version)
    calib_records = [r for r in records if assignment[r["id"]] == "calib"]
    report_records = [r for r in records if assignment[r["id"]] == "report"]
    print(f"calibration split: {len(calib_records)} calib / {len(report_records)} report "
          f"(of {len(records)} total)")

    # ── hand-set weights: sweep τ ──
    tau_high, tau_low, calib_score = sweep_thresholds(calib_records, HAND_SET_WEIGHTS)
    print(f"hand-set weights: chosen tau_high={tau_high}, tau_low={tau_low} "
          f"(calib objective={calib_score:.4f})")
    hand_set_report_records = [recompute_record(r, HAND_SET_WEIGHTS, tau_high, tau_low) for r in report_records]
    hand_set_metrics = compute_full_metrics(hand_set_report_records, report["k"])

    # ── fitted weights: re-sweep τ (weights changed, so the old τ isn't necessarily still optimal) ──
    fitted_weights = fit_weights(calib_records)
    print(f"fitted weights: {fitted_weights}")
    fitted_tau_high, fitted_tau_low, fitted_calib_score = sweep_thresholds(calib_records, fitted_weights)
    print(f"fitted weights: chosen tau_high={fitted_tau_high}, tau_low={fitted_tau_low} "
          f"(calib objective={fitted_calib_score:.4f})")
    fitted_report_records = [recompute_record(r, fitted_weights, fitted_tau_high, fitted_tau_low)
                              for r in report_records]
    fitted_metrics = compute_full_metrics(fitted_report_records, report["k"])

    out = {
        "source_report": str(report_path.relative_to(ROOT)),
        "version": args.version,
        "split_sizes": {"calib": len(calib_records), "report": len(report_records)},
        "hand_set": {
            "weights": HAND_SET_WEIGHTS, "tau_high": tau_high, "tau_low": tau_low,
            "calib_objective": calib_score, "metrics": hand_set_metrics,
            "records": hand_set_report_records,
        },
        "fitted": {
            "weights": fitted_weights, "tau_high": fitted_tau_high, "tau_low": fitted_tau_low,
            "calib_objective": fitted_calib_score, "metrics": fitted_metrics,
            "records": fitted_report_records,
        },
    }
    out_path = ROOT / "eval" / "reports" / f"tiered_{args.version}_calibrated.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nwrote {out_path.relative_to(ROOT)}")

    print("\n=== hand-set weights, reporting split ===")
    print(json.dumps(hand_set_metrics, indent=2))
    print("\n=== fitted weights, reporting split ===")
    print(json.dumps(fitted_metrics, indent=2))


if __name__ == "__main__":
    main()
