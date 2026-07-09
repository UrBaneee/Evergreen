"""DEV_SPEC §1.4/3.3 — the golden set is split once, into a fixed calibration split and reporting split.

Thresholds (τ_high/τ_low) and weight fitting are chosen only on the calibration split; final
metrics are reported only on the reporting split — avoiding the same samples being used both to
tune and to report on. The split itself is persisted with a fixed seed for reproducibility — it's
not re-randomized every time the calibration script runs.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RATIO_CALIB = 0.6  # v1 uses 60/40 (DEV_SPEC §1.4 note); the v2 final version can keep the same ratio or refine it
SEED = 20260707


def _split_path(version: str) -> Path:
    return ROOT / "eval" / f"calibration_split.{version}.json"


def build_split(items: list[dict], ratio_calib: float = RATIO_CALIB, seed: int = SEED) -> dict[str, str]:
    """Stratified sampling by category, so both calib/report sides cover every category — pure
    random sampling could otherwise dump an entire category into one side."""
    by_cat = defaultdict(list)
    for item in items:
        by_cat[item["category"]].append(item["id"])

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for cat, ids in by_cat.items():
        ids = sorted(ids)
        rng.shuffle(ids)
        n_calib = round(len(ids) * ratio_calib)
        for i, item_id in enumerate(ids):
            assignment[item_id] = "calib" if i < n_calib else "report"
    return assignment


def get_or_build_split(items: list[dict], version: str) -> dict[str, str]:
    path = _split_path(version)
    if path.exists():
        return json.loads(path.read_text())["assignment"]
    assignment = build_split(items)
    path.write_text(json.dumps({"ratio_calib": RATIO_CALIB, "seed": SEED, "assignment": assignment}, indent=2))
    return assignment
