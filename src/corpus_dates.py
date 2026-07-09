"""The "fictional today" from the company profile (company_profile.yaml's timeline.today), for
any code that needs to compute a relative date (e.g. anchoring valid_until during extraction) —
import this single constant instead of hardcoding the date string in multiple places.
"""

import yaml
from pathlib import Path

_PROFILE_PATH = Path(__file__).resolve().parent.parent / "data" / "company_profile.yaml"
FICTIONAL_TODAY: str = yaml.safe_load(_PROFILE_PATH.read_text())["timeline"]["today"]
