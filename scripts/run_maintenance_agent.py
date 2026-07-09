"""DEV_SPEC Phase 5.3 — runs one maintenance-agent patrol.

Usage:
  python scripts/run_maintenance_agent.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.lifecycle.maintenance_agent import run_patrol  # noqa: E402
from src.store.db import connect  # noqa: E402


def main():
    load_dotenv(ROOT / ".env")
    import anthropic
    client = anthropic.Anthropic()
    conn = connect()

    result = run_patrol(client, conn)

    print(f"patrol finished in {result['turns']} turns")
    print(f"\n{len(result['tool_calls'])} tool calls:")
    for call in result["tool_calls"]:
        print(f"  {call['tool']}({call['input']})")

    print(f"\n=== patrol summary ===\n{result['summary']}")

    total_in = sum(u.input_tokens + (u.cache_creation_input_tokens or 0) for u in result["usage"])
    total_out = sum(u.output_tokens for u in result["usage"])
    cost = total_in / 1e6 * 3.0 + total_out / 1e6 * 15.0
    print(f"\ncost estimate: ${cost:.3f}")

    log_path = ROOT / "eval" / "reports" / "maintenance_patrol_log.json"
    log_path.write_text(json.dumps({k: v for k, v in result.items() if k != "usage"}, indent=2, ensure_ascii=False))
    print(f"log written to {log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
