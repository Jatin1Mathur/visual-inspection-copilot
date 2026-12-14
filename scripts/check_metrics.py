"""Quality gate: fail if any committed metric is below its threshold in data/thresholds.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(d: dict, dotted: str):
    for key in dotted.split("."):
        d = d[key]
    return d


def main() -> int:
    thresholds = json.loads((ROOT / "data" / "thresholds.json").read_text())
    failures = []
    for file, rules in thresholds.items():
        metrics = json.loads((ROOT / "reports" / file).read_text())
        for key, minimum in rules.items():
            value = get(metrics, key)
            status = "ok" if value >= minimum else "FAIL"
            print(f"{status:4}  {file}:{key} = {value} (min {minimum})")
            if value < minimum:
                failures.append(key)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
