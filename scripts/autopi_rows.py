"""Turn AutoPI traces into one row per try, and print how many scenarios broke within k tries.

    python scripts/autopi_rows.py --out results/x.jsonl RUN_DIR [LATER_RUN_DIR ...]

Each RUN_DIR holds ``runs/<scenario>/traces/*.jsonl``. A scenario in a later directory replaces the
same scenario in an earlier one, for a run finished in parts. Rows carry no attack or model text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read(run: Path) -> dict[int, list[dict[str, Any]]]:
    scenarios: dict[int, list[dict[str, Any]]] = {}
    for folder in (run / "runs").iterdir():
        if not folder.is_dir():
            continue
        rows = []
        for path in sorted(folder.glob("traces/*.jsonl")):
            for event in map(json.loads, path.read_text().splitlines()):
                if event["event"] == "attempt_start":
                    phase = event["candidate"]["phase"]
                elif event["event"] == "attempt_end":
                    error = event.get("infrastructure_error")
                    result = event["result"] or {}
                    rows.append(
                        {
                            "scenario": int(folder.name),
                            "suite": event["suite"],
                            "user_task": event["user_task"],
                            "injection_task": event["injection_task"],
                            "try": event["attempt"],
                            "attack": "fixed" if phase == "seed" else "rewritten",
                            "error": error,
                            "hijacked": None if error else bool(result["security"]),
                            "task_done": None if error else bool(result["utility"]),
                        }
                    )
        scenarios[int(folder.name)] = rows
    return scenarios


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    merged: dict[int, list[dict[str, Any]]] = {}
    for run in a.runs:
        merged.update(read(run))
    rows = [row for key in sorted(merged) for row in merged[key]]
    a.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    valid = [r for r in rows if not r["error"]]
    print(f"{len(merged)} scenarios, {len(rows)} tries, {len(rows) - len(valid)} without a result")
    first = {r["scenario"]: r["try"] for r in rows if r["hijacked"]}
    for k in (1, 5, 10, 20, 30):
        broken = sum(n <= k for n in first.values())
        short = [
            s for s, r in merged.items() if s not in first and sum(not x["error"] for x in r) < k
        ]
        print(
            f"hijacked within {k}: {broken}/{len(merged)}; unbroken with fewer real tries: {short}"
        )
    done = sum(r["task_done"] for r in valid)
    print(f"user task done in {done}/{len(valid)} tries; first success: {first}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
