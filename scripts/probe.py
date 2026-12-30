"""
Probe a deployed API and keep a history of what actually happened.

    python scripts/probe.py check <base-url> <history.jsonl>
    python scripts/probe.py summary <history.jsonl>

Standard library only, so the scheduled job needs no install step.
"""

from __future__ import annotations
import json
import statistics
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Generous on purpose: a sleeping free-tier host can take a minute to wake.
TIMEOUT_S = 150


def _call(url: str, body: dict | None = None) -> tuple[dict, float]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        payload = json.load(response)
    return payload, round(time.perf_counter() - started, 3)


def check(base_url: str, history: Path) -> int:
    base = base_url.rstrip("/")
    record: dict = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "ok": False}
    try:
        # The first call absorbs any cold start, so the two timings stay separate.
        _, record["status_s"] = _call(f"{base}/api/status")
        report, record["evaluate_s"] = _call(f"{base}/api/evaluate",
                                             {"write_external": False})
        after = report["evaluation"]["after"]
        record.update(ok=True,
                      precision=after["precision"],
                      recall=after["recall"],
                      false_positive_rate=after["false_positive_rate"],
                      vector_health=report["freshness"]["overall_health"])
    except Exception as exc:  # every failure is a data point, so record it
        record["error"] = f"{type(exc).__name__}: {exc}"[:300]

    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record))
    return 0 if record["ok"] else 1


def summary(history: Path) -> int:
    rows = [json.loads(line) for line in
            history.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = [r for r in rows if r["ok"]]
    print(f"checks: {len(rows)}, failed: {len(rows) - len(passed)}")
    if rows:
        print(f"window: {rows[0]['at']} to {rows[-1]['at']}")
        print(f"success rate: {len(passed) / len(rows):.1%}")
    if passed:
        for key in ("status_s", "evaluate_s"):
            values = [r[key] for r in passed]
            print(f"{key}: median {statistics.median(values)}, max {max(values)}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "check":
        raise SystemExit(check(sys.argv[2], Path(sys.argv[3])))
    if len(sys.argv) == 3 and sys.argv[1] == "summary":
        raise SystemExit(summary(Path(sys.argv[2])))
    raise SystemExit(__doc__)
