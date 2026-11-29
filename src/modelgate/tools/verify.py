"""Check a replay run against the proposal's success metrics.

* log completeness: every successful request_id is in ``predictions`` (and every label in ``feedback``)
* split accuracy: observed share per version within ``--tolerance`` percentage points of the weights
* A/B verdict: the latest ``ab_results`` winner equals the model that is better offline

Usage:
    python -m modelgate.tools.verify --results replay_results.csv --model churn \
        --weights v1=50,v2=50 --offline artifacts/offline_report.json --wait 60
Exits non-zero if any requested check fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import psycopg

from modelgate.common.config import get_settings


def read_results(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        return list(csv.DictReader(f))


def check_completeness(dsn: str, request_ids: list[str], labeled_ids: list[str], wait_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + wait_s
    while True:
        with psycopg.connect(dsn) as conn:
            n_pred = conn.execute("SELECT count(*) FROM predictions WHERE request_id = ANY(%s::uuid[])",
                                  (request_ids,)).fetchone()[0]
            n_fb = conn.execute("SELECT count(*) FROM feedback WHERE request_id = ANY(%s::uuid[])",
                                (labeled_ids,)).fetchone()[0]
        if (n_pred == len(request_ids) and n_fb == len(labeled_ids)) or time.monotonic() > deadline:
            break
        time.sleep(1)
    return {"sent": len(request_ids), "in_predictions": n_pred, "labels_sent": len(labeled_ids),
            "in_feedback": n_fb, "pass": n_pred == len(request_ids) and n_fb == len(labeled_ids)}


def check_split(versions: list[str], weights: dict[str, int], tolerance_pp: float) -> dict[str, Any]:
    n = len(versions)
    observed = {v: 100.0 * versions.count(v) / n for v in sorted(set(versions) | set(weights))}
    dev = {v: round(observed.get(v, 0.0) - weights.get(v, 0), 3) for v in observed}
    worst = max(abs(d) for d in dev.values())
    return {"n": n, "configured": weights, "observed_pct": {k: round(v, 3) for k, v in observed.items()},
            "deviation_pp": dev, "max_abs_deviation_pp": round(worst, 3), "tolerance_pp": tolerance_pp,
            "pass": worst <= tolerance_pp}


def replay_accuracy(rows: list[dict[str, str]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        if r["status"] != "200":
            continue
        d = out.setdefault(r["version"], {"n": 0, "correct": 0})
        d["n"] += 1
        d["correct"] += int(r["prediction"] == r["label"])
    for d in out.values():
        d["accuracy"] = d["correct"] / d["n"]
    return out


def check_ab(dsn: str, model: str, offline: dict[str, dict[str, float]]) -> dict[str, Any]:
    with psycopg.connect(dsn) as conn:
        row = conn.execute(
            """SELECT version_a, version_b, accuracy_a, accuracy_b, p_value, significant, winner, verdict
               FROM ab_results WHERE model_name = %s ORDER BY run_at DESC, id DESC LIMIT 1""", (model,)).fetchone()
    if row is None:
        return {"pass": False, "error": "no ab_results rows"}
    va, vb, acc_a, acc_b, p, sig, winner, verdict = row
    offline_best = max((va, vb), key=lambda v: offline[v]["replay_accuracy"])
    return {"dashboard_verdict": verdict, "winner": winner, "significant": sig, "p_value": p,
            "online_accuracy": {va: acc_a, vb: acc_b},
            "offline_accuracy": {v: offline[v]["replay_accuracy"] for v in (va, vb)},
            "offline_best": offline_best, "pass": bool(sig) and winner == offline_best}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", default=None, help="e.g. v1=90,v2=10 (enables the split check)")
    ap.add_argument("--tolerance", type=float, default=2.0)
    ap.add_argument("--offline", type=Path, default=None, help="offline_report.json (enables the A/B check)")
    ap.add_argument("--wait", type=float, default=60.0, help="seconds to wait for logs to land")
    args = ap.parse_args()
    dsn = get_settings().database_url

    rows = read_results(args.results)
    ok_rows = [r for r in rows if r["status"] == "200" and r["request_id"]]
    report: dict[str, Any] = {"requests": len(rows), "ok": len(ok_rows)}
    labeled = [r["request_id"] for r in ok_rows if r.get("feedback_status") == "202"]
    report["log_completeness"] = check_completeness(dsn, [r["request_id"] for r in ok_rows], labeled, args.wait)
    if args.weights:
        weights = {k: int(v) for k, v in (p.split("=") for p in args.weights.split(","))}
        report["split"] = check_split([r["version"] for r in ok_rows], weights, args.tolerance)
    report["replay_accuracy"] = replay_accuracy(rows)
    if args.offline:
        report["ab"] = check_ab(dsn, args.model, json.loads(args.offline.read_text()))
    print(json.dumps(report, indent=2, default=str))
    checks = [v["pass"] for v in report.values() if isinstance(v, dict) and "pass" in v]
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
