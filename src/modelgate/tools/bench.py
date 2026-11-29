"""Measure latency added by the router (success target: < 15 ms at p95).

Sends the same replay rows (a) through the router and (b) directly to the serving endpoint the
router would use, at the same concurrency, and reports p50/p95/p99 for both plus the router's own
in-process overhead from its Server-Timing header (total minus upstream time).

    python -m modelgate.tools.bench --router http://localhost:8000 --model churn \
        --direct http://127.0.0.1:PORT --n 3000 --concurrency 16

On GKE, run it from a pod in the cluster (or port-forward both Services) so that client network
latency does not dominate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

import httpx

from modelgate.tools.replay import load_rows


def pct(values: list[float], q: float) -> float:
    """Nearest-rank percentile."""
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


async def run(url: str, rows: list[dict], n: int, concurrency: int, server_timing: bool) -> dict:
    sem = asyncio.Semaphore(concurrency)
    lat: list[float] = []
    overhead: list[float] = []
    errors = 0
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=10, limits=limits) as client:
        # warm-up: open connections, load caches
        await asyncio.gather(*(client.post(url, json={"features": rows[i % len(rows)]}) for i in range(concurrency)))

        async def one(i: int) -> None:
            nonlocal errors
            async with sem:
                t0 = time.perf_counter()
                r = await client.post(url, json={"features": rows[i % len(rows)]})
                ms = (time.perf_counter() - t0) * 1000
                if r.status_code != 200:
                    errors += 1
                    return
                lat.append(ms)
                if server_timing:
                    for part in r.headers.get("server-timing", "").split(","):
                        if part.strip().startswith("router;dur="):
                            overhead.append(float(part.split("=", 1)[1]))

        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(n)))
        elapsed = time.perf_counter() - t0
    out = {"n": n, "errors": errors, "throughput_rps": round(n / elapsed, 1),
           "p50_ms": round(pct(lat, 0.50), 3), "p95_ms": round(pct(lat, 0.95), 3),
           "p99_ms": round(pct(lat, 0.99), 3), "mean_ms": round(statistics.fmean(lat), 3)}
    if overhead:
        out["router_internal_overhead_p50_ms"] = round(pct(overhead, 0.50), 3)
        out["router_internal_overhead_p95_ms"] = round(pct(overhead, 0.95), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", required=True)
    ap.add_argument("--direct", required=True, help="base URL of the serving endpoint the split routes to")
    ap.add_argument("--model", default="churn")
    ap.add_argument("--data", type=Path, default=Path("artifacts/replay_set.csv"))
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    rows, _ = load_rows(args.data, "Churn", ["customerID"])
    direct = asyncio.run(run(f"{args.direct}/predict", rows, args.n, args.concurrency, False))
    routed = asyncio.run(run(f"{args.router}/predict/{args.model}", rows, args.n, args.concurrency, True))
    report = {
        "direct_to_serving": direct,
        "through_router": routed,
        "added_latency_p50_ms": round(routed["p50_ms"] - direct["p50_ms"], 3),
        "added_latency_p95_ms": round(routed["p95_ms"] - direct["p95_ms"], 3),
        "target_p95_ms": 15,
    }
    report["pass"] = report["added_latency_p95_ms"] < 15 and routed.get("router_internal_overhead_p95_ms", 0) < 15
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
