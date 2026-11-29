"""Replay the labeled hold-out set through the router as "live traffic" (proposal Section 6, Layer 3).

Modes
-----
* default: every replay row once, in a seeded random order.
* ``--sample N``: N rows drawn *with replacement* (a bootstrap traffic generator). Each request is an
  independent draw from the replay population, which is what the z-test assumes; it lets an A/B run
  collect enough labeled samples for adequate power without inventing data.
* ``--drift-feature F --drift-factor 1.3 --drift-ramp R``: multiply numeric feature F by a factor that
  rises linearly from 1.0 to ``drift-factor`` over the first R requests (gradual drift), then stays.

After the predictions, true labels are sent to ``POST /feedback`` (unless ``--no-feedback``).
Writes one CSV row per request: request_id, version, prediction, label, latency.

Usage:
    python -m modelgate.tools.replay --router http://localhost:8000 --model churn \
        --data artifacts/replay_set.csv --rate 100 --out replay_results.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from modelgate.common.schemas import normalize_label


@dataclass
class ReplayRecord:
    index: int
    request_id: str | None
    version: str | None
    prediction: str | None
    label: str
    status: int
    client_latency_ms: float
    router_overhead_ms: float | None
    feedback_status: int | None = None
    error: str | None = None


def load_rows(path: Path, label_column: str, drop: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    df = pd.read_csv(path)
    labels = [normalize_label(v) for v in df[label_column].tolist()]
    feats = df.drop(columns=[label_column, *[c for c in drop if c in df.columns]])
    rows = []
    for rec in feats.to_dict(orient="records"):
        rows.append({k: (None if isinstance(v, float) and math.isnan(v) else
                         (v.item() if hasattr(v, "item") else v)) for k, v in rec.items()})
    return rows, labels


def plan(n_rows: int, sample: int | None, seed: int) -> list[int]:
    rng = random.Random(seed)
    if sample is None:
        order = list(range(n_rows))
        rng.shuffle(order)
        return order
    return [rng.randrange(n_rows) for _ in range(sample)]


def apply_drift(features: dict[str, Any], i: int, feature: str | None, factor: float, ramp: int) -> dict[str, Any]:
    if feature is None or factor == 1.0:
        return features
    progress = 1.0 if ramp <= 0 else min(1.0, (i + 1) / ramp)
    mult = 1.0 + (factor - 1.0) * progress
    out = dict(features)
    if isinstance(out.get(feature), int | float):
        out[feature] = float(out[feature]) * mult
    return out


def _overhead(resp: httpx.Response) -> float | None:
    st = resp.headers.get("server-timing", "")
    for part in st.split(","):
        part = part.strip()
        if part.startswith("router;dur="):
            return float(part.split("=", 1)[1])
    return None


async def replay(
    router: str,
    model: str,
    rows: list[dict[str, Any]],
    labels: list[str],
    order: list[int],
    rate: float = 0.0,
    concurrency: int = 32,
    feedback: bool = True,
    drift_feature: str | None = None,
    drift_factor: float = 1.0,
    drift_ramp: int = 0,
    drift_offset: int = 0,
    timeout_s: float = 10.0,
) -> list[ReplayRecord]:
    """Send ``order`` rows to the router; ``rate`` = requests/second (0 = as fast as concurrency allows).

    ``drift_offset`` shifts the position on the drift ramp, so successive calls continue one ramp.
    """
    sem = asyncio.Semaphore(concurrency)
    records: list[ReplayRecord | None] = [None] * len(order)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=router, timeout=timeout_s, limits=limits) as client:
        t_start = time.perf_counter()

        async def one(i: int, row_idx: int) -> None:
            if rate > 0:
                delay = t_start + i / rate - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
            async with sem:
                feats = apply_drift(rows[row_idx], i + drift_offset, drift_feature, drift_factor, drift_ramp)
                t0 = time.perf_counter()
                try:
                    resp = await client.post(f"/predict/{model}", json={"features": feats})
                    ms = (time.perf_counter() - t0) * 1000
                    body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    records[i] = ReplayRecord(i, body.get("request_id"), body.get("version"),
                                              body.get("prediction"), labels[row_idx], resp.status_code, ms,
                                              _overhead(resp),
                                              error=None if resp.status_code == 200 else str(body.get("detail")))
                except httpx.HTTPError as exc:
                    records[i] = ReplayRecord(i, None, None, None, labels[row_idx], 0,
                                              (time.perf_counter() - t0) * 1000, None,
                                              error=f"{exc.__class__.__name__}: {exc}")

        await asyncio.gather(*(one(i, r) for i, r in enumerate(order)))
        done = [r for r in records if r is not None]

        if feedback:
            async def fb(rec: ReplayRecord) -> None:
                async with sem:
                    for attempt in range(3):
                        try:
                            resp = await client.post("/feedback", json={"request_id": rec.request_id,
                                                                        "label": rec.label})
                            rec.feedback_status = resp.status_code
                            if resp.status_code == 202:
                                return
                        except httpx.HTTPError:
                            rec.feedback_status = 0
                        await asyncio.sleep(0.2 * (attempt + 1))

            await asyncio.gather(*(fb(r) for r in done if r.status == 200 and r.request_id))
    return done


def write_csv(records: list[ReplayRecord], path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=Path("artifacts/replay_set.csv"))
    ap.add_argument("--label-column", default="Churn")
    ap.add_argument("--drop", default="customerID", help="comma-separated non-feature columns")
    ap.add_argument("--rate", type=float, default=50.0, help="requests per second (0 = unthrottled)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--sample", type=int, default=None, help="draw N rows with replacement")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-feedback", action="store_true")
    ap.add_argument("--drift-feature", default=None)
    ap.add_argument("--drift-factor", type=float, default=1.0)
    ap.add_argument("--drift-ramp", type=int, default=0, help="requests over which drift ramps up")
    ap.add_argument("--out", type=Path, default=Path("replay_results.csv"))
    args = ap.parse_args()

    rows, labels = load_rows(args.data, args.label_column, [c for c in args.drop.split(",") if c])
    order = plan(len(rows), args.sample, args.seed)
    t0 = time.perf_counter()
    records = asyncio.run(replay(args.router, args.model, rows, labels, order, rate=args.rate,
                                 concurrency=args.concurrency, feedback=not args.no_feedback,
                                 drift_feature=args.drift_feature, drift_factor=args.drift_factor,
                                 drift_ramp=args.drift_ramp))
    elapsed = time.perf_counter() - t0
    write_csv(records, args.out)
    ok = sum(r.status == 200 for r in records)
    by_version: dict[str, int] = {}
    for r in records:
        if r.version:
            by_version[r.version] = by_version.get(r.version, 0) + 1
    print(f"sent {len(records)} requests in {elapsed:.1f}s; {ok} OK; by version: {by_version}; "
          f"results -> {args.out}")


if __name__ == "__main__":
    main()
