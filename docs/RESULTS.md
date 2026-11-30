# Measured results

Environment: one 2-vCPU Linux machine running the client, router, serving processes, PostgreSQL 16
and Redis 7 together (`python -m modelgate.tools.dev_stack`). Every number below comes from the CLI
tools in this repo; running them writes raw outputs to `results/` (gitignored, so not committed).

## Models (offline, 2,113-row labeled hold-out)

| Version | Model | Accuracy | ROC AUC |
|---|---|---|---|
| v1 | logistic regression (scaled numerics + one-hot) | 0.8083 | 0.8447 |
| v2 | XGBoost, 400 trees, depth 6 (one-hot, unscaled numerics) | 0.7766 | 0.8161 |

## Deploy time (API call to first successful prediction through the router)

v1: 1.35 s (live after 1.29 s) · v2: 1.37 s (live after 1.29 s), local process deployer.

## A/B replay (50/50, 17,000 bootstrap requests, all labeled)

* Requests OK: 17,000 / 17,000
* Log completeness: predictions 17,000 / 17,000, labels 17,000 / 17,000
* Split: observed {'v1': 50.0, 'v2': 50.0}, max deviation 0.0 pp
* Online accuracy: v1 0.8099 (n=8500), v2 0.7748 (n=8500)
* Dashboard verdict: "v1 is significantly more accurate than v2 (p=1.754e-08)", matches the offline best (v1)

## Traffic split, 90/10 over 1,000 requests

Three independent runs: 900 / 100, 900 / 100, 900 / 100 (0.0 pp deviation), 1,000 / 1,000 logged each time.

## Drift (MonthlyCharges ramped x1.0 to x1.3 over 1,000 requests; one drift-job run per chunk)

| Run | Traffic | MonthlyCharges PSI | KS p-value | Flagged | Other features flagged |
|---|---|---|---|---|---|
| 0 | 500 clean | 0.028 | 0.25 | no | none |
| 1 | requests 0-399 of ramp | 0.273 | 3.3e-4 | **yes** | none |
| 2 | requests 400-799 | 0.984 | 1.8e-15 | yes | none |
| 3 | requests 800-1199 | 1.231 | 1.7e-22 | yes | none |

The e2e test additionally runs three clean 400-request windows (no alerts) before the ramp.

## Router overhead (3,000 requests per row, same payloads direct vs. through the router)

| Concurrency | Direct p50 / p95 (ms) | Via router p50 / p95 (ms) | Added p95 (ms) | Router-internal p95 (ms) | Throughput direct / router (rps) |
|---|---|---|---|---|---|
| 1 | 8.08 / 9.96 | 9.63 / 12.80 | +2.83 | 0.61 | 122.6 / 101.1 |
| 4 | 39.54 / 61.63 | 36.13 / 56.80 | -4.83 | 2.52 | 98.0 / 106.4 |
| 16 | 156.27 / 279.12 | 157.80 / 305.08 | +25.96 | 2.23 | 101.1 / 100.0 |

At concurrency 1 (unsaturated) the router adds 2.8 ms at p95. From concurrency 4 up, the single
serving process is saturated (~100 req/s on this shared 2-vCPU box), so end-to-end latency is
queueing and the direct-vs-router difference is noise (even negative at c=4). The router's own
processing time (`Server-Timing`) stays at or below 2.5 ms p95 at every load.

## Load and failure

* Locust, 20 users, 30 s: 3,062 predictions + 634 feedback posts, 0 failures; throughput capped by
  the single serving process (~100 req/s).
* Serving process for v1 killed with SIGKILL under a 10-user load: the router failed fast (503 in
  about 1 ms, no hung requests) and the management reconcile loop redeployed v1, which served again
  after **7 s**. On GKE the kubelet restarts the container; with 2 replicas per version the Service
  routes around the dead pod and the router's one retry covers in-flight requests.
* Consumer killed before commit / database outage: covered by component tests. Nothing is acked
  before commit, redelivery fills the gap, and duplicates are absorbed by the primary key.
