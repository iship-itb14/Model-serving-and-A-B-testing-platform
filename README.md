# ModelGate: a model serving and A/B testing platform

[![ci](https://github.com/iship-itb14/Model-serving-and-A-B-testing-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/iship-itb14/Model-serving-and-A-B-testing-platform/actions/workflows/ci.yml)

ModelGate lets a data scientist upload a trained model (scikit-learn, XGBoost or ONNX), deploy it
behind one stable prediction URL, run several versions side by side with a live-adjustable traffic
split, log every prediction, and see per-version volume, latency, accuracy with a significance
test, and input-drift alerts. It runs on Google Kubernetes Engine (Autopilot) with Cloud SQL,
Memorystore, Pub/Sub and Cloud Storage.

**Team:** Sejal Hukare (platform: serving, routing, Kubernetes) · Ishita Pawar (data: logging
pipeline, analytics, dashboard). CSCI 5253, CU Boulder.

---

## Contents
1. [Architecture](#1-architecture)
2. [Repository layout](#2-repository-layout)
3. [Running it](#3-running-it)
4. [Using it (API walkthrough)](#4-using-it)
5. [Testing (the four layers)](#5-testing)
6. [Results against the success metrics](#6-results)
7. [Design decisions and deviations from the proposal](#7-design-decisions-and-deviations-from-the-proposal)
8. [Limitations and what still needs verifying on GCP](#8-limitations-and-what-still-needs-verifying-on-gcp)
9. [Data](#9-data)

---

## 1. Architecture

```mermaid
flowchart LR
    C[Client / replay script] -- "POST /predict/{model}<br/>POST /feedback" --> R[Router]
    R -- "1 round trip (Lua):<br/>split + counter + endpoints" --> K[(Redis<br/>Memorystore)]
    R -- forward --> S1[Serving pod v1]
    R -- forward --> S2[Serving pod v2]
    S1 & S2 -- "download model at start" --> G[(Cloud Storage)]
    R -. "publish after response" .-> P{{Pub/Sub<br/>prediction-logs / feedback-logs}}
    P --> LC[Log consumer]
    LC -- "insert, then ack" --> DB[(PostgreSQL<br/>Cloud SQL)]
    LC -. invalid .-> DLQ{{dead-letter topic}}
    M[Management API] -- "Deployments + Services" --> S1 & S2
    M -- write --> K
    M -- "models, baselines, splits" --> DB
    M -- "model files" --> G
    J[Drift + A/B CronJobs] -- read/write --> DB
    J -. auto-rollback .-> M
    D[Streamlit dashboard] -- read --> DB
    D -- "PUT split" --> M
    DS[Data scientist] -- "upload, deploy" --> M
```

Only the router, Redis and one serving pod are on the request path. Logging is asynchronous and
never blocks a response.

**The three flows** from the project proposal map to the code like this:

| Flow | Where |
|---|---|
| A. Deploy: upload → GCS + `models` row + baselines → K8s Deployment/Service → readiness → Redis endpoint → `live` | `management/service.py` (`register`, `request_deploy`, `_deploy_worker`), `management/deployer.py` |
| B. Predict: Redis split → weighted choice → forward → respond with `request_id` → publish log | `router/app.py`, `router/selection.py`, `common/keys.py` (`ROUTE_LUA`) |
| C. Analyze: consumer validates and inserts, then acks; `/feedback` labels; drift job (KS / χ² / PSI); A/B job (z-test); dashboard | `consumer/processor.py`, `analytics/*.py`, `dashboard/*.py` |

**The seven datacenter components** the course asks for: RPC/REST (FastAPI everywhere, httpx between
router and pods) · containers (one Deployment per model version on GKE) · message queue (Pub/Sub) ·
message encoding (versioned Pydantic JSON schema, `common/schemas.py`) · database (PostgreSQL) ·
key-value store (Redis) · storage service (Cloud Storage).

## 2. Repository layout

```
src/modelgate/
  common/      config, JSON logging, message schemas, storage (gs:// | file://), DB + migrations,
               Pub/Sub wrappers, Redis keys + routing Lua script, shared binning for drift
  serving/     generic serving container: loader for sklearn / xgboost / onnx + FastAPI app
  router/      hot path (app.py) and version selection (selection.py)
  management/  REST API, registry/reconciliation (service.py), K8s + local deployers
  consumer/    Pub/Sub -> PostgreSQL log consumer with batching, idempotency and dead-lettering
  analytics/   drift statistics + job, A/B statistics + job (with optional auto-rollback)
  dashboard/   Streamlit app + SQL queries
  tools/       replay (Layer 3 traffic), verify (success checks), bench (router overhead),
               dev_stack (no-Docker local run), pubsub_setup (emulator topics)
scripts/train_models.py   trains v1 (logistic regression) and v2 (XGBoost) on Telco churn
loadtest/locustfile.py    Layer 4 load test
tests/                    unit/ (Layer 1), component/ (Layer 2), e2e/ (Layer 3)
docker/                   one parameterized Dockerfile + entrypoint for every service
docker-compose.yml        local environment mirroring the cluster (Pub/Sub emulator included)
k8s/                      GKE manifests (kustomize)
infra/gcp/                setup.sh, deploy.sh, pause.sh (scale to zero), teardown.sh
.github/workflows/        ci.yml (tests), build.yml (images -> Artifact Registry)
data/telco_churn.csv      IBM Telco Customer Churn, 7,043 rows (the source of the Kaggle dataset)
```

Ownership split for the report: Sejal owns `serving/`, `router/`, `management/`, `k8s/`,
`infra/`, `docker/`; Ishita owns `consumer/`, `analytics/`, `dashboard/`, `tools/replay.py`,
`tools/verify.py`. The shared contracts are `common/schemas.py` (queue messages) and the
REST API below.

## 3. Running it

**Prerequisites:** Python 3.11+ (images use 3.12), Docker Desktop, and on macOS the OpenMP
runtime XGBoost needs: `brew install libomp`. All Python dependencies are declared in
`pyproject.toml`, grouped per service (`pip install -e ".[dev]"` installs everything).

On macOS zsh, pasted lines containing `# comments` fail unless you run
`setopt interactivecomments` (add it to `~/.zshrc` to make it permanent).

**Quick start** (the Makefile wraps the commands below):

```bash
make install        # pip install -e ".[dev]"
make train          # trains v1 and v2 into artifacts/
docker compose up -d postgres redis
make test           # lint + unit + component + e2e
make up             # full local stack (section 3b)
```

### 3a. Tests (fastest way to see everything work)

```bash
pip install -e ".[dev]"
python scripts/train_models.py               # ~10 s; writes artifacts/
docker compose up -d postgres redis          # stand-ins for Cloud SQL and Memorystore
pytest tests/unit                            # Layer 1, ~5 s
pytest tests/component                       # Layer 2, ~1 min
pytest tests/e2e                             # Layer 3, ~5 min (replays ~20k requests)
```

Component and e2e tests create and drop their own throwaway database. Override the targets with
`MODELGATE_TEST_PG_ADMIN_URL` and `MODELGATE_TEST_REDIS_URL` if needed.

### 3b. Full local stack (Docker Compose, mirrors the cluster)

```bash
docker compose up -d --build
# router :8000, management API :8001, dashboard http://localhost:8501
```

PostgreSQL, Redis and the **Pub/Sub emulator** replace Cloud SQL, Memorystore and Pub/Sub. Model
files go to a shared volume (`file://`) instead of GCS. The management API starts serving versions
as processes inside its container instead of Kubernetes Deployments; it is the same serving code.

### 3c. Without Docker

```bash
python -m modelgate.tools.dev_stack    # needs local PostgreSQL + Redis (MODELGATE_DATABASE_URL / _REDIS_URL)
streamlit run src/modelgate/dashboard/app.py
```

This uses an in-memory bus instead of Pub/Sub and is for development only (no delivery guarantees).

### 3d. Google Cloud (GKE Autopilot)

```bash
export PROJECT_ID=<your-project> REGION=us-central1 DB_PASSWORD='<choose one>'
./infra/gcp/setup.sh       # once: cluster, Cloud SQL, Memorystore, bucket, Pub/Sub + DLQ, IAM / Workload Identity
./infra/gcp/deploy.sh      # build + push images, apply k8s/
./infra/gcp/pause.sh pause # between work sessions: all pods to 0, CronJobs suspended, Cloud SQL stopped
./infra/gcp/pause.sh resume
```

The management API and dashboard are internal (ClusterIP). Reach them with
`kubectl -n modelgate port-forward svc/modelgate-management 8001` and
`kubectl -n modelgate port-forward svc/modelgate-dashboard 8501`. The router is public through the
GKE Ingress. Memorystore cannot be paused, so delete it with `teardown.sh` for long breaks.

## 4. Using it

```bash
MG=http://localhost:8001; ROUTER=http://localhost:8000

# Flow A: upload and deploy two versions
curl -F name=churn -F version=v1 -F format=sklearn -F label_column=Churn \
     -F model_file=@artifacts/churn_v1.joblib -F training_sample=@artifacts/training_sample.csv $MG/models
curl -F name=churn -F version=v2 -F format=sklearn -F label_column=Churn \
     -F model_file=@artifacts/churn_v2.joblib -F training_sample=@artifacts/training_sample.csv $MG/models
curl -X POST $MG/models/churn/versions/v1/deploy     # 202; poll GET $MG/models/churn/versions/v1 until "live"
curl -X POST $MG/models/churn/versions/v2/deploy     # joins at 0% traffic

# Split traffic 90/10, live, without redeploying
curl -X PUT $MG/models/churn/split -H 'content-type: application/json' -d '{"weights":{"v1":90,"v2":10}}'

# Flow B: predict, then send the true label later
curl -X POST $ROUTER/predict/churn -H 'content-type: application/json' \
     -d '{"features":{"tenure":2,"MonthlyCharges":85.0,"TotalCharges":170.0,"gender":"Female","SeniorCitizen":"No","Partner":"No","Dependents":"No","PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check"}}'
# -> e.g. {"request_id":"...","model":"churn","version":"v1","prediction":"1","probabilities":{"0":0.33,"1":0.67},"latency_ms":8.1}
curl -X POST $ROUTER/feedback -H 'content-type: application/json' -d '{"request_id":"<id>","label":1}'

# Layer 3 replay + automatic checks
python -m modelgate.tools.replay --router $ROUTER --model churn --sample 17000 --rate 0 --out results.csv
python -m modelgate.analytics.ab_job
python -m modelgate.tools.verify --results results.csv --model churn --weights v1=90,v2=10 \
       --offline artifacts/offline_report.json
```

ONNX upload: `-F format=onnx -F classes=0,1 -F model_file=@artifacts/churn_v1.onnx`. Native
XGBoost: `-F format=xgboost` with a `Booster.save_model(...json)` file (numeric features only).

### API reference

| Service | Method & path | Purpose |
|---|---|---|
| Router | `POST /predict/{model}` | `{"features": {...}}` → prediction, probabilities, `request_id`, version. Optional `X-Entity-ID` header for sticky per-user assignment. `Server-Timing` header gives the router's own time vs. upstream time. |
| Router | `POST /feedback` | `{"request_id", "label"}` → 202 once Pub/Sub has accepted it |
| Router | `GET /health`, `/health/ready`, `/metrics` | liveness, readiness (Redis reachable), counters |
| Management | `POST /models` | multipart: `name`, `format` (`sklearn`\|`xgboost`\|`onnx`), `model_file`, `training_sample` (CSV); optional `version` (default `vN+1`), `label_column`, `feature_names`, `classes`, `categorical_features` |
| Management | `GET /models`, `GET /models/{name}`, `GET /models/{name}/versions/{v}` | versions, statuses (`registered` → `deploying` → `live` / `failed` → `stopped`), deploy time, current split |
| Management | `POST /models/{name}/versions/{v}/deploy` | 202; the deploy runs in the background |
| Management | `DELETE /models/{name}/versions/{v}/deploy` | stop a version (refused while it still has traffic) |
| Management | `GET`/`PUT /models/{name}/split` | weights are integers summing to 100; only live versions may get traffic |
| Serving | `POST /predict`, `GET /metadata`, `/health`, `/health/ready` | internal, called by the router |

### Queue message schema (v1)

```json
{"schema_version": 1, "type": "prediction", "request_id": "uuid", "model": "churn", "version": "v1",
 "features": {"tenure": 2, "Contract": "Month-to-month"}, "prediction": "1",
 "probabilities": {"0": 0.33, "1": 0.67}, "latency_ms": 8.1, "upstream_latency_ms": 7.4,
 "timestamp": "2026-11-27T07:00:00+00:00"}
{"schema_version": 1, "type": "feedback", "request_id": "uuid", "label": "1", "timestamp": "..."}
```

Unknown fields, unknown `schema_version`, naive timestamps and non-finite numbers are rejected,
and the consumer dead-letters such messages. Labels are canonicalized (`1`, `1.0`, `"1"` all
become `"1"`) so accuracy does not depend on how a client typed the label.

## 5. Testing

| Proposal layer | What | Where |
|---|---|---|
| 1. Unit (pytest) | version selection (weights, 0% never chosen, exact blocks, sticky); schema validation; model loading for all three formats including ONNX-vs-sklearn parity on 300 real rows; drift statistics on synthetic distributions with known answers; z-test and Wilson CI against hand-computed values and statsmodels; power calculation (checked by Monte Carlo); K8s deployer against mocked APIs | `tests/unit` (94 tests) |
| 2. Component with stand-ins | consumer with fake Pub/Sub + real PostgreSQL (ack-after-commit, duplicates, dead-letter, DB outage, consumer killed before commit); management API with real serving processes (upload validation, lifecycle, failed deploys, self-test, Redis-flush recovery, crashed-pod healing); router with real Redis + serving (logging, live split change, 1,000-request split, error paths, retry, sticky) | `tests/component` (26 tests) |
| 3. End-to-end replay | full platform; replay set as live traffic + feedback; checks log completeness, split, A/B verdict vs offline, drift detection + no false alarms, auto-rollback | `tests/e2e` (6 tests) |
| 4. Load and failure | Locust step load; router-overhead benchmark; serving process killed under load | `loadtest/`, `modelgate.tools.bench` |

## 6. Results

Measured locally on a single 2-vCPU Linux machine running every component (client, router,
serving processes, PostgreSQL, Redis) at once. GKE numbers are still to come (§8). Full numbers are in
[`docs/RESULTS.md`](docs/RESULTS.md).

| Success metric (proposal) | Target | Measured locally | Status |
|---|---|---|---|
| Deploy time, API call → first successful prediction | < 60 s | 1.35 s (v1), 1.37 s (v2) | Met locally; **re-measure on GKE** (§8) |
| Latency added by the router | < 15 ms p95 | 2.8 ms p95 added end-to-end at concurrency 1; router's own time ≤ 2.5 ms p95 at every load level | Met for the router itself. At concurrency 16 end-to-end p95 rises 26 ms, but that is queueing at the single saturated serving process, not router work ([details](docs/RESULTS.md#router-overhead-3000-requests-per-row-same-payloads-direct-vs-through-the-router)) |
| Traffic split accuracy over 1,000 requests | within 2% | exactly 900/100 in 3 of 3 runs at 90/10; 8,500/8,500 at 50/50 | Met (exact by construction, §7.1) |
| Prediction logs reaching the database | 100% | 17,000 / 17,000 predictions and 17,000 / 17,000 labels; no duplicates | Met (with the fake bus; see §8) |
| Injected drift detected | within 3 runs | flagged on run **1** (PSI 0.27 → 0.98 → 1.23); 0 false alarms on clean traffic | Met |
| A/B test identifies the better model on a labeled replay set | correct | v1 > v2, p = 1.8×10⁻⁸; online 81.0% vs 77.5%, offline 80.8% vs 77.7% | Met |

Offline, on the 2,113-row hold-out: v1 (logistic regression) 80.8% accuracy / 0.845 AUC;
v2 (XGBoost, 400 trees, depth 6) 77.7% / 0.816. The deeper XGBoost overfits this small tabular
dataset, which makes it a realistic "new version is worse" scenario for the A/B test and the
rollback feature.

### Dashboard

Local Docker Compose run: 17,000 labeled requests at a 50/50 split, then the A/B and drift jobs.

![A/B verdict, versions and live split editor](docs/images/overview.png)
![Request volume and latency per version](docs/images/volume-latency.png)
![Accuracy with 95% Wilson intervals, and per-feature drift tests](docs/images/accuracy-drift.png)
![PSI per feature over successive drift-job runs](docs/images/drift-psi.png)

The drift table shows the decision rule at work. With 17,000 rows, chi-square flags
`StreamingTV` (p ≈ 0) even though its distribution barely moved (PSI 0.005), so the
feature is correctly *not* marked as drifted. On this laptop every service shares one CPU,
so latency here is dominated by queueing, not model or router time.

## 7. Design decisions and deviations from the proposal

Each change below fixes a problem found while building and testing against the proposal's targets.

1. **Block randomization instead of independent weighted random choice.** With independent draws,
   a 90/10 split over 1,000 requests has a standard deviation of 0.95 points on the v2 share, so
   the "within 2%" target fails about 3.5% of the time. The component test caught a 920/80 run.
   The router now numbers requests with a shared Redis counter and assigns each block of 100 using
   a pseudo-random permutation of the weight slots (permuted-block randomization, as in clinical
   trials). Every aligned block of 100 matches the weights exactly, assignment stays unpredictable
   and independent of request content (so the A/B estimate is unbiased), and it holds across router
   replicas. `MODELGATE_ROUTING_STRATEGY=random` restores the original behaviour.
2. **One Redis round trip per request.** A Lua script reads the split, bumps the counter and returns
   all endpoints at once, where the proposal's design needed two sequential calls.
3. **PostgreSQL is the source of truth and Redis is a cache.** Memorystore Basic has no replica, and
   unless RDB snapshots are turned on (they are off by default) a restart or maintenance event
   empties it, which would silently break routing. Splits are stored in `split_changes`, and a
   reconcile loop (every 30 s and at startup) rewrites Redis, re-registers endpoints, resumes
   interrupted deploys, and redeploys versions whose pods vanished. Tested by flushing Redis and by
   killing serving processes.
4. **Version status starts as `registered`, not `deploying`.** The proposal set `deploying` at upload
   time; a separate state makes "uploaded but never deployed" distinguishable in the dashboard.
5. **Separate `feedback-logs` topic.** Feedback flows through Pub/Sub like predictions ("the same
   way"), on its own topic. It has no foreign key to `predictions`, because a label can arrive
   before its prediction row; the consumer test covers that case.
6. **A/B experiments are sized with a power calculation.** At 3,000 requests per arm the z-test has
   only 87% power for the real 3.2-point gap, and the first e2e run missed it. `required_sample_size()`
   sizes the replay for 99.9% power (≈8,300 labeled requests per arm), drawn with replacement from the
   replay set (`--sample`), which gives independent draws from the same population. Each comparison
   only counts predictions made while both versions were live, so it is not confounded by time.
7. **Drift decision rule.** A feature is flagged when PSI ≥ 0.2, or when its test is significant after
   Bonferroni correction across features *and* PSI ≥ 0.1. With thousands of rows, raw KS or χ²
   p-values flag trivial shifts, and testing about 20 features every five minutes multiplies false
   alarms. The rule produced zero false alarms on clean traffic in every run.
8. **Auto-rollback uses a stricter alpha (0.01).** The A/B job re-tests every five minutes
   ("peeking"), which inflates false positives, so automatic action requires stronger evidence than
   the dashboard verdict. Rollback is off by default (`MODELGATE_AUTO_ROLLBACK`).
9. **Serving pods bound inference to their CPU quota and keep health probes off the worker pool.**
   Without this, 16 concurrent requests cut throughput from about 130 to 76 req/s through GIL
   contention, and a burst could starve the liveness probe and get the pod restarted.
10. **Keep-alive ordering and one retry.** The e2e test hit a `ReadError` on a pooled connection
    that the serving process closed while the router reused it. The router now retires idle
    connections (15 s) before the server does (30 s) and retries once on transport errors.
    Predictions are pure functions of the input, so a retry is safe.
11. **Endpoints are ClusterIPs, not DNS names**, which avoids Kubernetes DNS search-path lookups on
    new connections. Reconciliation refreshes them if a Service is ever recreated.
12. **Self-test before ready.** A serving pod predicts on a training row before reporting ready,
    so a model with the wrong feature list fails its deploy instead of failing live traffic.
13. **Optional per-version autoscaling** (`MODELGATE_SERVING_MAX_REPLICAS`), for the proposal's
    "with and without the Kubernetes autoscaler" load test.

## 8. Limitations and what still needs verifying on GCP

So far everything has been run locally, without Docker, the real Pub/Sub emulator, or a GCP
project. That leaves:

* **Not yet run end to end:** building the Docker images, `docker compose up`, the real Pub/Sub client
  path (`common/queue.py`), `KubernetesDeployer` against a real cluster (its logic is unit-tested
  against mocked APIs, and its generated manifests pass `kubeconform`), and the `infra/gcp` scripts
  (all pass `shellcheck`; `k8s/` builds with kustomize and passes strict `kubeconform` validation).
  In tests, Pub/Sub is replaced by an in-process fake with the same at-least-once and redelivery
  semantics. Next steps: `docker compose up --build`, then `infra/gcp/setup.sh`.
* **Deploy time on Autopilot:** if no node has room, Autopilot provisions one first, which can take
  1–2 minutes and miss the 60 s target. Measure it on GKE. Mitigations: keep the cluster warm with
  a low-priority placeholder pod, or pre-pull the serving image.
* **Latency numbers are from one 2-vCPU machine** shared by client, router and serving. On GKE,
  run `python -m modelgate.tools.bench` from a pod inside the cluster.
* **Serving restarts:** with one replica per version, a crashed pod returns 503 for a few seconds
  until Kubernetes restarts it (7 s locally, through reconciliation). Set
  `MODELGATE_SERVING_MIN_REPLICAS=2` for zero-downtime failover.
* **Security:** `sklearn` uploads are pickles, which run code when loaded, so only trusted users
  should have management-API access. The management API and dashboard have no authentication and
  are exposed only inside the cluster. The router is public; add Cloud Armor or IAP if needed.
* **Redis Cluster:** the routing Lua script builds endpoint key names dynamically. That is fine on
  standalone Memorystore, but not valid on Redis Cluster.

## 9. Data

`data/telco_churn.csv` is IBM's Telco Customer Churn sample dataset (7,043 customers), the same data
published on Kaggle as "Telco Customer Churn". It is used only to train the two demo models.
