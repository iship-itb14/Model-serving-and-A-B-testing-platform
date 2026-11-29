"""Layer 4 load test: drive increasing request rates at the router and record latency percentiles.

    locust -f loadtest/locustfile.py --host http://ROUTER --headless \
        --users 200 --spawn-rate 10 --run-time 5m --csv results/load

Use a step load (LoadTestShape below, enabled with MODELGATE_STEP_LOAD=1) to find the knee of the
latency curve, and run once with the router HPA enabled and once with it pinned
(`kubectl -n modelgate scale deploy/modelgate-router --replicas=2` and delete the HPA) to compare.
Every request uses a real row from the replay set; ~20% of users also send feedback labels.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import pandas as pd
from locust import HttpUser, LoadTestShape, between, task

MODEL = os.environ.get("MODELGATE_MODEL", "churn")
DATA = Path(os.environ.get("MODELGATE_REPLAY", Path(__file__).resolve().parents[1] / "artifacts/replay_set.csv"))

_df = pd.read_csv(DATA)
_labels = _df["Churn"].astype(int).tolist()
_rows = [
    {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
    for r in _df.drop(columns=["Churn", "customerID"], errors="ignore").to_dict(orient="records")
]


class PredictUser(HttpUser):
    wait_time = between(0.05, 0.2)

    @task(10)
    def predict(self) -> None:
        i = random.randrange(len(_rows))
        with self.client.post(f"/predict/{MODEL}", json={"features": _rows[i]}, name="/predict",
                              catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            if random.random() < 0.2:
                self.client.post("/feedback", json={"request_id": resp.json()["request_id"],
                                                    "label": _labels[i]}, name="/feedback")


if os.environ.get("MODELGATE_STEP_LOAD") == "1":

    class StepLoad(LoadTestShape):
        """+25 users every 60 s up to 250 users, then stop."""

        step_users, step_time, max_users = 25, 60, 250

        def tick(self):
            t = self.get_run_time()
            users = (int(t // self.step_time) + 1) * self.step_users
            if users > self.max_users:
                return None
            return users, self.step_users
