"""ModelGate dashboard (Streamlit).

Shows, per model: per-version request volume, latency percentiles, accuracy with 95% confidence
intervals, the latest A/B verdict, and drift alerts; and lets the user change the traffic split live
(which calls ``PUT /models/{name}/split`` on the management API).

Run: ``streamlit run src/modelgate/dashboard/app.py``
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import altair as alt
import httpx
import pandas as pd
import psycopg
import streamlit as st

from modelgate.common.config import get_settings
from modelgate.dashboard import queries as q

st.set_page_config(page_title="ModelGate", layout="wide")
settings = get_settings()

WINDOWS = {"Last 15 minutes": timedelta(minutes=15), "Last hour": timedelta(hours=1),
           "Last 6 hours": timedelta(hours=6), "Last 24 hours": timedelta(days=1),
           "Last 7 days": timedelta(days=7)}


@st.cache_resource
def connection() -> psycopg.Connection:
    return psycopg.connect(settings.database_url, autocommit=True)


def conn() -> psycopg.Connection:
    c = connection()
    if c.closed or c.broken:
        connection.clear()
        c = connection()
    return c


st.title("ModelGate")
models_df = q.models(conn())
if models_df.empty:
    st.info("No models registered yet. Upload one with POST /models on the management API.")
    st.stop()

with st.sidebar:
    model = st.selectbox("Model", sorted(models_df["name"].unique()))
    window_label = st.selectbox("Time window", list(WINDOWS), index=1)
    if st.button("Refresh"):
        st.rerun()
since = datetime.now(UTC) - WINDOWS[window_label]
bucket = "minute" if WINDOWS[window_label] <= timedelta(hours=6) else "hour"

versions = models_df[models_df["name"] == model]
live_versions = versions[versions["status"] == "live"]["version"].tolist()
split = q.current_split(conn(), model)

# ---------------------------------------------------------------------------------------------
# Alerts first: drift and A/B verdict are the things that need action.
# ---------------------------------------------------------------------------------------------
drift = q.latest_drift(conn(), model)
if not drift.empty and drift["drifted"].any():
    bad = drift[drift["drifted"]]
    feats = ", ".join(sorted(set(bad["feature"])))
    st.error(f"Data drift detected (run at {bad['run_at'].iloc[0]:%Y-%m-%d %H:%M:%S} UTC): {feats}")

ab = q.latest_ab(conn(), model)
if not ab.empty:
    for _, r in ab.iterrows():
        msg = f"**A/B {r['version_a']} vs {r['version_b']}:** {r['verdict']}"
        if r["action"]:
            msg += f"  \nAction taken: {r['action']}"
        (st.success if r["significant"] else st.info)(msg)

# ---------------------------------------------------------------------------------------------
st.subheader("Versions and traffic split")
c1, c2 = st.columns([3, 2])
with c1:
    show = versions[["version", "format", "status", "deploy_seconds", "live_at", "status_detail"]].copy()
    show["weight %"] = show["version"].map(lambda v: split.get(v, 0))
    st.dataframe(show, hide_index=True, use_container_width=True)
with c2:
    if live_versions:
        with st.form("split"):
            st.caption("Weights in percent; must sum to 100. Applies to the very next request.")
            new = {v: st.number_input(v, 0, 100, int(split.get(v, 0)), step=1, key=f"w-{v}")
                   for v in live_versions}
            st.caption(f"Total: {sum(new.values())}")
            if st.form_submit_button("Apply split"):
                try:
                    resp = httpx.put(f"{settings.management_url}/models/{model}/split",
                                     json={"weights": new}, headers={"x-split-source": "dashboard"},
                                     timeout=10)
                    if resp.status_code == 200:
                        st.success(f"Split updated: {resp.json()['weights']}")
                    else:
                        st.error(f"HTTP {resp.status_code}: {resp.json().get('detail')}")
                except httpx.HTTPError as exc:
                    st.error(f"Management API unreachable: {exc}")
    else:
        st.warning("No live versions.")
with st.expander("Split history"):
    st.dataframe(q.split_history(conn(), model), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------------------------
st.subheader("Request volume")
vol = q.volume(conn(), model, since, bucket)
if vol.empty:
    st.caption("No predictions in this window.")
else:
    st.altair_chart(
        alt.Chart(vol).mark_line(point=True).encode(
            x=alt.X("t:T", title=None), y=alt.Y("requests:Q", title=f"requests per {bucket}"),
            color="version:N", tooltip=["t:T", "version:N", "requests:Q"]),
        use_container_width=True)
    totals = vol.groupby("version")["requests"].sum()
    share = (totals / totals.sum() * 100).round(2)
    st.caption("Observed share: " + ", ".join(f"{v} {s}%" for v, s in share.items())
               + " · configured: " + ", ".join(f"{v} {w}%" for v, w in split.items()))

# ---------------------------------------------------------------------------------------------
st.subheader("Latency")
lat = q.latency(conn(), model, since)
if not lat.empty:
    st.dataframe(lat.round(2), hide_index=True, use_container_width=True)
    lot = q.latency_over_time(conn(), model, since, bucket)
    st.altair_chart(
        alt.Chart(lot).mark_line().encode(x=alt.X("t:T", title=None), y=alt.Y("p95_ms:Q", title="p95 ms"),
                                          color="version:N"),
        use_container_width=True)

# ---------------------------------------------------------------------------------------------
st.subheader("Accuracy (labeled predictions)")
cov = q.label_coverage(conn(), model, since)
if not cov.empty:
    st.caption("Label coverage in window: " + ", ".join(
        f"{r.version}: {r.labeled}/{r.predictions}" for r in cov.itertuples()))
if ab.empty:
    st.caption("The A/B job has not produced results yet.")
else:
    rows = []
    for _, r in ab.iterrows():
        rows.append({"version": r["version_a"], "accuracy": r["accuracy_a"], "low": r["ci_low_a"],
                     "high": r["ci_high_a"], "n": r["n_a"]})
        rows.append({"version": r["version_b"], "accuracy": r["accuracy_b"], "low": r["ci_low_b"],
                     "high": r["ci_high_b"], "n": r["n_b"]})
    acc = pd.DataFrame(rows).drop_duplicates("version").dropna(subset=["accuracy"])
    if not acc.empty:
        base = alt.Chart(acc).encode(y=alt.Y("version:N", title=None))
        st.altair_chart(
            base.mark_rule(strokeWidth=2).encode(x=alt.X("low:Q", title="accuracy (95% Wilson CI)",
                                                         scale=alt.Scale(zero=False)), x2="high:Q")
            + base.mark_point(filled=True, size=90).encode(x="accuracy:Q", tooltip=["version", "accuracy", "n"]),
            use_container_width=True)
    with st.expander("A/B result history"):
        st.dataframe(q.ab_history(conn(), model, since), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------------------------
st.subheader("Input drift")
if drift.empty:
    st.caption("The drift job has not produced results yet (it needs enough recent predictions).")
else:
    st.dataframe(drift.round(4), hide_index=True, use_container_width=True)
    dot = q.drift_over_time(conn(), model, since)
    if not dot.empty:
        top = (dot.groupby("feature")["psi"].max().sort_values(ascending=False).head(6).index)
        st.altair_chart(
            alt.Chart(dot[dot["feature"].isin(top)]).mark_line(point=True).encode(
                x=alt.X("run_at:T", title=None), y=alt.Y("psi:Q", title="PSI"),
                color="feature:N", strokeDash="version:N"),
            use_container_width=True)
        st.caption("PSI ≥ 0.2 is treated as significant drift; 0.1-0.2 as moderate.")
