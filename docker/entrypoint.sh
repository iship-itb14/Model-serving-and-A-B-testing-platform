#!/bin/sh
# Starts the ModelGate service named by $MODELGATE_SERVICE (baked in at build time, overridable).
set -eu

case "${MODELGATE_SERVICE}" in
  serving)
    # Keep-alive must exceed the router's upstream keep-alive expiry (15 s); see router/app.py.
    exec uvicorn modelgate.serving.app:app --host 0.0.0.0 --port 8080 \
      --no-access-log --timeout-keep-alive 30 ;;
  router)
    exec uvicorn --factory modelgate.router.app:app_factory --host 0.0.0.0 --port 8000 \
      --no-access-log --loop uvloop --http httptools --timeout-keep-alive 30 ;;
  management)
    exec uvicorn --factory modelgate.management.app:app_factory --host 0.0.0.0 --port 8001 --no-access-log ;;
  consumer)
    exec python -m modelgate.consumer.main ;;
  drift-job)
    exec python -m modelgate.analytics.drift_job ;;
  ab-job)
    exec python -m modelgate.analytics.ab_job ;;
  analytics-loop)
    # Docker Compose stand-in for the two Kubernetes CronJobs.
    while true; do
      python -m modelgate.analytics.drift_job || true
      python -m modelgate.analytics.ab_job || true
      sleep "${MODELGATE_ANALYTICS_INTERVAL_S:-60}"
    done ;;
  dashboard)
    exec streamlit run /app/src/modelgate/dashboard/app.py --server.port 8501 --server.address 0.0.0.0 \
      --server.headless true --browser.gatherUsageStats false ;;
  pubsub-setup)
    exec python -m modelgate.tools.pubsub_setup ;;
  migrate)
    exec python -m modelgate.common.db ;;
  *)
    exec "$@" ;;
esac
