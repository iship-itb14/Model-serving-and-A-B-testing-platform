#!/usr/bin/env bash
# Delete every resource setup.sh created (irreversible: model files, logs and results are lost).
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source infra/gcp/.env.generated
read -r -p "Delete ALL ModelGate resources in project ${PROJECT_ID}? Type the project id to confirm: " ans
[ "$ans" = "$PROJECT_ID" ] || { echo "aborted"; exit 1; }

gcloud container clusters delete "${CLUSTER:-modelgate}" --region "$REGION" --quiet || true
gcloud sql instances delete "${SQL_INSTANCE:-modelgate-pg}" --quiet || true
gcloud redis instances delete "${REDIS_INSTANCE:-modelgate-redis}" --region "$REGION" --quiet || true
for s in prediction-logs-consumer feedback-logs-consumer dead-letter-inspect; do
  gcloud pubsub subscriptions delete "$s" --quiet || true
done
for t in prediction-logs feedback-logs modelgate-dead-letter; do gcloud pubsub topics delete "$t" --quiet || true; done
gcloud storage rm -r "gs://${BUCKET}" --quiet || true
for sa in mg-management mg-serving mg-app; do
  gcloud iam service-accounts delete "${sa}@${PROJECT_ID}.iam.gserviceaccount.com" --quiet || true
done
gcloud artifacts repositories delete "${REPO:-modelgate}" --location "$REGION" --quiet || true
echo "done"
