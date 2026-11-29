#!/usr/bin/env bash
# Provision ModelGate's Google Cloud resources (run once). Idempotent where gcloud allows.
#
#   export PROJECT_ID=my-course-project REGION=us-central1 DB_PASSWORD='...'
#   ./infra/gcp/setup.sh
#
# Creates: GKE Autopilot cluster, Artifact Registry repo, Cloud SQL PostgreSQL (private IP),
# Memorystore Redis (Basic, 1 GB), GCS bucket, Pub/Sub topics/subscriptions with dead-lettering,
# and three least-privilege Google service accounts bound to Kubernetes SAs via Workload Identity.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${DB_PASSWORD:?set DB_PASSWORD (Cloud SQL user password)}"
REGION="${REGION:-us-central1}"
CLUSTER="${CLUSTER:-modelgate}"
SQL_INSTANCE="${SQL_INSTANCE:-modelgate-pg}"
REDIS_INSTANCE="${REDIS_INSTANCE:-modelgate-redis}"
BUCKET="${BUCKET:-${PROJECT_ID}-modelgate-models}"
REPO="${REPO:-modelgate}"
NS=modelgate

gcloud config set project "$PROJECT_ID" >/dev/null
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')

exists() { "$@" >/dev/null 2>&1; }

echo "==> Enabling APIs"
gcloud services enable container.googleapis.com sqladmin.googleapis.com redis.googleapis.com \
  pubsub.googleapis.com artifactregistry.googleapis.com servicenetworking.googleapis.com \
  storage.googleapis.com compute.googleapis.com

echo "==> Artifact Registry"
exists gcloud artifacts repositories describe "$REPO" --location "$REGION" || \
  gcloud artifacts repositories create "$REPO" --repository-format=docker --location "$REGION"

echo "==> Private services access (Cloud SQL private IP)"
exists gcloud compute addresses describe google-managed-services-default --global || \
  gcloud compute addresses create google-managed-services-default --global --purpose=VPC_PEERING \
    --prefix-length=16 --network=default
gcloud services vpc-peerings connect --service=servicenetworking.googleapis.com \
  --ranges=google-managed-services-default --network=default 2>/dev/null || \
gcloud services vpc-peerings update --service=servicenetworking.googleapis.com \
  --ranges=google-managed-services-default --network=default --force

echo "==> GKE Autopilot cluster (Workload Identity is on by default)"
exists gcloud container clusters describe "$CLUSTER" --region "$REGION" || \
  gcloud container clusters create-auto "$CLUSTER" --region "$REGION" --network default
gcloud container clusters get-credentials "$CLUSTER" --region "$REGION"

echo "==> Cloud SQL for PostgreSQL (smallest shared-core tier, private IP only)"
exists gcloud sql instances describe "$SQL_INSTANCE" || \
  gcloud sql instances create "$SQL_INSTANCE" --database-version=POSTGRES_16 --edition=ENTERPRISE \
    --tier=db-f1-micro --region "$REGION" --network=default --no-assign-ip --storage-size=10
exists gcloud sql databases describe modelgate --instance "$SQL_INSTANCE" || \
  gcloud sql databases create modelgate --instance "$SQL_INSTANCE"
if exists gcloud sql users describe modelgate --instance "$SQL_INSTANCE"; then
  gcloud sql users set-password modelgate --instance "$SQL_INSTANCE" --password "$DB_PASSWORD"
else
  gcloud sql users create modelgate --instance "$SQL_INSTANCE" --password "$DB_PASSWORD"
fi

echo "==> Memorystore for Redis (Basic tier, 1 GB)"
exists gcloud redis instances describe "$REDIS_INSTANCE" --region "$REGION" || \
  gcloud redis instances create "$REDIS_INSTANCE" --size=1 --region "$REGION" --tier=basic \
    --redis-version=redis_7_0 --network=default

echo "==> Cloud Storage bucket"
exists gcloud storage buckets describe "gs://$BUCKET" || \
  gcloud storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access

echo "==> Pub/Sub"
for t in prediction-logs feedback-logs modelgate-dead-letter; do
  exists gcloud pubsub topics describe "$t" || gcloud pubsub topics create "$t"
done
for pair in prediction-logs-consumer:prediction-logs feedback-logs-consumer:feedback-logs; do
  sub=${pair%%:*}; topic=${pair##*:}
  exists gcloud pubsub subscriptions describe "$sub" || \
    gcloud pubsub subscriptions create "$sub" --topic "$topic" --ack-deadline 60 \
      --dead-letter-topic modelgate-dead-letter --max-delivery-attempts 5 --message-retention-duration 7d
  # The Pub/Sub service agent must be able to forward to the DLQ and ack the source subscription.
  gcloud pubsub subscriptions add-iam-policy-binding "$sub" \
    --member "serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-pubsub.iam.gserviceaccount.com" \
    --role roles/pubsub.subscriber >/dev/null
done
gcloud pubsub topics add-iam-policy-binding modelgate-dead-letter \
  --member "serviceAccount:service-${PROJECT_NUMBER}@gcp-sa-pubsub.iam.gserviceaccount.com" \
  --role roles/pubsub.publisher >/dev/null
exists gcloud pubsub subscriptions describe dead-letter-inspect || \
  gcloud pubsub subscriptions create dead-letter-inspect --topic modelgate-dead-letter --message-retention-duration 7d

echo "==> Service accounts (Workload Identity)"
gsa() { echo "$1@${PROJECT_ID}.iam.gserviceaccount.com"; }
for sa in mg-management mg-serving mg-app; do
  exists gcloud iam service-accounts describe "$(gsa $sa)" || \
    gcloud iam service-accounts create "$sa" --display-name "ModelGate $sa"
done
# Storage: management writes model files, serving pods only read them.
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$(gsa mg-management)" --role roles/storage.objectAdmin >/dev/null
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$(gsa mg-serving)" --role roles/storage.objectViewer >/dev/null
# Pub/Sub: router publishes logs; consumer subscribes and publishes invalid messages to the DLQ.
for t in prediction-logs feedback-logs modelgate-dead-letter; do
  gcloud pubsub topics add-iam-policy-binding "$t" --member "serviceAccount:$(gsa mg-app)" \
    --role roles/pubsub.publisher >/dev/null
done
for s in prediction-logs-consumer feedback-logs-consumer; do
  gcloud pubsub subscriptions add-iam-policy-binding "$s" --member "serviceAccount:$(gsa mg-app)" \
    --role roles/pubsub.subscriber >/dev/null
done
# Bind each Kubernetes SA to its Google SA.
for pair in modelgate-management:mg-management modelgate-serving:mg-serving modelgate-app:mg-app; do
  ksa=${pair%%:*}; sa=${pair##*:}
  gcloud iam service-accounts add-iam-policy-binding "$(gsa $sa)" --role roles/iam.workloadIdentityUser \
    --member "serviceAccount:${PROJECT_ID}.svc.id.goog[${NS}/${ksa}]" >/dev/null
done

REDIS_HOST=$(gcloud redis instances describe "$REDIS_INSTANCE" --region "$REGION" --format='value(host)')
SQL_IP=$(gcloud sql instances describe "$SQL_INSTANCE" --format='value(ipAddresses[0].ipAddress)')
cat > infra/gcp/.env.generated <<EOF
PROJECT_ID=$PROJECT_ID
REGION=$REGION
REGISTRY=${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}
BUCKET=$BUCKET
REDIS_HOST=$REDIS_HOST
SQL_IP=$SQL_IP
EOF
echo "==> Done. Wrote infra/gcp/.env.generated; next run infra/gcp/deploy.sh"
