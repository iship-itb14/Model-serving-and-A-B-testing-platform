#!/usr/bin/env bash
# Stop spending credits between work sessions ("scale to zero"), or resume.
#
#   ./infra/gcp/pause.sh pause
#   ./infra/gcp/pause.sh resume
#
# Pause: scales every Deployment in the namespace (including serving versions) to 0, suspends the
# CronJobs, and stops the Cloud SQL instance. Autopilot bills per pod, so no pods = no compute cost.
# NOT paused: Memorystore (it cannot be stopped; delete it with teardown.sh if the break is long)
# and the Ingress load balancer's forwarding rule.
# Resume: the management API's reconcile loop restores Redis keys after it starts.
set -euo pipefail
cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source infra/gcp/.env.generated
SQL_INSTANCE="${SQL_INSTANCE:-modelgate-pg}"
NS=modelgate

case "${1:-}" in
  pause)
    kubectl -n $NS get deploy -o name | while read -r d; do
      kubectl -n $NS annotate "$d" modelgate/paused-replicas="$(kubectl -n $NS get "$d" -o jsonpath='{.spec.replicas}')" --overwrite
    done
    kubectl -n $NS scale deploy --all --replicas=0
    kubectl -n $NS patch hpa modelgate-router -p '{"spec":{"minReplicas":1}}' || true
    for cj in modelgate-drift-job modelgate-ab-job; do kubectl -n $NS patch cronjob $cj -p '{"spec":{"suspend":true}}'; done
    gcloud sql instances patch "$SQL_INSTANCE" --activation-policy=NEVER --quiet
    ;;
  resume)
    gcloud sql instances patch "$SQL_INSTANCE" --activation-policy=ALWAYS --quiet
    kubectl -n $NS get deploy -o name | while read -r d; do
      n=$(kubectl -n $NS get "$d" -o jsonpath='{.metadata.annotations.modelgate/paused-replicas}')
      kubectl -n $NS scale "$d" --replicas="${n:-1}"
    done
    kubectl -n $NS patch hpa modelgate-router -p '{"spec":{"minReplicas":2}}' || true
    for cj in modelgate-drift-job modelgate-ab-job; do kubectl -n $NS patch cronjob $cj -p '{"spec":{"suspend":false}}'; done
    ;;
  *) echo "usage: $0 pause|resume" >&2; exit 2 ;;
esac
