#!/usr/bin/env bash
# Build and push all images, then apply the Kubernetes manifests.
#
#   export DB_PASSWORD='...'          # same as used for setup.sh
#   ./infra/gcp/deploy.sh [TAG]       # TAG defaults to the current git commit
set -euo pipefail

cd "$(dirname "$0")/../.."
# shellcheck disable=SC1091
source infra/gcp/.env.generated
: "${DB_PASSWORD:?set DB_PASSWORD}"
TAG="${1:-$(git rev-parse --short HEAD 2>/dev/null || date +%s)}"

gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

# service:extras
SERVICES="serving:serving router:router management:management consumer:consumer analytics:analytics dashboard:dashboard"
for pair in $SERVICES; do
  svc=${pair%%:*}; extras=${pair##*:}
  entry=$svc; [ "$svc" = analytics ] && entry=drift-job
  img="${REGISTRY}/modelgate-${svc}:${TAG}"
  echo "==> building $img"
  docker build --platform linux/amd64 -f docker/Dockerfile \
    --build-arg SERVICE="$entry" --build-arg EXTRAS="$extras" -t "$img" .
  docker push "$img"
done

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
cp -r k8s "$WORK/"
cd "$WORK/k8s"
sed -i.bak -e "s|PROJECT_ID|${PROJECT_ID}|g" serviceaccounts.yaml configmap.yaml
sed -i.bak -e "s|REDIS_HOST|${REDIS_HOST}|; s|BUCKET_NAME|${BUCKET}|; \
  s|SERVING_IMAGE|${REGISTRY}/modelgate-serving:${TAG}|" configmap.yaml
rm -f ./*.bak
# Pin image names/tags (portable: rewrites the images: block instead of relying on GNU sed).
python3 - "$REGISTRY" "$TAG" <<'PY'
import sys, re, pathlib
registry, tag = sys.argv[1], sys.argv[2]
k = pathlib.Path("kustomization.yaml")
head = k.read_text().split("images:")[0]
imgs = "".join(f"  - name: modelgate-{s}\n    newName: {registry}/modelgate-{s}\n    newTag: \"{tag}\"\n"
               for s in ("router", "management", "consumer", "dashboard", "analytics"))
k.write_text(head + "images:\n" + imgs)
PY

kubectl apply -f namespace.yaml
kubectl -n modelgate create secret generic modelgate-db \
  --from-literal=MODELGATE_DATABASE_URL="postgresql://modelgate:${DB_PASSWORD}@${SQL_IP}:5432/modelgate" \
  --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -k .
kubectl -n modelgate rollout status deploy/modelgate-management --timeout=300s
kubectl -n modelgate rollout status deploy/modelgate-router --timeout=300s
kubectl -n modelgate rollout status deploy/modelgate-consumer --timeout=300s
echo "==> Router ingress IP (may take a few minutes to appear):"
kubectl -n modelgate get ingress modelgate-router
