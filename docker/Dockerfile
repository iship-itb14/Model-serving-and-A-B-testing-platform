# One Dockerfile for every ModelGate service; each image installs only its own dependencies.
#
#   docker build -f docker/Dockerfile --build-arg SERVICE=router --build-arg EXTRAS=router -t modelgate-router .
#
# SERVICE selects what docker/entrypoint.sh runs; EXTRAS selects the pyproject optional-dependency
# groups to install. The serving image is the single generic image that loads any supported model.
FROM python:3.12-slim

ARG SERVICE
ARG EXTRAS
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODELGATE_SERVICE=${SERVICE}

# libgomp1: OpenMP runtime needed by XGBoost and scikit-learn wheels.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN test -n "${SERVICE}" && test -n "${EXTRAS}" \
 && pip install ".[${EXTRAS}]" \
 && if echo "${EXTRAS}" | grep -q router; then pip install "uvloop>=0.19" "httptools>=0.6"; fi
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod 0755 /usr/local/bin/entrypoint.sh

# Non-root numeric UID so Kubernetes runAsNonRoot can verify it.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin modelgate \
 && mkdir -p /data && chown 10001:10001 /data
USER 10001

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
