"""Create, wait for, and delete serving endpoints for a model version.

* ``KubernetesDeployer`` (GKE / k3s): one Deployment + one ClusterIP Service per model version, using
  the single generic serving image, with the model location passed as an environment variable.
* ``LocalProcessDeployer`` (Docker Compose / tests): one uvicorn subprocess per version. Same serving
  code, no cluster needed.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import httpx

from modelgate.common.config import Settings

log = logging.getLogger(__name__)

# Keep in sync with modelgate.router.app.SERVING_KEEPALIVE_S and docker/serving.Dockerfile: must exceed
# the router's upstream keep-alive expiry.
SERVING_KEEPALIVE_S = 30


class DeployError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeploySpec:
    model: str
    version: str
    model_uri: str


def resource_name(model: str, version: str) -> str:
    # model <= 32 chars and version <= 16 chars (validated), so this stays under the 63-char limit.
    return f"serve-{model}-{version}"


class Deployer(Protocol):
    def deploy(self, spec: DeploySpec) -> None: ...
    def wait_ready(self, spec: DeploySpec, timeout_s: float) -> str:
        """Block until the version serves traffic; return its internal base URL."""
        ...
    def delete(self, model: str, version: str) -> None: ...
    def endpoint(self, model: str, version: str) -> str | None:
        """Current base URL if the version is running, else None (used for reconciliation)."""
        ...


# ------------------------------------------------------------------------------------------------
# Kubernetes
# ------------------------------------------------------------------------------------------------
_FATAL_WAITING_REASONS = {"ImagePullBackOff", "ErrImagePull", "InvalidImageName", "CreateContainerConfigError"}


class KubernetesDeployer:
    def __init__(self, settings: Settings) -> None:
        from kubernetes import client, config

        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        self.s = settings
        self.ns = settings.k8s_namespace
        self.apps = client.AppsV1Api()
        self.core = client.CoreV1Api()
        self.autoscaling = client.AutoscalingV2Api()
        self.client = client

    def _labels(self, spec: DeploySpec) -> dict[str, str]:
        return {
            "app.kubernetes.io/name": "modelgate-serving",
            "app.kubernetes.io/part-of": "modelgate",
            "modelgate/model": spec.model,
            "modelgate/version": spec.version,
        }

    def _deployment(self, spec: DeploySpec):
        c = self.client
        name = resource_name(spec.model, spec.version)
        labels = self._labels(spec)
        resources = c.V1ResourceRequirements(
            requests={"cpu": self.s.serving_cpu, "memory": self.s.serving_memory},
            limits={"cpu": self.s.serving_cpu, "memory": self.s.serving_memory},
        )
        container = c.V1Container(
            name="serving",
            image=self.s.serving_image,
            ports=[c.V1ContainerPort(container_port=8080, name="http")],
            env=[
                c.V1EnvVar(name="MODELGATE_MODEL_URI", value=spec.model_uri),
                c.V1EnvVar(name="MODELGATE_LOG_LEVEL", value=self.s.log_level),
            ],
            resources=resources,
            # Startup probe covers model download + load; liveness only starts after it succeeds.
            startup_probe=c.V1Probe(http_get=c.V1HTTPGetAction(path="/health", port="http"),
                                    period_seconds=2, failure_threshold=90),
            readiness_probe=c.V1Probe(http_get=c.V1HTTPGetAction(path="/health/ready", port="http"),
                                      period_seconds=2, failure_threshold=2),
            liveness_probe=c.V1Probe(http_get=c.V1HTTPGetAction(path="/health", port="http"),
                                     period_seconds=10, failure_threshold=3),
            security_context=c.V1SecurityContext(run_as_non_root=True, allow_privilege_escalation=False,
                                                 read_only_root_filesystem=False),
        )
        return c.V1Deployment(
            metadata=c.V1ObjectMeta(name=name, labels=labels),
            spec=c.V1DeploymentSpec(
                replicas=self.s.serving_min_replicas,
                selector=c.V1LabelSelector(match_labels={
                    "modelgate/model": spec.model, "modelgate/version": spec.version}),
                template=c.V1PodTemplateSpec(
                    metadata=c.V1ObjectMeta(labels=labels),
                    spec=c.V1PodSpec(
                        containers=[container],
                        service_account_name=self.s.serving_service_account,
                        termination_grace_period_seconds=15,
                    ),
                ),
            ),
        )

    def _service(self, spec: DeploySpec):
        c = self.client
        return c.V1Service(
            metadata=c.V1ObjectMeta(name=resource_name(spec.model, spec.version), labels=self._labels(spec)),
            spec=c.V1ServiceSpec(
                type="ClusterIP",
                selector={"modelgate/model": spec.model, "modelgate/version": spec.version},
                ports=[c.V1ServicePort(name="http", port=80, target_port="http")],
            ),
        )

    def _hpa(self, spec: DeploySpec):
        c = self.client
        name = resource_name(spec.model, spec.version)
        return c.V2HorizontalPodAutoscaler(
            metadata=c.V1ObjectMeta(name=name, labels=self._labels(spec)),
            spec=c.V2HorizontalPodAutoscalerSpec(
                scale_target_ref=c.V2CrossVersionObjectReference(api_version="apps/v1", kind="Deployment", name=name),
                min_replicas=self.s.serving_min_replicas,
                max_replicas=self.s.serving_max_replicas,
                metrics=[c.V2MetricSpec(type="Resource", resource=c.V2ResourceMetricSource(
                    name="cpu", target=c.V2MetricTarget(type="Utilization",
                                                        average_utilization=self.s.serving_target_cpu_percent)))],
            ),
        )

    def deploy(self, spec: DeploySpec) -> None:
        from kubernetes.client.exceptions import ApiException

        name = resource_name(spec.model, spec.version)
        dep = self._deployment(spec)
        try:
            self.apps.create_namespaced_deployment(self.ns, dep)
        except ApiException as exc:
            if exc.status != 409:
                raise DeployError(f"creating deployment failed: {exc.reason}") from exc
            self.apps.replace_namespaced_deployment(name, self.ns, dep)  # redeploy: roll pods
        try:
            self.core.create_namespaced_service(self.ns, self._service(spec))
        except ApiException as exc:
            if exc.status != 409:
                raise DeployError(f"creating service failed: {exc.reason}") from exc
        if self.s.serving_max_replicas > self.s.serving_min_replicas:
            try:
                self.autoscaling.create_namespaced_horizontal_pod_autoscaler(self.ns, self._hpa(spec))
            except ApiException as exc:
                if exc.status != 409:
                    raise DeployError(f"creating autoscaler failed: {exc.reason}") from exc
                self.autoscaling.replace_namespaced_horizontal_pod_autoscaler(name, self.ns, self._hpa(spec))

    def _pod_failure(self, spec: DeploySpec) -> str | None:
        pods = self.core.list_namespaced_pod(
            self.ns, label_selector=f"modelgate/model={spec.model},modelgate/version={spec.version}")
        for pod in pods.items:
            for cs in pod.status.container_statuses or []:
                waiting = cs.state.waiting if cs.state else None
                if waiting and waiting.reason in _FATAL_WAITING_REASONS:
                    return f"{waiting.reason}: {waiting.message or ''}".strip()
                # Model failed to load / self-test failed: container keeps exiting non-zero.
                if waiting and waiting.reason == "CrashLoopBackOff" and cs.restart_count >= 2:
                    term = cs.last_state.terminated if cs.last_state else None
                    detail = (term.message or term.reason) if term else ""
                    return f"CrashLoopBackOff (exit {term.exit_code if term else '?'}): {detail}"
        return None

    def wait_ready(self, spec: DeploySpec, timeout_s: float) -> str:
        name = resource_name(spec.model, spec.version)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            dep = self.apps.read_namespaced_deployment_status(name, self.ns)
            st = dep.status
            if (st.observed_generation or 0) >= dep.metadata.generation and (st.updated_replicas or 0) >= 1 \
                    and (st.ready_replicas or 0) >= 1 and (st.unavailable_replicas or 0) == 0:
                url = self.endpoint(spec.model, spec.version)
                if url:
                    return url
            failure = self._pod_failure(spec)
            if failure:
                raise DeployError(failure)
            time.sleep(1.0)
        raise DeployError(f"not ready after {timeout_s:.0f}s")

    def endpoint(self, model: str, version: str) -> str | None:
        from kubernetes.client.exceptions import ApiException

        try:
            svc = self.core.read_namespaced_service(resource_name(model, version), self.ns)
        except ApiException as exc:
            if exc.status == 404:
                return None
            raise
        # ClusterIP instead of the DNS name: avoids per-connection DNS search-path lookups on the
        # hot path. Reconciliation re-reads it if the Service is ever recreated.
        return f"http://{svc.spec.cluster_ip}:80"

    def delete(self, model: str, version: str) -> None:
        from kubernetes.client.exceptions import ApiException

        name = resource_name(model, version)
        for fn in (self.autoscaling.delete_namespaced_horizontal_pod_autoscaler,
                   self.apps.delete_namespaced_deployment, self.core.delete_namespaced_service):
            try:
                fn(name, self.ns)
            except ApiException as exc:
                if exc.status != 404:
                    raise


# ------------------------------------------------------------------------------------------------
# Local processes (Docker Compose, tests)
# ------------------------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Proc:
    def __init__(self, popen: subprocess.Popen, port: int) -> None:
        self.popen = popen
        self.port = port
        self.tail: deque[str] = deque(maxlen=40)
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self) -> None:
        assert self.popen.stdout is not None
        for line in self.popen.stdout:
            self.tail.append(line.rstrip())


class LocalProcessDeployer:
    def __init__(self, settings: Settings, bind_host: str = "0.0.0.0") -> None:
        self.s = settings
        self.bind_host = bind_host
        self.procs: dict[tuple[str, str], _Proc] = {}
        self.lock = threading.Lock()

    def deploy(self, spec: DeploySpec) -> None:
        self.delete(spec.model, spec.version)
        port = _free_port()
        env = {**os.environ, "MODELGATE_MODEL_URI": spec.model_uri, "MODELGATE_LOG_LEVEL": self.s.log_level}
        popen = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "modelgate.serving.app:app",
             "--host", self.bind_host, "--port", str(port), "--no-access-log",
             "--timeout-keep-alive", str(SERVING_KEEPALIVE_S)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        with self.lock:
            self.procs[(spec.model, spec.version)] = _Proc(popen, port)

    def wait_ready(self, spec: DeploySpec, timeout_s: float) -> str:
        proc = self.procs.get((spec.model, spec.version))
        if proc is None:
            raise DeployError("not deployed")
        url = f"http://{self.s.local_serving_host}:{proc.port}"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.popen.poll() is not None:
                raise DeployError(f"serving process exited with {proc.popen.returncode}: "
                                  + " | ".join(list(proc.tail)[-5:]))
            try:
                if httpx.get(f"{url}/health/ready", timeout=1.0).status_code == 200:
                    return url
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        raise DeployError(f"not ready after {timeout_s:.0f}s")

    def endpoint(self, model: str, version: str) -> str | None:
        proc = self.procs.get((model, version))
        if proc is None or proc.popen.poll() is not None:
            return None
        return f"http://{self.s.local_serving_host}:{proc.port}"

    def delete(self, model: str, version: str) -> None:
        with self.lock:
            proc = self.procs.pop((model, version), None)
        if proc is not None and proc.popen.poll() is None:
            proc.popen.terminate()
            try:
                proc.popen.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.popen.kill()

    def kill(self, model: str, version: str) -> None:
        """Test helper: simulate a crashed pod (process dies, not removed from the table)."""
        proc = self.procs.get((model, version))
        if proc is not None:
            proc.popen.kill()
            proc.popen.wait()

    def shutdown(self) -> None:
        for model, version in list(self.procs):
            self.delete(model, version)


def make_deployer(settings: Settings) -> Deployer:
    if settings.deployer == "kubernetes":
        return KubernetesDeployer(settings)
    return LocalProcessDeployer(settings)
