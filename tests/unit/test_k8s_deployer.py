"""KubernetesDeployer logic against mocked Kubernetes APIs (no cluster needed)."""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
from kubernetes import client
from kubernetes.client.exceptions import ApiException

from modelgate.common.config import Settings
from modelgate.management.deployer import DeployError, DeploySpec, KubernetesDeployer, resource_name

SPEC = DeploySpec("churn", "v2", "gs://bucket/models/churn/v2")


def make(**settings) -> KubernetesDeployer:
    d = KubernetesDeployer.__new__(KubernetesDeployer)
    d.s = Settings(serving_image="reg/serving:1", **settings)
    d.ns = "modelgate"
    d.client = client
    d.apps, d.core, d.autoscaling = MagicMock(), MagicMock(), MagicMock()
    return d


def api_exc(status: int) -> ApiException:
    return ApiException(status=status, reason=f"HTTP {status}")


def test_deployment_spec():
    d = make()
    dep = d._deployment(SPEC)
    assert dep.metadata.name == "serve-churn-v2" == resource_name("churn", "v2")
    pod = dep.spec.template.spec
    c = pod.containers[0]
    assert c.image == "reg/serving:1"
    assert {e.name: e.value for e in c.env}["MODELGATE_MODEL_URI"] == SPEC.model_uri
    assert c.resources.requests == {"cpu": "500m", "memory": "1Gi"} == c.resources.limits
    assert c.readiness_probe.http_get.path == "/health/ready"
    assert c.startup_probe.http_get.path == "/health"
    assert pod.service_account_name == "modelgate-serving"
    assert dep.spec.selector.match_labels == {"modelgate/model": "churn", "modelgate/version": "v2"}
    assert d._service(SPEC).spec.selector == dep.spec.selector.match_labels


def test_deploy_creates_and_redeploy_replaces():
    d = make()
    d.deploy(SPEC)
    d.apps.create_namespaced_deployment.assert_called_once()
    d.core.create_namespaced_service.assert_called_once()
    d.autoscaling.create_namespaced_horizontal_pod_autoscaler.assert_not_called()  # max_replicas=1

    d = make()
    d.apps.create_namespaced_deployment.side_effect = api_exc(409)
    d.core.create_namespaced_service.side_effect = api_exc(409)
    d.deploy(SPEC)
    d.apps.replace_namespaced_deployment.assert_called_once()
    assert d.apps.replace_namespaced_deployment.call_args.args[0] == "serve-churn-v2"


def test_deploy_with_autoscaler():
    d = make(serving_min_replicas=1, serving_max_replicas=4)
    d.deploy(SPEC)
    hpa = d.autoscaling.create_namespaced_horizontal_pod_autoscaler.call_args.args[1]
    assert hpa.spec.max_replicas == 4 and hpa.spec.scale_target_ref.name == "serve-churn-v2"


def test_deploy_api_error_is_deploy_error():
    d = make()
    d.apps.create_namespaced_deployment.side_effect = api_exc(403)
    with pytest.raises(DeployError, match="deployment"):
        d.deploy(SPEC)


def _status(ready: int, gen: int = 2, observed: int = 2):
    return NS(metadata=NS(generation=gen),
              status=NS(observed_generation=observed, updated_replicas=ready, ready_replicas=ready,
                        unavailable_replicas=0 if ready else 1))


def test_wait_ready_returns_cluster_ip(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    d = make()
    d.apps.read_namespaced_deployment_status.side_effect = [_status(0), _status(0, observed=1), _status(1)]
    d.core.list_namespaced_pod.return_value = NS(items=[])
    d.core.read_namespaced_service.return_value = NS(spec=NS(cluster_ip="10.8.0.12"))
    assert d.wait_ready(SPEC, timeout_s=30) == "http://10.8.0.12:80"


def _pod(reason: str, restarts: int = 0, message: str = "", exit_code: int = 1):
    term = NS(message=message, reason="Error", exit_code=exit_code)
    cs = NS(state=NS(waiting=NS(reason=reason, message=message)), restart_count=restarts,
            last_state=NS(terminated=term))
    return NS(status=NS(container_statuses=[cs]))


@pytest.mark.parametrize("pod,match", [
    (_pod("ImagePullBackOff", message="not found"), "ImagePullBackOff"),
    (_pod("CrashLoopBackOff", restarts=3, message="missing features: ['tenure']"), "missing features"),
])
def test_wait_ready_fails_fast_on_pod_errors(monkeypatch, pod, match):
    monkeypatch.setattr("time.sleep", lambda _s: None)
    d = make()
    d.apps.read_namespaced_deployment_status.return_value = _status(0)
    d.core.list_namespaced_pod.return_value = NS(items=[pod])
    with pytest.raises(DeployError, match=match):
        d.wait_ready(SPEC, timeout_s=30)


def test_crashloop_with_few_restarts_keeps_waiting_until_timeout(monkeypatch):
    clock = iter(range(0, 10_000, 5))
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    monkeypatch.setattr("time.sleep", lambda _s: None)
    d = make()
    d.apps.read_namespaced_deployment_status.return_value = _status(0)
    d.core.list_namespaced_pod.return_value = NS(items=[_pod("CrashLoopBackOff", restarts=1)])
    with pytest.raises(DeployError, match="not ready after"):
        d.wait_ready(SPEC, timeout_s=20)


def test_endpoint_and_delete_tolerate_missing():
    d = make()
    d.core.read_namespaced_service.side_effect = api_exc(404)
    assert d.endpoint("churn", "v2") is None
    d.apps.delete_namespaced_deployment.side_effect = api_exc(404)
    d.core.delete_namespaced_service.side_effect = api_exc(404)
    d.autoscaling.delete_namespaced_horizontal_pod_autoscaler.side_effect = api_exc(404)
    d.delete("churn", "v2")  # no exception
    d.core.delete_namespaced_service.side_effect = api_exc(500)
    with pytest.raises(ApiException):
        d.delete("churn", "v2")
