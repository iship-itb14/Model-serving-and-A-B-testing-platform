import json
import uuid
from datetime import UTC, datetime

import numpy as np
import pytest
from pydantic import ValidationError

from modelgate.common.schemas import (
    FeedbackLog,
    FeedbackRequest,
    PredictionLog,
    PredictRequest,
    SplitRequest,
    decode_message,
    encode_message,
    normalize_label,
)


def _pred(**over):
    base = dict(request_id=uuid.uuid4(), model="churn", version="v1",
                features={"tenure": 3, "Contract": "Month-to-month", "MonthlyCharges": 70.5, "x": None},
                prediction="1", probabilities={"0": 0.3, "1": 0.7}, latency_ms=4.2,
                upstream_latency_ms=3.1, timestamp=datetime.now(UTC))
    base.update(over)
    return PredictionLog(**base)


def test_prediction_roundtrip_preserves_types():
    msg = _pred()
    back = decode_message(encode_message(msg))
    assert back == msg
    assert isinstance(back.features["tenure"], int)
    assert isinstance(back.features["MonthlyCharges"], float)
    assert back.features["x"] is None


def test_feedback_roundtrip():
    msg = FeedbackLog(request_id=uuid.uuid4(), label="1", timestamp=datetime.now(UTC))
    assert decode_message(encode_message(msg)) == msg


def _raw(**over):
    d = json.loads(encode_message(_pred()))
    d.update(over)
    return json.dumps(d).encode()


@pytest.mark.parametrize("bad", [
    b"not json",
    b"{}",
    _raw(schema_version=2),          # unknown future version
    _raw(type="unknown"),
    _raw(extra_field=1),             # extra fields are rejected, catching producer/consumer drift
    _raw(model="Bad Name!"),
    _raw(request_id="not-a-uuid"),
    _raw(latency_ms=-1),
    _raw(timestamp="2026-01-01T00:00:00"),  # naive timestamp
    _raw(features={}),
])
def test_invalid_messages_rejected(bad):
    with pytest.raises((ValidationError, ValueError)):
        decode_message(bad)


def test_nan_feature_rejected():
    with pytest.raises(ValidationError):
        PredictRequest(features={"a": float("nan")})


@pytest.mark.parametrize("value,expected", [
    (1, "1"), (1.0, "1"), ("1", "1"), (np.int64(0), "0"), (np.float64(1.0), "1"), (True, "true"),
    (np.bool_(False), "false"), (" Yes ", "Yes"), (0.5, "0.5"),
])
def test_normalize_label(value, expected):
    assert normalize_label(value) == expected


@pytest.mark.parametrize("value", ["", "  ", float("inf"), [1]])
def test_normalize_label_rejects(value):
    with pytest.raises(ValueError):
        normalize_label(value)


def test_feedback_request_normalizes_json_types():
    rid = uuid.uuid4()
    assert FeedbackRequest.model_validate_json(json.dumps({"request_id": str(rid), "label": 1})).label == "1"
    assert FeedbackRequest.model_validate_json(json.dumps({"request_id": str(rid), "label": 1.0})).label == "1"
    assert FeedbackRequest.model_validate_json(json.dumps({"request_id": str(rid), "label": "1"})).label == "1"


def test_split_request_validation():
    assert SplitRequest(weights={"v1": 90, "v2": 10}).weights == {"v1": 90, "v2": 10}
    for bad in ({"v1": 90, "v2": 5}, {}, {"v1": 101, "v2": -1}, {"V1": 100}):
        with pytest.raises(ValidationError):
            SplitRequest(weights=bad)
