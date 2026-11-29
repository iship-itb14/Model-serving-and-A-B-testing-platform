"""Message and API contracts shared by every service.

The queue messages are the contract between the platform half (router) and the data half
(log consumer), so they are versioned and validated with Pydantic on both ends:

* the router builds a ``PredictionLog`` / ``FeedbackLog`` object, which validates on construction,
  and serializes it with ``encode_message``;
* the consumer parses raw bytes with ``decode_message``; anything that fails validation (bad JSON,
  unknown ``schema_version``, missing fields, extra fields) goes to the dead-letter topic.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    field_validator,
)

SCHEMA_VERSION = 1

# Model names become part of Kubernetes object names (serve-<name>-<version>) and DNS labels,
# so restrict them to lowercase RFC 1123 label characters with conservative lengths.
NAME_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,30}[a-z0-9])?$")
VERSION_RE = re.compile(r"^[a-z0-9]([a-z0-9-]{0,14}[a-z0-9])?$")


def _check_name(v: str) -> str:
    if not NAME_RE.match(v):
        raise ValueError("model name must be 1-32 chars of [a-z0-9-], starting and ending alphanumeric")
    return v


def _check_version(v: str) -> str:
    if not VERSION_RE.match(v):
        raise ValueError("version must be 1-16 chars of [a-z0-9-], starting and ending alphanumeric")
    return v


ModelName = Annotated[str, AfterValidator(_check_name)]
VersionName = Annotated[str, AfterValidator(_check_version)]

# A single feature value as it appears in JSON. Pydantic's smart-mode union keeps the JSON type.
FeatureValue = str | int | float | bool | None
Features = dict[str, FeatureValue]


def normalize_label(value: Any) -> str:
    """Canonical string form of a class label, used for both predictions and true labels.

    Predictions come out of numpy (``np.int64(1)``, ``np.str_('Yes')``, ``np.bool_(True)``) and
    feedback comes from JSON (``1``, ``1.0``, ``"1"``, ``true``). Comparing canonical strings makes
    accuracy computation independent of those representation differences.
    """
    # numpy scalars -> Python scalars
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("label must be finite")
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError("label must not be empty")
        return s
    raise ValueError(f"unsupported label type: {type(value).__name__}")


def _validate_features(v: dict[str, Any]) -> dict[str, Any]:
    if not v:
        raise ValueError("features must not be empty")
    for key, val in v.items():
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError(f"feature {key!r} is not finite")
    return v


def _aware(v: datetime) -> datetime:
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return v


AwareDatetime = Annotated[datetime, AfterValidator(_aware)]


# ----------------------------------------------------------------------------------------------
# Queue messages (schema_version 1)
# ----------------------------------------------------------------------------------------------
class _Message(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = SCHEMA_VERSION


class PredictionLog(_Message):
    type: Literal["prediction"] = "prediction"
    request_id: UUID
    model: ModelName
    version: VersionName
    features: Annotated[Features, AfterValidator(_validate_features)]
    prediction: str = Field(min_length=1)
    probabilities: dict[str, float] | None = None
    latency_ms: float = Field(ge=0, description="End-to-end time inside the router")
    upstream_latency_ms: float = Field(ge=0, description="Time spent waiting for the serving pod")
    timestamp: AwareDatetime


class FeedbackLog(_Message):
    type: Literal["feedback"] = "feedback"
    request_id: UUID
    label: str = Field(min_length=1)
    timestamp: AwareDatetime


QueueMessage = Annotated[PredictionLog | FeedbackLog, Field(discriminator="type")]
_queue_adapter: TypeAdapter[PredictionLog | FeedbackLog] = TypeAdapter(QueueMessage)


def encode_message(msg: PredictionLog | FeedbackLog) -> bytes:
    return msg.model_dump_json().encode("utf-8")


def decode_message(data: bytes) -> PredictionLog | FeedbackLog:
    """Parse and validate raw queue bytes. Raises ``pydantic.ValidationError`` or ``ValueError``."""
    return _queue_adapter.validate_json(data)


# ----------------------------------------------------------------------------------------------
# HTTP API bodies
# ----------------------------------------------------------------------------------------------
class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: Annotated[Features, AfterValidator(_validate_features)]


class ServingResponse(BaseModel):
    """What a serving pod returns to the router."""

    prediction: str
    probabilities: dict[str, float] | None = None
    model_latency_ms: float


class PredictResponse(BaseModel):
    request_id: UUID
    model: str
    version: str
    prediction: str
    probabilities: dict[str, float] | None = None
    latency_ms: float


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    label: str | int | float | bool

    @field_validator("label")
    @classmethod
    def _norm(cls, v: Any) -> str:
        return normalize_label(v)


class SplitRequest(BaseModel):
    """Traffic weights in percent. Must be non-negative integers summing to exactly 100."""

    model_config = ConfigDict(extra="forbid")
    weights: dict[VersionName, Annotated[int, Field(ge=0, le=100)]]

    @field_validator("weights")
    @classmethod
    def _sum_100(cls, v: dict[str, int]) -> dict[str, int]:
        if not v:
            raise ValueError("weights must not be empty")
        total = sum(v.values())
        if total != 100:
            raise ValueError(f"weights must sum to 100, got {total}")
        return v
