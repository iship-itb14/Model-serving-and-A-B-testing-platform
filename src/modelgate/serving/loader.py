"""Load a model of any supported format and expose one ``predict(features)`` interface.

Supported formats (``metadata.json`` -> ``format``):

* ``sklearn`` - a joblib/pickle file holding any scikit-learn estimator or Pipeline (including
  pipelines that wrap ``XGBClassifier``). Receives a one-row pandas DataFrame, so pipelines with
  ColumnTransformers that select columns by name work unchanged.
* ``xgboost`` - a native XGBoost model file (``.json`` / ``.ubj``) saved with ``Booster.save_model`` or
  ``XGBModel.save_model``. All features must be numeric.
* ``onnx`` - an ONNX graph. Either one 2-D numeric input (features in ``feature_names`` order), or
  one input per feature, named after the feature (the layout skl2onnx produces for mixed-type
  pipelines), with dtypes taken from the graph.

SECURITY: joblib/pickle files execute code when loaded. Only trusted users may upload ``sklearn``
models; each version runs in its own isolated pod so a bad model cannot affect other versions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from modelgate.common.schemas import normalize_label

MODEL_FILENAMES = {"sklearn": "model.joblib", "xgboost": "model.json", "onnx": "model.onnx"}


class FeatureError(ValueError):
    """The request's features do not match what the model needs (maps to HTTP 422)."""


@dataclass(frozen=True)
class ModelMetadata:
    name: str
    version: str
    format: str
    feature_names: list[str]
    model_file: str
    classes: list[str] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, raw: bytes | str) -> ModelMetadata:
        d = json.loads(raw)
        return cls(
            name=d["name"],
            version=d["version"],
            format=d["format"],
            feature_names=list(d["feature_names"]),
            model_file=d["model_file"],
            classes=d.get("classes"),
            extra={k: v for k, v in d.items() if k not in {
                "name", "version", "format", "feature_names", "model_file", "classes"}},
        )


def _require(features: dict[str, Any], names: list[str]) -> None:
    missing = [n for n in names if n not in features]
    if missing:
        raise FeatureError(f"missing features: {missing}")


def _as_float(name: str, value: Any) -> float:
    if value is None:
        return math.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    raise FeatureError(f"feature {name!r} must be numeric, got {type(value).__name__}")


class LoadedModel:
    meta: ModelMetadata

    def predict(self, features: dict[str, Any]) -> tuple[str, dict[str, float] | None]:
        raise NotImplementedError


class SklearnModel(LoadedModel):
    def __init__(self, path: Path, meta: ModelMetadata) -> None:
        import joblib

        self.meta = meta
        self.model = joblib.load(path)
        self._has_proba = hasattr(self.model, "predict_proba") and hasattr(self.model, "classes_")
        self._classes = [normalize_label(c) for c in self.model.classes_] if self._has_proba else None

    def predict(self, features: dict[str, Any]) -> tuple[str, dict[str, float] | None]:
        import pandas as pd

        names = self.meta.feature_names
        _require(features, names)
        row = pd.DataFrame({n: [features[n]] for n in names}, columns=names)
        try:
            if self._has_proba:
                proba = np.asarray(self.model.predict_proba(row))[0]
                idx = int(np.argmax(proba))
                probs = {c: float(p) for c, p in zip(self._classes, proba, strict=True)}
                return self._classes[idx], probs
            return normalize_label(np.asarray(self.model.predict(row))[0]), None
        except (ValueError, TypeError) as exc:  # e.g. string passed for a numeric column
            raise FeatureError(str(exc)) from exc


class XGBoostModel(LoadedModel):
    def __init__(self, path: Path, meta: ModelMetadata) -> None:
        import xgboost as xgb

        self.meta = meta
        self.booster = xgb.Booster()
        self.booster.load_model(str(path))
        cfg = json.loads(self.booster.save_config())
        self.objective: str = cfg["learner"]["objective"]["name"]
        n_classes = int(cfg["learner"]["learner_model_param"].get("num_class", "0") or 0)
        self.n_classes = max(n_classes, 2) if self.objective.startswith(("binary:", "multi:")) else 0
        self.classes = meta.classes or [str(i) for i in range(self.n_classes)]
        if self.booster.feature_names and list(self.booster.feature_names) != meta.feature_names:
            raise ValueError("feature_names in metadata do not match the XGBoost model's feature names")

    def predict(self, features: dict[str, Any]) -> tuple[str, dict[str, float] | None]:
        import xgboost as xgb

        names = self.meta.feature_names
        _require(features, names)
        x = np.array([[_as_float(n, features[n]) for n in names]], dtype=np.float32)
        dm = xgb.DMatrix(x, feature_names=names if self.booster.feature_names else None)
        out = np.asarray(self.booster.predict(dm))
        if self.objective.startswith("binary:"):
            p1 = float(out.reshape(-1)[0])
            if self.objective == "binary:hinge":
                return self.classes[int(p1 >= 0.5)], None
            probs = {self.classes[0]: 1.0 - p1, self.classes[1]: p1}
            return self.classes[int(p1 >= 0.5)], probs
        if self.objective == "multi:softprob":
            row = out.reshape(1, -1)[0]
            return self.classes[int(np.argmax(row))], {c: float(p) for c, p in zip(self.classes, row, strict=True)}
        if self.objective == "multi:softmax":
            return self.classes[int(out.reshape(-1)[0])], None
        return normalize_label(float(out.reshape(-1)[0])), None  # regression / ranking


_ONNX_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(bool)": np.bool_,
    "tensor(string)": object,
}


class OnnxModel(LoadedModel):
    def __init__(self, path: Path, meta: ModelMetadata) -> None:
        import onnxruntime as ort

        self.meta = meta
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # pods are ~0.5 vCPU; more threads only add contention
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.inputs = self.session.get_inputs()
        self.outputs = self.session.get_outputs()
        names = set(meta.feature_names)
        if len(self.inputs) == 1 and self.inputs[0].name not in names:
            self.mode = "matrix"
            shape = self.inputs[0].shape
            if len(shape) != 2 or (isinstance(shape[1], int) and shape[1] != len(meta.feature_names)):
                raise ValueError(f"ONNX input shape {shape} does not match {len(meta.feature_names)} features")
        else:
            self.mode = "named"
            unknown = [i.name for i in self.inputs if i.name not in names]
            if unknown:
                raise ValueError(f"ONNX inputs {unknown} are not in feature_names")
        for i in self.inputs:
            if i.type not in _ONNX_DTYPES:
                raise ValueError(f"unsupported ONNX input type {i.type} for {i.name}")

    def _feed(self, features: dict[str, Any]) -> dict[str, np.ndarray]:
        if self.mode == "matrix":
            names = self.meta.feature_names
            _require(features, names)
            inp = self.inputs[0]
            row = [_as_float(n, features[n]) for n in names]
            return {inp.name: np.array([row], dtype=_ONNX_DTYPES[inp.type])}
        _require(features, [i.name for i in self.inputs])
        feed = {}
        for inp in self.inputs:
            v = features[inp.name]
            dtype = _ONNX_DTYPES[inp.type]
            if dtype is object:
                if v is None:
                    raise FeatureError(f"feature {inp.name!r} must not be null")
                arr = np.array([[str(v)]], dtype=object)
            else:
                val = _as_float(inp.name, v)
                if np.issubdtype(dtype, np.integer) and not float(val).is_integer():
                    raise FeatureError(f"feature {inp.name!r} must be an integer")
                arr = np.array([[val]], dtype=dtype)
            feed[inp.name] = arr
        return feed

    def predict(self, features: dict[str, Any]) -> tuple[str, dict[str, float] | None]:
        results = self.session.run(None, self._feed(features))
        label = normalize_label(np.asarray(results[0]).reshape(-1)[0])
        if len(results) < 2:
            return label, None
        raw = results[1]
        if isinstance(raw, list):  # ZipMap output: [ {class: prob} ]
            return label, {normalize_label(k): float(v) for k, v in raw[0].items()}
        row = np.asarray(raw).reshape(1, -1)[0]
        classes = self.meta.classes or [str(i) for i in range(len(row))]
        if len(classes) != len(row):
            return label, None
        return label, {c: float(p) for c, p in zip(classes, row, strict=True)}


_LOADERS = {"sklearn": SklearnModel, "xgboost": XGBoostModel, "onnx": OnnxModel}


def load_model(model_dir: Path) -> LoadedModel:
    meta = ModelMetadata.from_json((model_dir / "metadata.json").read_bytes())
    if meta.format not in _LOADERS:
        raise ValueError(f"unsupported model format {meta.format!r}")
    return _LOADERS[meta.format](model_dir / meta.model_file, meta)
