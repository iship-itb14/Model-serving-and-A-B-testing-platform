"""Model loading for every supported format (Layer 1)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from modelgate.serving.loader import FeatureError, load_model


def _write(dir_: Path, fmt: str, model_file: str, features: list[str], classes=None) -> Path:
    meta = {"name": "m", "version": "v1", "format": fmt, "model_file": model_file,
            "feature_names": features, "classes": classes}
    (dir_ / "metadata.json").write_text(json.dumps(meta))
    return dir_


@pytest.fixture
def mixed_df():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"num": rng.normal(size=n), "cat": rng.choice(["a", "b"], size=n)})
    y = ((df["num"] > 0) ^ (df["cat"] == "b")).astype(int)
    return df, y


def test_sklearn_pipeline_with_categoricals(tmp_path, mixed_df):
    df, y = mixed_df
    pipe = Pipeline([("prep", ColumnTransformer([("c", OneHotEncoder(), ["cat"])], remainder="passthrough")),
                     ("clf", LogisticRegression())]).fit(df, y)
    joblib.dump(pipe, tmp_path / "model.joblib")
    m = load_model(_write(tmp_path, "sklearn", "model.joblib", ["num", "cat"]))
    pred, probs = m.predict({"num": 1.2, "cat": "a", "ignored_extra": 5})
    assert pred in {"0", "1"}
    assert set(probs) == {"0", "1"} and sum(probs.values()) == pytest.approx(1.0)
    expected = pipe.predict(pd.DataFrame({"num": [1.2], "cat": ["a"]}))[0]
    assert pred == str(expected)
    with pytest.raises(FeatureError, match="missing"):
        m.predict({"num": 1.0})


def test_xgboost_native_binary(tmp_path):
    import xgboost as xgb

    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 3))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    booster = xgb.train({"objective": "binary:logistic", "max_depth": 3},
                        xgb.DMatrix(x, label=y, feature_names=["a", "b", "c"]), num_boost_round=20)
    booster.save_model(str(tmp_path / "model.json"))
    m = load_model(_write(tmp_path, "xgboost", "model.json", ["a", "b", "c"]))
    pred, probs = m.predict({"a": 2.0, "b": 2.0, "c": 0})
    assert pred == "1" and probs["1"] > 0.5
    assert m.predict({"a": -2.0, "b": -2.0, "c": 0})[0] == "0"
    with pytest.raises(FeatureError):
        m.predict({"a": "x", "b": 1, "c": 1})


def test_xgboost_native_multiclass_with_class_names(tmp_path):
    from xgboost import XGBClassifier

    rng = np.random.default_rng(2)
    x = rng.normal(size=(300, 2))
    y = (x[:, 0] > 0).astype(int) + (x[:, 1] > 0).astype(int)  # 0,1,2
    XGBClassifier(n_estimators=20, max_depth=3).fit(x, y).save_model(str(tmp_path / "model.json"))
    m = load_model(_write(tmp_path, "xgboost", "model.json", ["f0", "f1"], classes=["low", "mid", "high"]))
    pred, probs = m.predict({"f0": 3.0, "f1": 3.0})
    assert pred == "high" and set(probs) == {"low", "mid", "high"}


def test_xgboost_feature_name_mismatch_rejected(tmp_path):
    import xgboost as xgb

    x = np.random.default_rng(3).normal(size=(50, 2))
    xgb.train({"objective": "binary:logistic"}, xgb.DMatrix(x, label=x[:, 0] > 0, feature_names=["p", "q"]),
              2).save_model(str(tmp_path / "model.json"))
    with pytest.raises(ValueError, match="feature_names"):
        load_model(_write(tmp_path, "xgboost", "model.json", ["q", "p"]))


def test_onnx_single_matrix_input(tmp_path):
    from skl2onnx import to_onnx

    rng = np.random.default_rng(4)
    x = rng.normal(size=(200, 2)).astype(np.float32)
    y = (x[:, 0] > x[:, 1]).astype(int)
    clf = LogisticRegression().fit(x, y)
    onx = to_onnx(clf, x[:1], options={id(clf): {"zipmap": False}})
    (tmp_path / "model.onnx").write_bytes(onx.SerializeToString())
    m = load_model(_write(tmp_path, "onnx", "model.onnx", ["u", "v"], classes=["0", "1"]))
    assert m.mode == "matrix"
    pred, probs = m.predict({"u": 3.0, "v": -3.0})
    assert pred == "1"
    np.testing.assert_allclose(probs["1"], clf.predict_proba([[3.0, -3.0]])[0, 1], rtol=1e-5)


def test_onnx_named_inputs_matches_sklearn_on_churn(artifacts, tmp_path):
    """The real v1 churn model exported to ONNX must agree with the joblib original."""
    import shutil

    feats = [c for c in pd.read_csv(artifacts / "training_sample.csv", nrows=1).columns if c != "Churn"]
    d_onnx, d_skl = tmp_path / "onnx", tmp_path / "skl"
    d_onnx.mkdir()
    d_skl.mkdir()
    shutil.copy(artifacts / "churn_v1.onnx", d_onnx / "model.onnx")
    shutil.copy(artifacts / "churn_v1.joblib", d_skl / "model.joblib")
    onnx_m = load_model(_write(d_onnx, "onnx", "model.onnx", feats, classes=["0", "1"]))
    skl_m = load_model(_write(d_skl, "sklearn", "model.joblib", feats))
    assert onnx_m.mode == "named"
    replay = pd.read_csv(artifacts / "replay_set.csv").head(300)
    agree = 0
    for rec in replay[feats].to_dict(orient="records"):
        rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in rec.items()}
        p1, pr1 = onnx_m.predict(rec)
        p2, pr2 = skl_m.predict(rec)
        assert pr1["1"] == pytest.approx(pr2["1"], abs=1e-4)
        agree += p1 == p2
    assert agree == len(replay)


def test_unknown_format_rejected(tmp_path):
    _write(tmp_path, "pmml", "model.pmml", ["a"])
    with pytest.raises(ValueError, match="unsupported"):
        load_model(tmp_path)
