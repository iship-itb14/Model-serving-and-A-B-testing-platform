"""Train the two demo models on the Telco Customer Churn dataset (proposal Section 6).

* 70% of rows (stratified, fixed seed) are the training set.
* v1: logistic regression pipeline (scikit-learn, saved with joblib)
* v2: XGBoost classifier pipeline (scikit-learn wrapper around XGBClassifier, saved with joblib)
* v1 is also exported to ONNX so the ONNX loader path is exercised with a real model.
* The remaining 30%, with labels, is written out as the replay set ("live traffic").

Both models consume the *raw* feature dict (strings for categoricals, numbers for numerics),
so the exact same request can be routed to either version -- a requirement for a fair A/B test.

Usage:
    python scripts/train_models.py --data data/telco_churn.csv --out artifacts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42
LABEL = "Churn"
ID_COL = "customerID"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def load_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    # TotalCharges is blank for the 11 customers with tenure 0; they have been billed nothing yet.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].replace(" ", np.nan))
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    if df["TotalCharges"].isna().any():
        raise ValueError("unexpected missing TotalCharges for tenure > 0")
    # SeniorCitizen is a 0/1 flag; treat it as a category like the other Yes/No columns.
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[LABEL] = (df[LABEL] == "Yes").astype(int)
    for c in NUMERIC:
        df[c] = df[c].astype(float)
    return df


def preprocessor(scale: bool) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]
    )


def build_v1() -> Pipeline:
    return Pipeline([("prep", preprocessor(scale=True)), ("clf", LogisticRegression(max_iter=2000, C=1.0))])


def build_v2() -> Pipeline:
    clf = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=2,
    )
    return Pipeline([("prep", preprocessor(scale=False)), ("clf", clf)])


def export_onnx(model: Pipeline, path: Path) -> None:
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType

    initial_types = [(c, FloatTensorType([None, 1])) for c in NUMERIC] + [
        (c, StringTensorType([None, 1])) for c in CATEGORICAL
    ]
    onx = to_onnx(model, initial_types=initial_types, options={id(model.steps[-1][1]): {"zipmap": False}},
                  target_opset=17)
    path.write_bytes(onx.SerializeToString())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/telco_churn.csv"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_clean(args.data)
    train, replay = train_test_split(df, test_size=0.30, stratify=df[LABEL], random_state=SEED)
    x_train, y_train = train[FEATURES], train[LABEL]
    x_replay, y_replay = replay[FEATURES], replay[LABEL]

    report: dict[str, dict[str, float]] = {}
    for version, model in (("v1", build_v1()), ("v2", build_v2())):
        model.fit(x_train, y_train)
        pred = model.predict(x_replay)
        proba = model.predict_proba(x_replay)[:, 1]
        report[version] = {
            "replay_accuracy": float(accuracy_score(y_replay, pred)),
            "replay_auc": float(roc_auc_score(y_replay, proba)),
            "n_replay": len(y_replay),
        }
        joblib.dump(model, args.out / f"churn_{version}.joblib")
        if version == "v1":
            export_onnx(model, args.out / "churn_v1.onnx")

    # Training sample uploaded with each model; used for drift baselines. Includes the label column
    # so we can show the management API excluding it via label_column.
    train[[*FEATURES, LABEL]].to_csv(args.out / "training_sample.csv", index=False)
    replay[[ID_COL, *FEATURES, LABEL]].to_csv(args.out / "replay_set.csv", index=False)
    (args.out / "offline_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
