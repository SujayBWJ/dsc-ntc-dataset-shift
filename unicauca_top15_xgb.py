"""Honest paper-like Unicauca top-15 XGBoost ceiling check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from paper15_reproduction import (
    CLASSES,
    DATA,
    EXCLUDED,
    reservoir_sample,
)


OUTPUT = Path(__file__).resolve().parent / "results-unicauca-top15-xgb"


def main() -> int:
    frame = reservoir_sample(DATA)
    features = [
        column
        for column in frame.columns
        if column not in EXCLUDED
        and not column.lower().startswith(("f_flowstart", "b_flowstart", "f_flowend", "b_flowend"))
    ]
    numeric = [
        column
        for column in features
        if pd.to_numeric(frame[column], errors="coerce").notna().all()
    ]
    categorical = [column for column in features if column not in numeric]

    transformers = [
        (
            "numeric",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric,
        )
    ]
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            )
        )

    indices = np.arange(len(frame))
    train, test = train_test_split(
        indices,
        test_size=0.10,
        random_state=42,
        stratify=frame["web_service"].astype("string"),
    )
    transformer = ColumnTransformer(transformers, remainder="drop")
    train_x = transformer.fit_transform(frame.iloc[train][features])
    test_x = transformer.transform(frame.iloc[test][features])
    train_y = pd.Categorical(
        frame.iloc[train]["web_service"], categories=CLASSES
    ).codes
    test_y = pd.Categorical(
        frame.iloc[test]["web_service"], categories=CLASSES
    ).codes

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASSES),
        n_estimators=300,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="mlogloss",
    )
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    accuracy = accuracy_score(test_y, predictions)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": "paper-like local Unicauca top-15: 15k/class, 90/10 test",
        "test_accuracy": float(accuracy),
        "rows": int(len(frame)),
        "features": int(train_x.shape[1]),
        "classes": CLASSES,
        "warning": "Not exact paper reproduction; prepared 73-feature dataset/notebook unavailable.",
    }
    (OUTPUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
