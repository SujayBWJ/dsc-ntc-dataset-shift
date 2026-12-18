"""Honest Netflix vs YouTube Unicauca binary experiment."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from unicauca_reproduction import EXCLUDED_COLUMNS


DATA = Path(
    r"E:\mini project\Dataset\Unicauca dataset"
    r"\Unicauca-dataset-April-June-2019-Network-flows.csv"
)
OUTPUT = Path(__file__).resolve().parent / "results-unicauca-binary"


def main() -> int:
    frame = pd.read_csv(DATA, low_memory=False)
    frame["web_service"] = frame["web_service"].astype("string").str.strip()
    frame = frame.loc[
        frame["web_service"].isin(["NetFlix", "Netflix", "YouTube"])
    ].copy()
    frame["web_service"] = frame["web_service"].replace(
        {"NetFlix": "Netflix"}
    )
    counts = frame["web_service"].value_counts()
    netflix = counts.get("Netflix", 0)
    youtube = counts.get("YouTube", 0)
    if min(netflix, youtube) < 2:
        raise ValueError(counts.to_dict())

    balanced = pd.concat(
        [
            group.sample(n=min(netflix, youtube), random_state=42)
            for _, group in frame.groupby("web_service", sort=False)
        ],
        ignore_index=True,
    )
    features = [
        column
        for column in balanced.columns
        if column not in EXCLUDED_COLUMNS
        and column not
        in {"index", "_level_0"}
        and not column.lower().startswith(
            ("f_flowstart", "b_flowstart", "f_flowend", "b_flowend")
        )
    ]
    numeric = [
        column
        for column in features
        if pd.to_numeric(balanced[column], errors="coerce").notna().all()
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

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_groups, test_groups = next(
        splitter.split(
            balanced,
            balanced["web_service"],
            groups=balanced["flow_key"],
        )
    )
    train = balanced.index.to_numpy()[train_groups]
    test = balanced.index.to_numpy()[test_groups]
    if set(balanced.iloc[train]["flow_key"]).intersection(
        balanced.iloc[test]["flow_key"]
    ):
        raise AssertionError("Flow-key leakage detected.")
    if set(balanced.iloc[test]["web_service"]) != {"Netflix", "YouTube"}:
        raise ValueError("Test split does not contain both classes.")
    transformer = ColumnTransformer(transformers, remainder="drop")
    train_x = transformer.fit_transform(balanced.iloc[train][features])
    test_x = transformer.transform(balanced.iloc[test][features])
    train_y = (balanced.iloc[train]["web_service"] == "YouTube").astype(int).to_numpy()
    test_y = (balanced.iloc[test]["web_service"] == "YouTube").astype(int).to_numpy()

    model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=500,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        reg_lambda=1.5,
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(train_x, train_y)
    predictions = model.predict(test_x)
    probabilities = model.predict_proba(test_x)
    confidence = probabilities.max(axis=1)
    accuracy = accuracy_score(test_y, predictions)
    correct = predictions == test_y
    bin_edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidence > lower) & (
            confidence <= upper if upper < 1.0 else confidence <= 1.0
        )
        if np.any(in_bin):
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(confidence[in_bin].mean())
            )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {
        "task": "Unicauca Netflix vs YouTube",
        "test_accuracy": float(accuracy),
        "rows": int(len(balanced)),
        "per_class": int(min(netflix, youtube)),
        "features": int(train_x.shape[1]),
        "class_counts": counts.to_dict(),
        "split": "GroupShuffleSplit by flow_key",
        "mean_confidence": float(confidence.mean()),
        "sample_accuracy": float(correct.mean()),
        "confidence_minus_accuracy": float(confidence.mean() - correct.mean()),
        "ece": float(ece),
    }
    (OUTPUT / "result.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    joblib.dump(model, OUTPUT / "model.joblib")
    joblib.dump(transformer, OUTPUT / "transformer.joblib")
    np.savez_compressed(
        OUTPUT / "sample_data.npz",
        features=test_x[:1000],
        labels=test_y[:1000],
        probabilities=probabilities[:1000],
    )
    (OUTPUT / "feature_names.json").write_text(
        json.dumps([str(name) for name in transformer.get_feature_names_out()])
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
