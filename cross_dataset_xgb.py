"""XGBoost comparison for the packet-level cross-dataset experiment."""

from __future__ import annotations

import json
import joblib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from train_and_eval import _encode_labels, _load_dataset, _select_labels
from utils.preprocess import common_feature_columns, create_feature_transformer


ROOT = Path(__file__).resolve().parent
OUTPUT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
) / "report" / "cross_dataset_xgb"
SEEDS = (0, 1, 2, 3, 4)
ROW_CAP = 2000


def _read_inputs():
    with (ROOT / "config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    datasets = config["datasets"]
    ut = _load_dataset(
        {
            "name": "UTMobileNet2021",
            "path": datasets["utmobile"]["path"],
            "label_source": "filename_app",
            "label_map": {"netflix": "netflix", "youtube": "youtube"},
        },
        ROOT,
        ROW_CAP,
        5000,
    )
    five_g = _load_dataset(
        {
            "name": "5G-Traffic",
            "path": datasets["5g"]["path"],
            "label_source": "parent_directory",
            "label_map": {
                "Netflix": "netflix",
                "YouTube": "youtube",
                "YouTube_Live": "youtube",
            },
        },
        ROOT,
        ROW_CAP,
        5000,
    )
    return ut, five_g


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "predicted_netflix_fraction": float(np.mean(predictions == 0)),
    }


def run() -> dict:
    ut, five_g = _read_inputs()
    datasets = {"UTMobileNet2021": ut, "5G-Traffic": five_g}
    output = {
        "model": "xgboost",
        "model_type": "classical_gradient_boosted_trees",
        "seeds": list(SEEDS),
        "row_cap_per_class": ROW_CAP,
        "results": {},
    }

    for source_name, target_name in (
        ("UTMobileNet2021", "5G-Traffic"),
        ("5G-Traffic", "UTMobileNet2021"),
    ):
        source = _select_labels(datasets[source_name], ("netflix", "youtube"))
        target = _select_labels(datasets[target_name], ("netflix", "youtube"))
        numeric, categorical = common_feature_columns([source, target])
        feature_columns = numeric + categorical
        pair_key = (
            f"{source_name.lower().replace('-', '_')}_to_"
            f"{target_name.lower().replace('-', '_')}"
        )
        pair_rows = []
        inference_seconds = []
        for seed in SEEDS:
            train_indices, test_indices = train_test_split(
                np.arange(len(source.labels)),
                test_size=0.2,
                random_state=seed,
                stratify=source.labels,
            )
            transformer = create_feature_transformer(numeric, categorical)
            features = source.features.loc[:, feature_columns]
            train_x = transformer.fit_transform(features.iloc[train_indices]).astype(np.float32)
            test_x = transformer.transform(features.iloc[test_indices]).astype(np.float32)
            target_x = transformer.transform(
                target.features.loc[:, feature_columns]
            ).astype(np.float32)
            class_names = ["netflix", "youtube"]
            train_y = _encode_labels(source.labels.iloc[train_indices], class_names)
            test_y = _encode_labels(source.labels.iloc[test_indices], class_names)
            target_y = _encode_labels(target.labels, class_names)

            model = XGBClassifier(
                objective="binary:logistic",
                n_estimators=300,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.9,
                colsample_bytree=0.9,
                min_child_weight=2,
                reg_lambda=1.0,
                tree_method="hist",
                n_jobs=-1,
                random_state=seed,
                eval_metric="logloss",
            )
            started = time.perf_counter()
            model.fit(train_x, train_y)
            training_seconds = time.perf_counter() - started

            started = time.perf_counter()
            within_predictions = model.predict(test_x)
            target_predictions = model.predict(target_x)
            inference_seconds.append(time.perf_counter() - started)
            pair_rows.append(
                {
                    "seed": seed,
                    "training_seconds": training_seconds,
                    "within_dataset": _metrics(test_y, within_predictions),
                    "target": _metrics(target_y, target_predictions),
                }
            )
            seed_directory = (
                OUTPUT / pair_key / "xgboost" / f"seed_{seed}"
            )
            seed_directory.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, seed_directory / "model.joblib")
            joblib.dump(transformer, seed_directory / "transformer.joblib")
            probabilities = model.predict_proba(test_x)
            np.savez_compressed(
                seed_directory / "sample_data.npz",
                features=test_x[:1000],
                labels=test_y[:1000],
                probabilities=probabilities[:1000],
            )
            (seed_directory / "feature_names.json").write_text(
                json.dumps([str(name) for name in transformer.get_feature_names_out()])
                + "\n",
                encoding="utf-8",
            )

        metric_names = ("accuracy", "balanced_accuracy", "macro_f1", "predicted_netflix_fraction")
        output["results"][pair_key] = {
            "per_seed": pair_rows,
            "within_summary": {
                metric: _summary([row["within_dataset"][metric] for row in pair_rows])
                for metric in metric_names
            },
            "target_summary": {
                metric: _summary([row["target"][metric] for row in pair_rows])
                for metric in metric_names
            },
            "mean_inference_seconds": float(np.mean(inference_seconds)),
            "mean_training_seconds": float(
                np.mean([row["training_seconds"] for row in pair_rows])
            ),
        }
        print(
            f"{pair_key} xgboost "
            f"within={output['results'][pair_key]['within_summary']['accuracy']['mean']:.4f} "
            f"target={output['results'][pair_key]['target_summary']['accuracy']['mean']:.4f}"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "evaluation.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
