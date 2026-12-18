"""Seed-instability test for the UTMobileNet2021 to 5G experiment."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN
from train_and_eval import _encode_labels, _train_model, _predict
from utils.preprocess import (
    common_feature_columns,
    create_feature_transformer,
    load_traffic_dataset,
)
from xai.lime_shap_eval import ModelWrapperForXAI, _normalize_shap_values


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT.parent / "Dataset"
SEEDS = tuple(range(10))
MODELS = ("dsc", "baseline")
SUBSETS = ("all", "top5", "top3")


def source_shap_ranking(
    model: torch.nn.Module,
    train_x: np.ndarray,
    test_x: np.ndarray,
    feature_names: list[str],
) -> list[str]:
    wrapper = ModelWrapperForXAI(model, batch_size=1024)
    background = shap.kmeans(train_x, min(25, len(train_x)))
    explainer = shap.KernelExplainer(wrapper.predict_proba, background)
    values = explainer.shap_values(test_x[:100], nsamples="auto")
    wrapper.restore_training_state()
    importances = _normalize_shap_values(
        values,
        sample_count=min(100, len(test_x)),
        feature_count=len(feature_names),
    )
    ranked = [
        feature_names[index]
        for index in np.argsort(importances)[::-1]
    ]
    return ranked


def main() -> None:
    source = load_traffic_dataset(
        "UTMobileNet2021",
        DATASET_ROOT / "UTMobileNet2021.zip",
        label_source="filename_app",
        label_map={"youtube": "youtube", "netflix": "netflix"},
        max_rows_per_class=2000,
        chunk_size=5000,
    )
    target = load_traffic_dataset(
        "5G-Traffic",
        DATASET_ROOT / "5G_Traffic_Datasets.zip",
        label_source="parent_directory",
        label_map={
            "YouTube": "youtube",
            "YouTube_Live": "youtube",
            "Netflix": "netflix",
        },
        max_rows_per_class=2000,
        chunk_size=5000,
    )

    class_names = ["netflix", "youtube"]
    numeric, categorical = common_feature_columns([source, target])
    feature_columns = numeric + categorical
    source_indices = np.arange(len(source.labels))
    train_indices, test_indices = train_test_split(
        source_indices,
        test_size=0.2,
        random_state=42,
        stratify=source.labels,
    )
    transformer = create_feature_transformer(numeric, categorical)
    train_x = transformer.fit_transform(
        source.features.loc[:, feature_columns].iloc[train_indices]
    )
    source_test_x = transformer.transform(
        source.features.loc[:, feature_columns].iloc[test_indices]
    )
    target_x = transformer.transform(
        target.features.loc[:, feature_columns]
    )
    source_test_y = _encode_labels(
        source.labels.iloc[test_indices],
        class_names,
    )
    target_y = _encode_labels(target.labels, class_names)

    device = torch.device("cpu")
    output = {
        "source_dataset": source.name,
        "target_dataset": target.name,
        "class_names": class_names,
        "seeds": list(SEEDS),
        "source_train_samples": len(train_indices),
        "source_test_samples": len(test_indices),
        "target_samples": len(target.labels),
        "feature_names": list(transformer.get_feature_names_out()),
        "sampling": {
            "method": "existing loader max-rows-per-class",
            "source_rows_per_class": 2000,
            "target_rows_per_class": 2000,
            "split_seed": 42,
        },
        "sampling_limitation": (
            "This first-priority seed test uses the current loader. "
            "Random across-file sampling and flow/file-group splitting are "
            "implemented in a later step."
        ),
        "experiments": {},
    }

    for model_name in MODELS:
        output["experiments"][model_name] = {}
        for subset in SUBSETS:
            per_seed_accuracy: list[float] = []
            per_seed_fraction_netflix: list[float] = []
            per_seed_details: list[dict] = []

            for seed in SEEDS:
                torch.manual_seed(seed)
                np.random.seed(seed)

                if model_name == "dsc":
                    model = LightweightDSCCNN(
                        in_features=train_x.shape[1],
                        num_classes=len(class_names),
                    )
                else:
                    model = BaselineCNN(
                        in_features=train_x.shape[1],
                        num_classes=len(class_names),
                    )
                model = _train_model(
                    model,
                    train_x,
                    _encode_labels(
                        source.labels.iloc[train_indices],
                        class_names,
                    ),
                    epochs=10,
                    batch_size=128,
                    learning_rate=1e-3,
                    device=device,
                    seed=seed,
                )

                if subset == "all":
                    selected_indices = list(range(train_x.shape[1]))
                    ranked_features = list(
                        output["feature_names"]
                    )
                else:
                    ranked_features = source_shap_ranking(
                        model,
                        train_x,
                        source_test_x,
                        list(output["feature_names"]),
                    )
                    selected_count = 5 if subset == "top5" else 3
                    ranked_features = ranked_features[:selected_count]
                    selected_indices = [
                        list(output["feature_names"]).index(name)
                        for name in ranked_features
                    ]

                    if model_name == "dsc":
                        model = LightweightDSCCNN(
                            in_features=len(selected_indices),
                            num_classes=len(class_names),
                        )
                    else:
                        model = BaselineCNN(
                            in_features=len(selected_indices),
                            num_classes=len(class_names),
                        )
                    model = _train_model(
                        model,
                        train_x[:, selected_indices],
                        _encode_labels(
                            source.labels.iloc[train_indices],
                            class_names,
                        ),
                        epochs=10,
                        batch_size=128,
                        learning_rate=1e-3,
                        device=device,
                        seed=seed,
                    )

                target_predictions = _predict(
                    model,
                    target_x[:, selected_indices],
                    device,
                )
                cross_accuracy = float(
                    accuracy_score(target_y, target_predictions)
                )
                fraction_netflix = float(
                    np.mean(target_predictions == 0)
                )
                per_seed_accuracy.append(cross_accuracy)
                per_seed_fraction_netflix.append(fraction_netflix)
                per_seed_details.append(
                    {
                        "seed": seed,
                        "cross_accuracy": cross_accuracy,
                        "fraction_predicted_netflix": fraction_netflix,
                        "selected_features": ranked_features,
                    }
                )

            accuracies = np.asarray(per_seed_accuracy)
            fractions = np.asarray(per_seed_fraction_netflix)
            output["experiments"][model_name][subset] = {
                "cross_accuracy_mean": float(np.mean(accuracies)),
                "cross_accuracy_std": float(np.std(accuracies, ddof=1)),
                "cross_accuracy_min": float(np.min(accuracies)),
                "cross_accuracy_max": float(np.max(accuracies)),
                "fraction_predicted_netflix_mean": float(np.mean(fractions)),
                "fraction_predicted_netflix_std": float(
                    np.std(fractions, ddof=1)
                ),
                "per_seed": per_seed_details,
            }

    destination = ROOT / "results-final" / "seed_instability"
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "seed_instability.json"
    with report_path.open("w", encoding="utf-8") as report:
        json.dump(output, report, indent=2, allow_nan=False)
        report.write("\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
