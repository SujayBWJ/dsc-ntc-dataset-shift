"""Task 1: flow-level seed instability for UTMobileNet2021 to 5G."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import shap
import torch
import yaml
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from flow_experiment import CANONICAL_NUMERIC, parse_5g_flows, parse_ut_flows
from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN
from xai.lime_shap_eval import ModelWrapperForXAI, _normalize_shap_values


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"


def train_model(
    model: torch.nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dataset = TensorDataset(
        torch.as_tensor(train_x.astype(np.float32, copy=False)),
        torch.as_tensor(train_y.astype(np.int64, copy=False)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.CrossEntropyLoss()
    model.train()
    best_loss = float("inf")
    patience = 3
    stalled = 0
    for _ in range(epochs):
        epoch_loss = 0.0
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
        if epoch_loss < best_loss - 1e-4:
            best_loss = epoch_loss
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                break
    model.eval()
    return model


def predict(model: torch.nn.Module, features: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        return model(
            torch.as_tensor(features.astype(np.float32, copy=False))
        ).argmax(dim=1).cpu().numpy()


def shap_top_features(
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
    importance = _normalize_shap_values(
        values,
        sample_count=min(100, len(test_x)),
        feature_count=len(feature_names),
    )
    return [
        feature_names[index]
        for index in np.argsort(importance)[::-1]
    ]


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)
    global_config = config["global"]
    seeds = list(global_config["seeds"])
    seed_split = int(global_config["seed_split"])
    epochs = int(global_config["epochs"])
    batch_size = int(global_config["batch_size"])
    learning_rate = float(global_config["learning_rate"])

    source_x, source_y, source_groups = parse_ut_flows()
    target_x, target_y, target_groups = parse_5g_flows()

    source_x = source_x[CANONICAL_NUMERIC].copy()
    target_x = target_x[CANONICAL_NUMERIC].copy()
    source_labels = source_y.map({"netflix": 0, "youtube": 1}).to_numpy(
        dtype=np.int64
    )
    target_labels = target_y.map({"netflix": 0, "youtube": 1}).to_numpy(
        dtype=np.int64
    )

    indices = np.arange(len(source_labels))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed_split,
        stratify=source_labels,
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_x = imputer.fit_transform(source_x.iloc[train_indices])
    train_x = scaler.fit_transform(train_x)
    source_test_x = scaler.transform(imputer.transform(source_x.iloc[test_indices]))
    target_x_transformed = scaler.transform(imputer.transform(target_x))
    train_y = source_labels[train_indices]
    source_test_y = source_labels[test_indices]

    feature_names = CANONICAL_NUMERIC[:]
    base_model = LightweightDSCCNN(
        in_features=train_x.shape[1],
        num_classes=2,
    )
    base_model = train_model(
        base_model,
        train_x,
        train_y,
        seed=seed_split,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )
    ranked_features = shap_top_features(
        base_model,
        train_x,
        source_test_x,
        feature_names,
    )

    report = {
        "feature_space": "flow_level",
        "source_dataset": "UTMobileNet2021",
        "target_dataset": "5G-Traffic",
        "class_map": {"netflix": 0, "youtube": 1},
        "seeds": seeds,
        "source_train_samples": len(train_indices),
        "source_test_samples": len(test_indices),
        "target_samples": len(target_labels),
        "flow_cap_per_class": int(config["global"]["flow_cap_per_class"]),
        "ranked_features_source_train_only": ranked_features,
        "source_session_groups": len(source_groups),
        "target_session_groups": len(target_groups),
        "sampling_warning": (
            "Source and target flow data are sampled by source session/file "
            "selection before bounded flow aggregation. This run does not "
            "claim file-group cross-validation."
        ),
        "experiments": {},
    }

    for model_name in ("dsc", "baseline"):
        report["experiments"][model_name] = {}
        for subset_name, selected_features in (
            ("all", feature_names),
            ("top5", ranked_features[:5]),
            ("top3", ranked_features[:3]),
        ):
            selected_indices = [
                feature_names.index(feature)
                for feature in selected_features
            ]
            per_seed = []
            for seed in seeds:
                if model_name == "dsc":
                    model = LightweightDSCCNN(
                        in_features=len(selected_indices),
                        num_classes=2,
                    )
                else:
                    model = BaselineCNN(
                        in_features=len(selected_indices),
                        num_classes=2,
                    )
                model = train_model(
                    model,
                    train_x[:, selected_indices],
                    train_y,
                    seed=seed,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                )
                predictions = predict(
                    model,
                    target_x_transformed[:, selected_indices],
                )
                accuracy = float(
                    accuracy_score(target_labels, predictions)
                )
                netflix_fraction = float(np.mean(predictions == 0))
                per_seed.append(
                    {
                        "seed": seed,
                        "cross_accuracy": accuracy,
                        "fraction_predicted_netflix": netflix_fraction,
                        "selected_features": selected_features,
                    }
                )

            accuracies = np.asarray(
                [row["cross_accuracy"] for row in per_seed],
                dtype=float,
            )
            fractions = np.asarray(
                [row["fraction_predicted_netflix"] for row in per_seed],
                dtype=float,
            )
            report["experiments"][model_name][subset_name] = {
                "cross_accuracy_mean": float(np.mean(accuracies)),
                "cross_accuracy_std": float(np.std(accuracies, ddof=1)),
                "cross_accuracy_min": float(np.min(accuracies)),
                "cross_accuracy_max": float(np.max(accuracies)),
                "fraction_predicted_netflix_mean": float(np.mean(fractions)),
                "fraction_predicted_netflix_std": float(
                    np.std(fractions, ddof=1)
                ),
                "per_seed": per_seed,
            }

    destination = ROOT / "results-final" / "phase1"
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / "seed_instability_flow.json"
    with output_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
