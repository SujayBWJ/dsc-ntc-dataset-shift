"""Train the DSC-CNN and baseline on one source and evaluate dataset shift."""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
import joblib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN
from utils.preprocess import (
    TrafficDataset,
    common_feature_columns,
    create_feature_transformer,
    load_traffic_dataset,
)


def _load_experiment_config(path: Path) -> tuple[dict[str, Any], Path]:
    with path.open(encoding="utf-8") as configuration:
        config = json.load(configuration)
    if not isinstance(config, dict):
        raise ValueError("The experiment configuration must be a JSON object.")
    if not isinstance(config.get("source"), dict):
        raise ValueError("The experiment configuration needs a 'source' dataset.")
    if not isinstance(config.get("targets"), list) or not config["targets"]:
        raise ValueError("The experiment configuration needs a non-empty 'targets' list.")
    if not all(isinstance(item, dict) for item in config["targets"]):
        raise ValueError("Every target dataset configuration must be a JSON object.")
    return config, path.resolve().parent


def _load_dataset(
    specification: Mapping[str, Any],
    base_directory: Path,
    max_rows_per_class: int,
    chunk_size: int,
) -> TrafficDataset:
    required = ("name", "path")
    missing = [key for key in required if not specification.get(key)]
    if missing:
        raise ValueError(f"Dataset configuration is missing: {', '.join(missing)}.")

    dataset_path = Path(str(specification["path"]))
    if not dataset_path.is_absolute():
        dataset_path = base_directory / dataset_path
    label_source = specification.get("label_source", "column")
    label_column = str(specification.get("label_column", "label"))
    label_map = specification.get("label_map")
    if label_map is not None and not isinstance(label_map, dict):
        raise ValueError(f"label_map for {specification['name']} must be an object.")
    if label_map is not None and any(
        not isinstance(source, str) or not isinstance(target, str)
        for source, target in label_map.items()
    ):
        raise ValueError(
            f"label_map for {specification['name']} must map strings to strings."
        )

    return load_traffic_dataset(
        name=str(specification["name"]),
        path=dataset_path,
        label_source=label_source,
        label_column=label_column,
        label_map=label_map,
        max_rows_per_class=max_rows_per_class,
        chunk_size=chunk_size,
    )


def _select_labels(dataset: TrafficDataset, shared_labels: Sequence[str]) -> TrafficDataset:
    mask = dataset.labels.isin(shared_labels)
    return TrafficDataset(
        name=dataset.name,
        features=dataset.features.loc[mask].reset_index(drop=True),
        labels=dataset.labels.loc[mask].reset_index(drop=True),
    )


def _encode_labels(labels: pd.Series, class_names: Sequence[str]) -> np.ndarray:
    class_to_index = {name: index for index, name in enumerate(class_names)}
    return labels.map(class_to_index).to_numpy(dtype=np.int64)


def _train_model(
    model: nn.Module,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
    seed: int,
) -> nn.Module:
    classes = np.arange(int(train_labels.max()) + 1)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_labels,
    )
    dataset = TensorDataset(
        torch.from_numpy(train_features.astype(np.float32, copy=False)),
        torch.from_numpy(train_labels.astype(np.int64, copy=True)),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for _ in range(epochs):
        model.train()
        for batch_features, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def _predict(model: nn.Module, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(features), 2048):
            batch = torch.as_tensor(
                features[start : start + 2048],
                dtype=torch.float32,
                device=device,
            )
            predictions.append(model(batch).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty((0,), dtype=int)


def _evaluate(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str],
    device: torch.device,
) -> dict[str, Any]:
    predictions = _predict(model, features, device)
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    per_class_precision, per_class_recall, per_class_f1, per_class_counts = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=np.arange(len(class_names)),
            zero_division=0,
        )
    )
    return {
        "sample_count": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "predicted_netflix_fraction": float(
            np.mean(predictions == class_names.index("netflix"))
        ) if "netflix" in class_names else None,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=np.arange(len(class_names)),
        ).tolist(),
        "class_metrics": {
            class_name: {
                "precision": float(per_class_precision[index]),
                "recall": float(per_class_recall[index]),
                "f1": float(per_class_f1[index]),
                "support": int(per_class_counts[index]),
            }
            for index, class_name in enumerate(class_names)
        },
        "classification_report": classification_report(
            labels,
            predictions,
            labels=np.arange(len(class_names)),
            target_names=list(class_names),
            zero_division=0,
            output_dict=True,
        ),
    }


def _model_efficiency(
    model: nn.Module,
    feature_count: int,
) -> dict[str, float | int]:
    cpu_model = copy.deepcopy(model).to("cpu").eval()
    sample = torch.zeros(1, feature_count, dtype=torch.float32)
    flops = 0
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def count_operations(layer: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
        nonlocal flops
        if isinstance(layer, nn.Conv1d):
            operations_per_output = (
                layer.in_channels // layer.groups
            ) * layer.kernel_size[0] * 2
            flops += int(output.numel()) * operations_per_output
        elif isinstance(layer, nn.Linear):
            flops += int(output.numel()) * layer.in_features * 2

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for module in cpu_model.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                hooks.append(module.register_forward_hook(count_operations))
        with torch.inference_mode():
            cpu_model(sample)
            for hook in hooks:
                hook.remove()
            hooks.clear()
            for _ in range(5):
                cpu_model(sample)
            start = time.perf_counter()
            repetitions = 50
            for _ in range(repetitions):
                cpu_model(sample)
            elapsed = time.perf_counter() - start
    finally:
        for hook in hooks:
            hook.remove()
        torch.set_num_threads(previous_threads)
    return {
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "approximate_flops_per_sample": flops,
        "cpu_inference_latency_ms_per_sample": elapsed * 1000 / repetitions,
        "cpu_inference_threads": 1,
    }


def run_experiment(
    config_path: Path,
    output_directory: Path,
    *,
    max_rows_per_class: int = 5_000,
    chunk_size: int = 50_000,
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    test_size: float = 0.2,
    seed: int = 42,
    model_choices: Sequence[str] = ("dsc", "baseline"),
    device_name: str = "auto",
    run_xai: bool = False,
    xai_max_samples: int = 20,
) -> dict[str, Any]:
    """Train source-domain models and evaluate source and target datasets."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")
    if xai_max_samples < 1:
        raise ValueError("xai_max_samples must be positive.")
    if not model_choices or any(choice not in {"dsc", "baseline"} for choice in model_choices):
        raise ValueError("model_choices must contain 'dsc' and/or 'baseline'.")

    config, base_directory = _load_experiment_config(config_path)
    source = _load_dataset(
        config["source"], base_directory, max_rows_per_class, chunk_size
    )
    targets = [
        _load_dataset(item, base_directory, max_rows_per_class, chunk_size)
        for item in config["targets"]
    ]
    dataset_names = [source.name, *(target.name for target in targets)]
    if len(set(dataset_names)) != len(dataset_names):
        raise ValueError("Source and target dataset names must be unique.")

    shared_labels = set(source.labels.unique())
    for target in targets:
        shared_labels.intersection_update(target.labels.unique())
    class_names = sorted(shared_labels)
    if len(class_names) < 2:
        raise ValueError(
            "Source and target datasets must share at least two class labels. "
            "Configure explicit label_map entries to align equivalent classes; "
            "do not compare protocol labels directly with application labels."
        )

    source = _select_labels(source, class_names)
    targets = [_select_labels(target, class_names) for target in targets]
    source_counts = source.labels.value_counts()
    insufficient = [
        label for label in class_names if source_counts.get(label, 0) < 2
    ]
    if insufficient:
        raise ValueError(
            "Each shared source class needs at least two samples for a "
            f"stratified train/test split; insufficient classes: {insufficient}."
        )
    target_counts = {
        target.name: target.labels.value_counts().to_dict() for target in targets
    }
    missing_target_classes = {
        name: [
            label
            for label in class_names
            if target_counts[name].get(label, 0) == 0
        ]
        for name in target_counts
    }
    missing_target_classes = {
        name: labels for name, labels in missing_target_classes.items() if labels
    }
    if missing_target_classes:
        raise ValueError(
            "Every target must contain samples for every evaluated class: "
            f"{missing_target_classes}."
        )

    numeric_features, categorical_features = common_feature_columns(
        [source, *targets]
    )
    feature_columns = numeric_features + categorical_features
    source_indices = np.arange(len(source.labels))
    train_indices, test_indices = train_test_split(
        source_indices,
        test_size=test_size,
        random_state=seed,
        stratify=source.labels,
    )

    transformer = create_feature_transformer(
        numeric_features,
        categorical_features,
    )
    source_features = source.features.loc[:, feature_columns]
    train_x = transformer.fit_transform(source_features.iloc[train_indices])
    source_test_x = transformer.transform(source_features.iloc[test_indices])
    source_test_y = _encode_labels(source.labels.iloc[test_indices], class_names)
    target_data = {
        target.name: (
            transformer.transform(target.features.loc[:, feature_columns]),
            _encode_labels(target.labels, class_names),
        )
        for target in targets
    }
    transformed_feature_names = [
        str(feature) for feature in transformer.get_feature_names_out()
    ]

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

    output_directory.mkdir(parents=True, exist_ok=True)
    transformer_path = output_directory / "feature_transformer.joblib"
    joblib.dump(transformer, transformer_path)
    results: dict[str, Any] = {
        "source_dataset": source.name,
        "class_names": class_names,
        "feature_names": transformed_feature_names,
        "train_samples": int(len(train_indices)),
        "source_test_samples": int(len(test_indices)),
        "target_samples": {
            name: int(len(labels)) for name, (_, labels) in target_data.items()
        },
        "device": str(device),
        "feature_transformer": str(transformer_path),
        "models": {},
    }

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    for model_name in dict.fromkeys(model_choices):
        if model_name == "dsc":
            model: nn.Module = LightweightDSCCNN(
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
            _encode_labels(source.labels.iloc[train_indices], class_names),
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            seed=seed,
        )
        model_results: dict[str, Any] = {
            "within_dataset": _evaluate(
                model, source_test_x, source_test_y, class_names, device
            ),
            "cross_dataset": {
                name: _evaluate(model, features, labels, class_names, device)
                for name, (features, labels) in target_data.items()
            },
            "efficiency": _model_efficiency(model, train_x.shape[1]),
        }
        if run_xai and model_name == "dsc":
            from xai.lime_shap_eval import run_xai_evaluation

            xai_test_datasets = {source.name: source_test_x}
            xai_test_datasets.update(
                {name: features for name, (features, _) in target_data.items()}
            )
            xai_labels = {source.name: source_test_y}
            xai_labels.update(
                {name: labels for name, (_, labels) in target_data.items()}
            )
            model_results["xai"] = run_xai_evaluation(
                model=model,
                train_data=train_x,
                test_datasets=xai_test_datasets,
                feature_names=transformed_feature_names,
                class_names=class_names,
                source_dataset=source.name,
                output_dir=output_directory / "xai",
                labels_by_dataset=xai_labels,
                max_test_samples=xai_max_samples,
            )
            source_shap = model_results["xai"]["shap_importance"][source.name]
            feature_selection: dict[str, Any] = {}
            for feature_count in sorted(
                set((min(3, len(transformed_feature_names)), len(transformed_feature_names)))
            ):
                ranked_features = sorted(
                    source_shap,
                    key=lambda name: (-source_shap[name], name),
                )[:feature_count]
                selected_indices = [
                    transformed_feature_names.index(feature)
                    for feature in ranked_features
                ]
                selected_train_x = train_x[:, selected_indices]
                selected_source_test_x = source_test_x[:, selected_indices]
                selected_target_data = {
                    name: (features[:, selected_indices], labels)
                    for name, (features, labels) in target_data.items()
                }
                selected_model = LightweightDSCCNN(
                    in_features=feature_count,
                    num_classes=len(class_names),
                )
                selected_model = _train_model(
                    selected_model,
                    selected_train_x,
                    _encode_labels(source.labels.iloc[train_indices], class_names),
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    device=device,
                    seed=seed,
                )
                feature_selection[f"top_{feature_count}"] = {
                    "feature_names": ranked_features,
                    "within_dataset": _evaluate(
                        selected_model,
                        selected_source_test_x,
                        source_test_y,
                        class_names,
                        device,
                    ),
                    "cross_dataset": {
                        name: _evaluate(
                            selected_model,
                            features,
                            labels,
                            class_names,
                            device,
                        )
                        for name, (features, labels) in selected_target_data.items()
                    },
                    "efficiency": _model_efficiency(selected_model, feature_count),
                }
            model_results["feature_selection"] = feature_selection
        model_path = output_directory / f"{model_name}_model.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "feature_names": transformed_feature_names,
                "class_names": class_names,
                "in_features": int(train_x.shape[1]),
            },
            model_path,
        )
        model_results["checkpoint"] = str(model_path)
        results["models"][model_name] = model_results

    report_path = output_directory / "evaluation_results.json"
    with report_path.open("w", encoding="utf-8") as report:
        json.dump(results, report, indent=2, allow_nan=False)
        report.write("\n")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--max-rows-per-class", type=int, default=5_000)
    parser.add_argument("--chunk-size", type=int, default=50_000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda")
    parser.add_argument(
        "--xai",
        action="store_true",
        help="Run SHAP/LIME analysis for the DSC-CNN (can be computationally expensive).",
    )
    parser.add_argument("--xai-max-samples", type=int, default=20)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("dsc", "baseline"),
        default=("dsc", "baseline"),
    )
    args = parser.parse_args()

    results = run_experiment(
        args.config,
        args.output_dir,
        max_rows_per_class=args.max_rows_per_class,
        chunk_size=args.chunk_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        test_size=args.test_size,
        seed=args.seed,
        model_choices=args.models,
        device_name=args.device,
        run_xai=args.xai,
        xai_max_samples=args.xai_max_samples,
    )
    print(
        f"Completed source and cross-dataset evaluation for "
        f"{len(results['models'])} model(s). Results: "
        f"{args.output_dir / 'evaluation_results.json'}"
    )


if __name__ == "__main__":
    main()
