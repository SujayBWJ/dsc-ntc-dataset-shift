"""LIME and SHAP evaluation helpers for trained DSC-CNN models."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .consistency_check import compute_top_k_overlap, export_consistency_report


def _as_feature_matrix(
    values: Any, feature_names: Sequence[str], argument_name: str
) -> np.ndarray:
    if not feature_names or any(
        not isinstance(name, str) or not name for name in feature_names
    ):
        raise ValueError("feature_names must contain non-empty strings.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_names must be unique.")

    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"{argument_name} must be a 2-D feature matrix.")
    if matrix.shape[0] == 0:
        raise ValueError(f"{argument_name} must contain at least one sample.")
    if matrix.shape[1] != len(feature_names):
        raise ValueError(
            f"{argument_name} has {matrix.shape[1]} features, "
            f"but {len(feature_names)} feature names were provided."
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"{argument_name} must contain only finite values.")
    return matrix


def _safe_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("dataset_name must be a non-empty string.")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    if not name:
        raise ValueError("dataset_name must contain at least one alphanumeric character.")
    return name


def _normalize_shap_values(
    shap_values: Any, sample_count: int, feature_count: int
) -> np.ndarray:
    """Return one mean-absolute attribution score per input feature."""
    values_by_class = shap_values if isinstance(shap_values, list) else [shap_values]
    class_importance: list[np.ndarray] = []

    for class_values in values_by_class:
        values = np.asarray(class_values)
        if values.ndim == 2:
            if values.shape != (sample_count, feature_count):
                raise ValueError(
                    "SHAP returned an unexpected 2-D attribution shape: "
                    f"{values.shape}."
                )
            importance = np.abs(values).mean(axis=0)
        elif values.ndim == 3:
            if values.shape[:2] == (sample_count, feature_count):
                importance = np.abs(values).mean(axis=(0, 2))
            elif values.shape[1:] == (sample_count, feature_count):
                importance = np.abs(values).mean(axis=(0, 1))
            elif values.shape[0] == sample_count and values.shape[2] == feature_count:
                importance = np.abs(values).mean(axis=(0, 1))
            else:
                raise ValueError(
                    "SHAP returned an unexpected 3-D attribution shape: "
                    f"{values.shape}."
                )
        else:
            raise ValueError(
                "SHAP attributions must be a 2-D or 3-D array; "
                f"received {values.ndim} dimensions."
            )
        class_importance.append(importance)

    if not class_importance:
        raise ValueError("SHAP returned no feature attributions.")
    return np.mean(np.stack(class_importance, axis=0), axis=0)


class ModelWrapperForXAI:
    """Adapt a PyTorch classifier to the probability API used by LIME/SHAP."""

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device | None = None,
        batch_size: int = 1024,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")

        self.model = model
        self.device = torch.device(device) if device is not None else model_device
        self.model.to(self.device)
        self.batch_size = batch_size
        self._was_training = model.training
        self.model.eval()

    def restore_training_state(self) -> None:
        """Restore the model mode that was active when the wrapper was created."""
        self.model.train(self._was_training)

    def predict_proba(self, x_numpy: Any) -> np.ndarray:
        """Return class probabilities for a 2-D NumPy-compatible input."""
        features = np.asarray(x_numpy, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("x_numpy must be a 2-D feature matrix.")
        if not np.isfinite(features).all():
            raise ValueError("x_numpy must contain only finite values.")

        batches: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(features), self.batch_size):
                batch = torch.as_tensor(
                    features[start : start + self.batch_size],
                    dtype=torch.float32,
                    device=self.device,
                )
                logits = self.model(batch)
                if logits.ndim != 2:
                    raise ValueError("The model must return 2-D class logits.")
                probabilities = torch.softmax(logits, dim=-1)
                batches.append(probabilities.cpu().numpy())

        if not batches:
            raise ValueError("x_numpy must contain at least one sample.")
        result = np.concatenate(batches, axis=0)
        if not np.isfinite(result).all():
            raise ValueError("The model returned non-finite class probabilities.")
        return result


def run_shap_evaluation(
    model: nn.Module,
    train_data: Any,
    test_data: Any,
    feature_names: Sequence[str],
    dataset_name: str,
    output_dir: str | Path = "results",
    background_size: int = 25,
    max_test_samples: int | None = 100,
    nsamples: int | str = "auto",
    batch_size: int = 1024,
) -> dict[str, float]:
    """Calculate mean absolute SHAP importance and save a bar plot and JSON."""
    if background_size < 1:
        raise ValueError("background_size must be positive.")
    if max_test_samples is not None and max_test_samples < 1:
        raise ValueError("max_test_samples must be positive or None.")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
    except ImportError as error:
        raise ImportError(
            "SHAP evaluation requires the project dependencies; "
            "install them with `pip install -r requirements.txt`."
        ) from error

    names = list(feature_names)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("feature_names must contain non-empty strings.")
    dataset_slug = _safe_name(dataset_name)
    train = _as_feature_matrix(train_data, names, "train_data")
    test = _as_feature_matrix(test_data, names, "test_data")
    if max_test_samples is not None:
        test = test[:max_test_samples]

    wrapper = ModelWrapperForXAI(model, batch_size=batch_size)
    try:
        background_count = min(background_size, len(train))
        background = shap.kmeans(train, background_count)
        explainer = shap.KernelExplainer(wrapper.predict_proba, background)
        shap_values = explainer.shap_values(test, nsamples=nsamples)
    finally:
        wrapper.restore_training_state()

    importance = _normalize_shap_values(
        shap_values, sample_count=len(test), feature_count=len(names)
    )
    importance_by_feature = {
        feature: float(score)
        for feature, score in zip(names, importance, strict=True)
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    order = np.argsort(importance)[::-1]
    displayed = order[: min(15, len(names))]
    figure_height = max(4.0, 0.35 * len(displayed))
    figure, axis = plt.subplots(figsize=(10, figure_height))
    axis.barh(
        [names[index] for index in displayed][::-1],
        importance[displayed][::-1],
        color="#2878B5",
    )
    axis.set_title(f"SHAP Feature Importance ({dataset_name})")
    axis.set_xlabel("Mean |SHAP Value|")
    figure.tight_layout()
    figure.savefig(destination / f"shap_summary_{dataset_slug.lower()}.png", dpi=300)
    plt.close(figure)

    with (destination / f"shap_importance_{dataset_slug.lower()}.json").open(
        "w", encoding="utf-8"
    ) as output:
        json.dump(
            {
                "dataset_name": dataset_name,
                "mean_absolute_shap_values": importance_by_feature,
            },
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")
    return importance_by_feature


def run_lime_evaluation(
    model: nn.Module,
    train_data: Any,
    test_sample: Any,
    class_names: Sequence[str],
    feature_names: Sequence[str],
    num_features: int = 10,
    batch_size: int = 1024,
    random_state: int = 42,
) -> list[tuple[str, float]]:
    """Return LIME's local feature contributions for one traffic sample."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError as error:
        raise ImportError(
            "LIME evaluation requires the project dependencies; "
            "install them with `pip install -r requirements.txt`."
        ) from error

    names = list(feature_names)
    labels = list(class_names)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("feature_names must contain non-empty strings.")
    if len(labels) < 2 or any(not isinstance(label, str) for label in labels):
        raise ValueError("class_names must contain at least two class labels.")
    if num_features < 1:
        raise ValueError("num_features must be positive.")

    train = _as_feature_matrix(train_data, names, "train_data")
    sample = np.asarray(test_sample, dtype=np.float32)
    if sample.ndim != 1 or sample.shape[0] != len(names):
        raise ValueError("test_sample must be a 1-D vector matching feature_names.")
    if not np.isfinite(sample).all():
        raise ValueError("test_sample must contain only finite values.")

    wrapper = ModelWrapperForXAI(model, batch_size=batch_size)
    try:
        explainer = LimeTabularExplainer(
            training_data=train,
            feature_names=names,
            class_names=labels,
            mode="classification",
            random_state=random_state,
        )
        probabilities = wrapper.predict_proba(sample.reshape(1, -1))
        if probabilities.shape[1] != len(labels):
            raise ValueError(
                f"The model returned {probabilities.shape[1]} classes, "
                f"but {len(labels)} class names were provided."
            )
        explanation = explainer.explain_instance(
            data_row=sample,
            predict_fn=wrapper.predict_proba,
            num_features=min(num_features, len(names)),
        )
        return [(str(feature), float(weight)) for feature, weight in explanation.as_list()]
    finally:
        wrapper.restore_training_state()


def run_xai_evaluation(
    model: nn.Module,
    train_data: Any,
    test_datasets: Mapping[str, Any],
    feature_names: Sequence[str],
    class_names: Sequence[str],
    source_dataset: str,
    output_dir: str | Path = "results",
    labels_by_dataset: Mapping[str, Sequence[int]] | None = None,
    k_list: Sequence[int] = (5, 10, 20),
    max_test_samples: int | None = 100,
    batch_size: int = 1024,
) -> dict[str, Any]:
    """Run SHAP per dataset, LIME on representative samples, and overlap checks.

    If true labels are supplied, LIME explains the first correctly and
    incorrectly classified sample found for each dataset. Otherwise, it
    explains the first sample.
    """
    if source_dataset not in test_datasets:
        raise ValueError("source_dataset must be present in test_datasets.")
    if not test_datasets:
        raise ValueError("test_datasets must contain at least one dataset.")

    names = list(feature_names)
    labels = list(class_names)
    if len(labels) < 2 or any(not isinstance(label, str) for label in labels):
        raise ValueError("class_names must contain at least two class labels.")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    shap_results: dict[str, dict[str, float]] = {}
    lime_results: dict[str, dict[str, list[tuple[str, float]]]] = {}
    seen_dataset_slugs: set[str] = set()

    for dataset_name, values in test_datasets.items():
        dataset_slug = _safe_name(dataset_name)
        if dataset_slug in seen_dataset_slugs:
            raise ValueError(
                f"Dataset name {dataset_name!r} collides with another output name."
            )
        seen_dataset_slugs.add(dataset_slug)
        full_test = _as_feature_matrix(values, names, f"{dataset_name} test data")
        true_labels: np.ndarray | None = None
        if labels_by_dataset is not None and dataset_name in labels_by_dataset:
            true_labels = np.asarray(labels_by_dataset[dataset_name])
            if true_labels.ndim != 1 or len(true_labels) != len(full_test):
                raise ValueError(
                    f"Labels for {dataset_name} must match its test samples."
                )
            if not np.issubdtype(true_labels.dtype, np.integer):
                raise ValueError(
                    f"Labels for {dataset_name} must be integer class indices."
                )

        test = full_test
        if max_test_samples is not None:
            test = test[:max_test_samples]
            if true_labels is not None:
                true_labels = true_labels[:max_test_samples]
        if true_labels is not None and (
            np.any(true_labels < 0) or np.any(true_labels >= len(labels))
        ):
            raise ValueError(
                f"Labels for {dataset_name} must match class_names indices."
            )
        shap_results[dataset_name] = run_shap_evaluation(
            model=model,
            train_data=train_data,
            test_data=test,
            feature_names=names,
            dataset_name=dataset_name,
            output_dir=destination,
            max_test_samples=None,
            batch_size=batch_size,
        )

        wrapper = ModelWrapperForXAI(model, batch_size=batch_size)
        try:
            predictions = wrapper.predict_proba(test).argmax(axis=1)
        finally:
            wrapper.restore_training_state()

        selected: list[tuple[str, int]] = []
        if true_labels is not None:
            correct = np.flatnonzero(predictions == true_labels)
            incorrect = np.flatnonzero(predictions != true_labels)
            if len(correct):
                selected.append(("correct", int(correct[0])))
            if len(incorrect):
                selected.append(("incorrect", int(incorrect[0])))
        if not selected:
            selected.append(("sample", 0))

        lime_results[dataset_name] = {}
        for kind, sample_index in selected:
            lime_results[dataset_name][f"{kind}_{sample_index}"] = run_lime_evaluation(
                model=model,
                train_data=train_data,
                test_sample=test[sample_index],
                class_names=labels,
                feature_names=names,
                batch_size=batch_size,
            )
        with (destination / f"lime_explanations_{dataset_slug.lower()}.json").open(
            "w", encoding="utf-8"
        ) as output:
            json.dump(lime_results[dataset_name], output, indent=2, allow_nan=False)
            output.write("\n")

    source_importance = shap_results[source_dataset]
    consistency_results = {
        dataset_name: compute_top_k_overlap(
            source_importance,
            importance,
            k_list=k_list,
        )
        for dataset_name, importance in shap_results.items()
        if dataset_name != source_dataset
    }
    export_consistency_report(
        consistency_results,
        destination / "feature_overlap_results.json",
    )
    return {
        "shap_importance": shap_results,
        "lime_explanations": lime_results,
        "feature_overlap": consistency_results,
    }
