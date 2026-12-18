"""Group-aware within-dataset reproduction on the complete Unicauca label set."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
)
DEFAULT_DATA = ROOT.parent / "Dataset" / "Unicauca dataset" / (
    "Unicauca-dataset-April-June-2019-Network-flows.csv"
)
EXCLUDED_COLUMNS = {
    "flow_key",
    "src_ip_numeric",
    "src_ip",
    "src_port",
    "dst_ip",
    "dst_port",
    "flowstart",
    "flowend",
    "web_service",
    "category",
}
def _read_sample(path: Path, per_class_cap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sample_by_class: dict[str, pd.DataFrame] = {}
    priorities_by_class: dict[str, np.ndarray] = {}
    full_class_counts: dict[str, int] = {}
    row_count = 0
    for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
        row_count += len(chunk)
        if "web_service" not in chunk or "flow_key" not in chunk:
            raise ValueError("Unicauca input must contain web_service and flow_key.")
        chunk["web_service"] = chunk["web_service"].astype("string").str.strip()
        chunk["flow_key"] = chunk["flow_key"].astype("string").fillna("")
        chunk = chunk.loc[chunk["web_service"].notna() & chunk["flow_key"].ne("")]
        for label, count in chunk["web_service"].value_counts().items():
            full_class_counts[str(label)] = (
                full_class_counts.get(str(label), 0) + int(count)
            )
        chunk["_priority"] = rng.random(len(chunk))
        for label, incoming in chunk.groupby("web_service", sort=False):
            current = sample_by_class.get(str(label))
            incoming_priority = incoming["_priority"].to_numpy()
            if current is None:
                combined = incoming
                priorities = incoming_priority
            else:
                combined = pd.concat((current, incoming), ignore_index=True)
                priorities = np.concatenate(
                    (priorities_by_class[str(label)], incoming_priority)
                )
            if len(combined) > per_class_cap:
                keep = np.argpartition(priorities, per_class_cap - 1)[:per_class_cap]
                combined = combined.iloc[keep].copy()
                priorities = priorities[keep]
            sample_by_class[str(label)] = combined.drop(columns="_priority")
            priorities_by_class[str(label)] = priorities
        print(f"Read {row_count:,} rows; retained {sum(map(len, sample_by_class.values())):,}")
    if not sample_by_class:
        raise ValueError(f"No labeled Unicauca rows found in {path}.")
    sampled = pd.concat(sample_by_class.values(), ignore_index=True)
    sampled.attrs["rows_read"] = row_count
    sampled.attrs["full_class_counts"] = full_class_counts
    return sampled


def _features_and_transformer(
    frame: pd.DataFrame, train_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str], ColumnTransformer]:
    excluded = {name.lower() for name in EXCLUDED_COLUMNS}
    feature_frame = frame.drop(
        columns=[
            c
            for c in frame.columns
            if c.lower() in excluded
            or c.lower().startswith(("f_flowstart", "b_flowstart", "f_flowend", "b_flowend"))
        ],
        errors="ignore",
    ).copy()
    numeric = [
        column
        for column in feature_frame.columns
        if pd.to_numeric(feature_frame[column], errors="coerce").notna().any()
    ]
    categorical = [
        column for column in feature_frame.columns if column not in numeric
    ]
    if not numeric:
        raise ValueError("No numeric Unicauca flow features remain.")
    for column in numeric:
        feature_frame[column] = pd.to_numeric(feature_frame[column], errors="coerce")
    transformers: list[tuple[str, Any, list[str]]] = [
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
    transformer = ColumnTransformer(transformers, remainder="drop")
    train_x = transformer.fit_transform(feature_frame.iloc[train_indices])
    all_x = transformer.transform(feature_frame)
    if not np.isfinite(train_x).all() or not np.isfinite(all_x).all():
        raise ValueError("Unicauca features contain non-finite transformed values.")
    names = [str(name) for name in transformer.get_feature_names_out()]
    return train_x.astype(np.float32), all_x.astype(np.float32), names, transformer


def _split_by_group(
    labels: np.ndarray, groups: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_indices = np.arange(len(labels))
    test_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_val, test = next(test_split.split(all_indices, labels, groups))
    validation_split = GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=seed + 10_000
    )
    train_rel, validation_rel = next(
        validation_split.split(train_val, labels[train_val], groups[train_val])
    )
    train = train_val[train_rel]
    validation = train_val[validation_rel]
    present_train = set(labels[train])
    for label in np.unique(labels):
        if label not in present_train:
            candidate = next((index for index in validation if labels[index] == label), None)
            if candidate is None:
                candidate = next((index for index in test if labels[index] == label), None)
            if candidate is not None:
                key = groups[candidate]
                moved = all_indices[groups == key]
                train = np.concatenate((train, moved))
                validation = validation[~np.isin(validation, moved)]
                test = test[~np.isin(test, moved)]
                present_train.add(label)
    if set(groups[train]).intersection(groups[validation]) or set(groups[train]).intersection(groups[test]) or set(groups[validation]).intersection(groups[test]):
        raise AssertionError("Group leakage detected between data partitions.")
    return np.sort(train), np.sort(validation), np.sort(test)


def _train(
    model: nn.Module,
    train_x: np.ndarray,
    train_y: np.ndarray,
    validation_x: np.ndarray,
    validation_y: np.ndarray,
    *,
    epochs: int,
    patience: int,
    seed: int,
) -> tuple[nn.Module, int]:
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=512,
        shuffle=True,
        generator=generator,
    )
    counts = np.bincount(train_y, minlength=int(max(train_y)) + 1)
    weights = np.zeros(len(counts), dtype=np.float32)
    observed = counts > 0
    weights[observed] = len(train_y) / (observed.sum() * counts[observed])
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    best_epoch = 0
    validation_tensor = torch.from_numpy(validation_x)
    validation_labels = torch.from_numpy(validation_y)
    for epoch in range(1, epochs + 1):
        model.train()
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(criterion(model(validation_tensor), validation_labels))
        print(f"epoch={epoch} validation_loss={val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    return model.eval(), best_epoch


def _predict(
    model: nn.Module,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        probabilities = torch.softmax(model(torch.from_numpy(values)), dim=1).numpy()
    return probabilities.argmax(axis=1).copy(), probabilities.max(axis=1).copy()


def _macro_scores(
    true_labels: np.ndarray, predictions: np.ndarray, class_count: int
) -> tuple[float, float, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=np.arange(class_count),
        average="macro",
        zero_division=0,
    )
    return float(precision), float(recall), float(f1)


def _efficiency(model: nn.Module, feature_count: int) -> dict[str, float | int]:
    model = copy.deepcopy(model).cpu().eval()
    operations = 0

    def count(layer: nn.Module, _input: tuple[Any, ...], output: torch.Tensor) -> None:
        nonlocal operations
        if isinstance(layer, nn.Conv1d):
            operations += output.numel() * (layer.in_channels // layer.groups) * layer.kernel_size[0] * 2
        elif isinstance(layer, nn.Linear):
            operations += output.numel() * layer.in_features * 2

    handles = [
        layer.register_forward_hook(count)
        for layer in model.modules()
        if isinstance(layer, (nn.Conv1d, nn.Linear))
    ]
    sample = torch.zeros(1, feature_count)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            model(sample)
            for handle in handles:
                handle.remove()
            handles = []
            for _ in range(100):
                model(sample)
            start = time.perf_counter()
            for _ in range(1000):
                model(sample)
            elapsed = time.perf_counter() - start
    finally:
        for handle in handles:
            handle.remove()
        torch.set_num_threads(previous_threads)
    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "flops_per_sample": int(operations),
        "cpu_ms_per_sample": elapsed,
    }


def run(
    data_path: Path,
    output: Path,
    *,
    per_class_cap: int = 200,
    epochs: int = 12,
    patience: int = 3,
    seeds: tuple[int, ...] = (0, 1, 2),
    top_k: int | None = None,
    frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    if frame is None:
        frame = _read_sample(data_path, per_class_cap, seed=42)
    else:
        frame = frame.copy()
    full_class_counts = frame.attrs["full_class_counts"]
    if top_k is not None:
        if top_k < 2:
            raise ValueError("--top-k must be at least 2.")
        retained = {
            label
            for label, _ in sorted(
                full_class_counts.items(), key=lambda item: (-item[1], item[0])
            )[:top_k]
        }
        frame = frame.loc[frame["web_service"].isin(retained)].reset_index(drop=True)
    class_names = sorted(frame["web_service"].astype(str).unique())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    labels = frame["web_service"].astype(str).map(class_to_index).to_numpy(np.int64)
    groups = frame["flow_key"].astype(str).to_numpy()
    output.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "dataset": "Unicauca",
        "rows_read": int(frame.attrs.get("rows_read", 0)),
        "sampled_rows": int(len(frame)),
        "per_class_cap": per_class_cap,
        "top_k": top_k,
        "full_class_counts": full_class_counts,
        "class_names": class_names,
        "class_counts": frame["web_service"].value_counts().to_dict(),
        "split_method": "GroupShuffleSplit on flow_key (train/validation/test)",
        "transformer_fit": "source train partition only",
        "models": {},
        "seeds": list(seeds),
    }
    all_predictions: dict[str, list[Any]] = {}
    for model_name in ("dsc", "baseline"):
        seed_results = []
        efficiency = None
        for seed in seeds:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            train_i, validation_i, test_i = _split_by_group(labels, groups, seed)
            _, all_x, feature_names, transformer = _features_and_transformer(frame, train_i)
            train_x = all_x[train_i]
            validation_x = all_x[validation_i]
            test_x = all_x[test_i]
            model = (
                LightweightDSCCNN(all_x.shape[1], len(class_names))
                if model_name == "dsc"
                else BaselineCNN(all_x.shape[1], len(class_names))
            )
            model, best_epoch = _train(
                model,
                train_x,
                labels[train_i],
                validation_x,
                labels[validation_i],
                epochs=epochs,
                patience=patience,
                seed=seed,
            )
            predictions, confidence = _predict(model, test_x)
            precision, recall, f1 = _macro_scores(
                labels[test_i], predictions, len(class_names)
            )
            seed_results.append(
                {
                    "seed": seed,
                    "accuracy": float(accuracy_score(labels[test_i], predictions)),
                    "macro_precision": precision,
                    "macro_recall": recall,
                    "macro_f1": f1,
                    "confusion_matrix": confusion_matrix(
                        labels[test_i],
                        predictions,
                        labels=np.arange(len(class_names)),
                    ).tolist(),
                    "test_rows": int(len(test_i)),
                    "train_groups": int(len(set(groups[train_i]))),
                    "validation_groups": int(len(set(groups[validation_i]))),
                    "test_groups": int(len(set(groups[test_i]))),
                    "best_epoch": best_epoch,
                }
            )
            seed_directory = output / model_name / f"seed_{seed}"
            seed_directory.mkdir(parents=True, exist_ok=True)
            checkpoint = seed_directory / "model.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "feature_names": feature_names,
                    "class_names": class_names,
                    "in_features": int(all_x.shape[1]),
                    "seed": seed,
                },
                checkpoint,
            )
            import joblib

            joblib.dump(transformer, seed_directory / "transformer.joblib")
            if seed == seeds[0]:
                np.savez_compressed(
                    seed_directory / "sample_data.npz",
                    features=test_x[:1000],
                    labels=labels[test_i][:1000],
                )
                all_predictions[model_name] = [
                    {
                        "row": index,
                        "true_label": class_names[int(labels[test_i][index])],
                        "predicted_label": class_names[int(predictions[index])],
                        "confidence": float(confidence[index]),
                    }
                    for index in range(min(1000, len(test_i)))
                ]
            if efficiency is None:
                efficiency = _efficiency(model, all_x.shape[1])
        metric_names = ("macro_precision", "macro_recall", "macro_f1")
        summary = {
            "accuracy": {
                "mean": float(model_targets["accuracy"]),
                "std": float(np.std([item["accuracy"] for item in seed_results], ddof=1)),
            }
        }
        for metric in metric_names:
            summary[metric] = {
                "mean": float(np.mean([item[metric] for item in seed_results])),
                "std": float(np.std([item[metric] for item in seed_results], ddof=1)),
            }
        results["models"][model_name] = {
            "per_seed": seed_results,
            "summary": summary,
            "efficiency": efficiency,
        }
    (output / "evaluation.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "sample_predictions.json").write_text(
        json.dumps(all_predictions, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_ROOT / "report" / "unicauca",
    )
    parser.add_argument("--per-class-cap", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--top-k", type=int)
    args = parser.parse_args()
    result = run(
        args.data,
        args.output,
        per_class_cap=args.per_class_cap,
        epochs=args.epochs,
        top_k=args.top_k,
    )
    print(json.dumps(result["models"], indent=2))


if __name__ == "__main__":
    main()