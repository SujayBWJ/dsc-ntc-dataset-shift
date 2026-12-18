"""Diagnose Unicauca imbalance and evaluate top-K label subsets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from unicauca_reproduction import (
    DEFAULT_DATA,
    _features_and_transformer,
    _read_sample,
    _split_by_group,
    run,
)


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
)
OUTPUT = RESULTS_ROOT / "unicauca_diagnosis"
CAP = 200
SEEDS = (0, 1, 2)


def _metrics(labels: np.ndarray, predictions: np.ndarray, class_count: int) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(class_count),
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def _write_confusions(
    result: dict[str, Any], dataset_dir: Path
) -> None:
    class_names = result["class_names"]
    for model, model_result in result["models"].items():
        for seed_result in model_result["per_seed"]:
            destination = dataset_dir / model / f"seed_{seed_result['seed']}" / "confusion_matrix.csv"
            destination.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                seed_result["confusion_matrix"],
                index=pd.Index(class_names, name="true_label"),
                columns=pd.Index(class_names, name="predicted_label"),
            ).to_csv(destination)


def _summarize_topk(topk_results: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for k_label, result in topk_results.items():
        for model, model_result in result["models"].items():
            row: dict[str, Any] = {
                "experiment": f"top-{k_label}",
                "model": model,
                "seed_count": len(model_result["per_seed"]),
                "confusion_matrices": (
                    f"results-final-v2/unicauca_diagnosis/{k_label}/{model}/seed_*/confusion_matrix.csv"
                ),
            }
            for metric, summary in model_result["summary"].items():
                row[f"{metric}_mean"] = summary["mean"]
                row[f"{metric}_std"] = summary["std"]
            rows.append(row)
    return rows


def _markdown_table(frame: pd.DataFrame) -> str:
    values = frame.astype(object).where(frame.notna(), "n/a")
    headers = list(values.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in values.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = _read_sample(DEFAULT_DATA, CAP, seed=42)
    full_counts = frame.attrs["full_class_counts"]
    class_names = sorted(frame["web_service"].astype(str).unique())
    class_to_index = {name: index for index, name in enumerate(class_names)}
    labels = frame["web_service"].astype(str).map(class_to_index).to_numpy(np.int64)
    groups = frame["flow_key"].astype(str).to_numpy()
    train_i, validation_i, test_i = _split_by_group(labels, groups, 0)
    train_x, all_x, _, _ = _features_and_transformer(frame, train_i)
    test_x = all_x[test_i]
    top20_labels = [
        label
        for label, _ in sorted(full_counts.items(), key=lambda item: (-item[1], item[0]))[:20]
    ]
    distribution = []
    for label in top20_labels:
        sampled_mask = frame["web_service"].astype(str).eq(label).to_numpy()
        class_index = class_to_index[label]
        distribution.append(
            {
                "label": label,
                "raw_dataset_count": full_counts[label],
                "sampled_count": int(sampled_mask.sum()),
                "train_count": int(np.sum(labels[train_i] == class_index)),
                "validation_count": int(np.sum(labels[validation_i] == class_index)),
                "test_count": int(np.sum(labels[test_i] == class_index)),
            }
        )
    distribution_frame = pd.DataFrame(distribution)
    distribution_frame.to_csv(OUTPUT / "label_distribution_top20.csv", index=False)
    sampled_counts = frame["web_service"].value_counts()
    rare_sampled = int((sampled_counts < 10).sum())
    rare_raw = int(sum(count < 10 for count in full_counts.values()))
    test_counts = np.bincount(labels[test_i], minlength=len(class_names))
    majority_accuracy = float(test_counts.max() / len(test_i))

    forest = RandomForestClassifier(
        n_estimators=200,
        random_state=0,
        n_jobs=-1,
    )
    forest.fit(train_x, labels[train_i])
    forest_predictions = forest.predict(test_x)
    rf_metrics = _metrics(labels[test_i], forest_predictions, len(class_names))
    rf_output = {
        "n_estimators": 200,
        "seed": 0,
        "same_group_split_seed": 0,
        "feature_count": int(train_x.shape[1]),
        "train_samples": int(len(train_i)),
        "test_samples": int(len(test_i)),
        "class_count": int(len(class_names)),
        **rf_metrics,
        "majority_class_accuracy": majority_accuracy,
        "labels_fewer_than_10_sampled": rare_sampled,
        "labels_fewer_than_10_raw": rare_raw,
    }
    (OUTPUT / "random_forest.json").write_text(
        json.dumps(rf_output, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    topk_results: dict[str, dict[str, Any]] = {}
    for k in (10, 15):
        destination = OUTPUT / f"top_{k}"
        result = run(
            DEFAULT_DATA,
            destination,
            per_class_cap=CAP,
            epochs=12,
            seeds=SEEDS,
            top_k=k,
            frame=frame,
        )
        _write_confusions(result, destination)
        topk_results[str(k)] = result
    (OUTPUT / "top_k_results.json").write_text(
        json.dumps(topk_results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    rows: list[dict[str, Any]] = [
        {
            "experiment": "all-141-label RandomForest",
            "model": "RandomForest (200 trees)",
            "seed_count": 1,
            "accuracy_mean": rf_metrics["accuracy"],
            "accuracy_std": 0.0,
            "macro_precision_mean": rf_metrics["macro_precision"],
            "macro_precision_std": 0.0,
            "macro_recall_mean": rf_metrics["macro_recall"],
            "macro_recall_std": 0.0,
            "macro_f1_mean": rf_metrics["macro_f1"],
            "macro_f1_std": 0.0,
            "confusion_matrices": "not requested for RandomForest",
        }
    ]
    rows.extend(_summarize_topk(topk_results))
    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(OUTPUT / "diagnostic_metrics.csv", index=False)
    table = _markdown_table(metrics_frame)
    dist_table = _markdown_table(distribution_frame)
    conclusion = (
        f"- On the seed-0 group split, the majority-class test accuracy was {majority_accuracy:.2%}; "
        f"the 200-tree RandomForest reached {rf_metrics['accuracy']:.2%} accuracy and "
        f"{rf_metrics['macro_f1']:.4f} macro-F1.\n"
        f"- The sampled dataset has {rare_sampled} labels with fewer than 10 samples "
        f"({rare_raw} such labels in raw dataset counts); capped rows are {len(frame):,} across {len(class_names)} labels.\n"
        "- Compare the top-10/top-15 model metrics against that same-split RandomForest and majority baseline; the values describe this capped experiment, not the paper's protocol.\n"
    )
    report = (
        "# Unicauca result diagnosis\n\n"
        "All counts and scores below were computed in this run. The sample cap is "
        f"{CAP} rows per `web_service`; the split is grouped by `flow_key` "
        "(seed 0 for the diagnostic baseline; seeds 0, 1, 2 for top-K models). "
        "Preprocessing is fitted on each source-train partition only.\n\n"
        "## Same-split label distribution (seed 0)\n\n"
        + dist_table
        + "\n\n"
        + f"Labels with fewer than 10 samples: {rare_sampled} in the capped sample; "
        + f"{rare_raw} by full raw dataset counts. Majority-class test accuracy: "
        + f"{majority_accuracy:.4%} ({int(test_counts.max())}/{len(test_i)}).\n\n"
        + "## Model metrics\n\n"
        + table
        + "\n\n"
        + "Top-K confusion matrices are saved per model and seed at the paths shown in the table; their class order is in each `evaluation.json`.\n\n"
        + "## Plain-language conclusion (numbers only)\n\n"
        + conclusion
    )
    (RESULTS_ROOT / "unicauca_diagnosis.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
