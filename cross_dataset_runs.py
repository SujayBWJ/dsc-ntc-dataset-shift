"""Run five-seed packet-level UTMobileNet2021 and 5G evaluations."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN
from train_and_eval import (
    _encode_labels,
    _evaluate,
    _load_dataset,
    _model_efficiency,
    _select_labels,
    _train_model,
)
from utils.preprocess import (
    TrafficDataset,
    common_feature_columns,
    create_feature_transformer,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
) / "report" / "cross_dataset"
SEEDS = (0, 1, 2, 3, 4)
MODELS = ("dsc", "baseline")
ROW_CAP = 2000

def _read_inputs() -> tuple[TrafficDataset, TrafficDataset]:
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


def _summarize(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    values = np.asarray([row[field] for row in rows], dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def run() -> dict[str, Any]:
    ut, five_g = _read_inputs()
    datasets = {"UTMobileNet2021": ut, "5G-Traffic": five_g}
    output: dict[str, Any] = {
        "task": "packet-level bidirectional cross-dataset evaluation",
        "seeds": list(SEEDS),
        "row_cap_per_class": ROW_CAP,
        "sampling": "Existing packet loader caps rows while traversing files; no replacement.",
        "features": {},
        "results": {},
    }
    for source_name, target_name in (
        ("UTMobileNet2021", "5G-Traffic"),
        ("5G-Traffic", "UTMobileNet2021"),
    ):
        source = _select_labels(datasets[source_name], ("netflix", "youtube"))
        target = _select_labels(datasets[target_name], ("netflix", "youtube"))
        class_names = ["netflix", "youtube"]
        numeric, categorical = common_feature_columns([source, target])
        feature_columns = numeric + categorical
        pair_key = f"{source_name.lower().replace('-', '_')}_to_{target_name.lower().replace('-', '_')}"
        output["features"][pair_key] = {
            "numeric": numeric,
            "categorical": categorical,
            "source_rows": source.labels.value_counts().to_dict(),
            "target_rows": target.labels.value_counts().to_dict(),
        }
        pair_results: dict[str, Any] = {}
        for model_name in MODELS:
            seed_rows: list[dict[str, Any]] = []
            efficiency: dict[str, Any] | None = None
            for seed in SEEDS:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                train_indices, source_test_indices = train_test_split(
                    np.arange(len(source.labels)),
                    test_size=0.2,
                    random_state=seed,
                    stratify=source.labels,
                )
                transformer = create_feature_transformer(numeric, categorical)
                source_features = source.features.loc[:, feature_columns]
                train_x = transformer.fit_transform(
                    source_features.iloc[train_indices]
                ).astype(np.float32)
                source_test_x = transformer.transform(
                    source_features.iloc[source_test_indices]
                ).astype(np.float32)
                target_x = transformer.transform(
                    target.features.loc[:, feature_columns]
                ).astype(np.float32)
                train_y = _encode_labels(
                    source.labels.iloc[train_indices], class_names
                )
                source_test_y = _encode_labels(
                    source.labels.iloc[source_test_indices], class_names
                )
                target_y = _encode_labels(target.labels, class_names)
                model = (
                    LightweightDSCCNN(train_x.shape[1], len(class_names))
                    if model_name == "dsc"
                    else BaselineCNN(train_x.shape[1], len(class_names))
                )
                model = _train_model(
                    model,
                    train_x,
                    train_y,
                    epochs=10,
                    batch_size=128,
                    learning_rate=1e-3,
                    device=torch.device("cpu"),
                    seed=seed,
                )
                within_raw = _evaluate(
                    model,
                    source_test_x,
                    source_test_y,
                    class_names,
                    torch.device("cpu"),
                )
                cross_raw = _evaluate(
                    model,
                    target_x,
                    target_y,
                    class_names,
                    torch.device("cpu"),
                )
                within = within_raw
                cross = cross_raw
                seed_rows.append(
                    {
                        "seed": seed,
                        "within_dataset": within,
                        "target": cross,
                    }
                )
                seed_directory = OUTPUT / pair_key / model_name / f"seed_{seed}"
                seed_directory.mkdir(parents=True, exist_ok=True)
                feature_names = [
                    str(name) for name in transformer.get_feature_names_out()
                ]
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "model_name": model_name,
                        "feature_names": feature_names,
                        "class_names": class_names,
                        "in_features": int(train_x.shape[1]),
                        "seed": seed,
                    },
                    seed_directory / "model.pt",
                )
                joblib.dump(transformer, seed_directory / "transformer.joblib")
                if seed == SEEDS[0]:
                    np.savez_compressed(
                        seed_directory / "sample_data.npz",
                        features=source_test_x[:1000],
                        labels=source_test_y[:1000],
                    )
                    efficiency = _model_efficiency(model, train_x.shape[1])
                print(
                    f"{source_name}->{target_name} {model_name} seed={seed} "
                    f"within_acc={within['accuracy']:.4f} "
                    f"target_acc={cross['accuracy']:.4f} "
                    f"target_bal_acc={cross['balanced_accuracy']:.4f} "
                    f"pred_netflix={cross['predicted_netflix_fraction']:.4f}"
                )
            metrics = ("accuracy", "balanced_accuracy", "macro_f1", "predicted_netflix_fraction")
            pair_results[model_name] = {
                "per_seed": seed_rows,
                "within_summary": {
                    metric: _summarize(
                        [
                            {
                                metric: row["within_dataset"][
                                    "predicted_netflix_fraction"
                                    if metric == "predicted_netflix_fraction"
                                    else metric
                                ]
                            }
                            for row in seed_rows
                        ],
                        metric,
                    )
                    for metric in metrics
                },
                "target_summary": {
                    metric: _summarize(
                        [
                            {
                                metric: row["target"][
                                    "predicted_netflix_fraction"
                                    if metric == "predicted_netflix_fraction"
                                    else metric
                                ]
                            }
                            for row in seed_rows
                        ],
                        metric,
                    )
                    for metric in metrics
                },
                "efficiency": efficiency,
            }
        output["results"][pair_key] = pair_results
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "evaluation.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


if __name__ == "__main__":
    print(json.dumps(run()["results"], indent=2))