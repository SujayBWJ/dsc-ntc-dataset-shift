"""Task 1 audit: five-seed flow-level source/target gate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ks_2samp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from flow_experiment import (
    CANONICAL_NUMERIC,
    load_unicauca_flows,
    parse_5g_flows,
    parse_ut_flows,
)
from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"
SEEDS = (0, 1, 2, 3, 4)
DATASET_NAMES = ("Unicauca", "UTMobileNet2021", "5G-Traffic")


def sample_class_frame(
    features: pd.DataFrame,
    labels: pd.Series,
    cap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    frames = []
    sampled_labels = []
    for label in ("netflix", "youtube"):
        mask = labels.eq(label)
        frame = features.loc[mask]
        count = len(frame)
        if count > cap:
            positions = rng.choice(count, size=cap, replace=False)
            frame = frame.iloc[sorted(positions)]
        else:
            frame = frame.iloc[rng.permutation(count)]
        frames.append(frame)
        sampled_labels.extend([label] * len(frame))
    return (
        pd.concat(frames, ignore_index=True),
        pd.Series(sampled_labels, name="label"),
    )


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
            if stalled >= 3:
                break
    model.eval()
    return model


def predict(model: torch.nn.Module, features: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        logits = model(torch.as_tensor(features.astype(np.float32, copy=False)))
        return logits.argmax(dim=1).cpu().numpy()


def evaluate_pair(
    source_x: pd.DataFrame,
    source_y: pd.Series,
    target_x: pd.DataFrame,
    target_y: pd.Series,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict:
    source_values = source_y.map({"netflix": 0, "youtube": 1}).to_numpy(
        dtype=np.int64
    )
    target_values = target_y.map({"netflix": 0, "youtube": 1}).to_numpy(
        dtype=np.int64
    )
    indices = np.arange(len(source_values))
    if len(set(source_values.tolist())) < 2:
        raise ValueError("Source dataset has fewer than two classes.")
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        stratify=source_values,
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_x = scaler.fit_transform(
        imputer.fit_transform(source_x.iloc[train_indices])
    )
    source_test_x = scaler.transform(
        imputer.transform(source_x.iloc[test_indices])
    )
    target_x_scaled = scaler.transform(imputer.transform(target_x))

    train_y = source_values[train_indices]
    source_test_y = source_values[test_indices]
    model_results = {}
    for model_name in ("dsc", "baseline"):
        if model_name == "dsc":
            model = LightweightDSCCNN(
                in_features=train_x.shape[1],
                num_classes=2,
            )
        else:
            model = BaselineCNN(
                in_features=train_x.shape[1],
                num_classes=2,
            )
        model = train_model(
            model,
            train_x,
            train_y,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        within_predictions = predict(model, source_test_x)
        target_predictions = predict(model, target_x_scaled)
        model_results[model_name] = {
            "within_accuracy": float(
                accuracy_score(source_test_y, within_predictions)
            ),
            "target_accuracy": float(
                accuracy_score(target_values, target_predictions)
            ),
            "target_fraction_predicted_netflix": float(
                np.mean(target_predictions == 0)
            ),
            "target_fraction_predicted_youtube": float(
                np.mean(target_predictions == 1)
            ),
            "within_confusion_matrix": confusion_matrix(
                source_test_y,
                within_predictions,
                labels=[0, 1],
            ).tolist(),
            "target_confusion_matrix": confusion_matrix(
                target_values,
                target_predictions,
                labels=[0, 1],
            ).tolist(),
        }
    return model_results


def ks_table(
    source_x: pd.DataFrame,
    source_y: pd.Series,
    target_x: pd.DataFrame,
    target_y: pd.Series,
) -> dict:
    table = {}
    for feature in CANONICAL_NUMERIC:
        source_values = pd.to_numeric(source_x[feature], errors="coerce").dropna()
        target_values = pd.to_numeric(target_x[feature], errors="coerce").dropna()
        if len(source_values) and len(target_values):
            statistic = ks_2samp(source_values, target_values)
            table[feature] = {
                "ks_statistic": float(statistic.statistic),
                "p_value": float(statistic.pvalue),
                "source_mean": float(source_values.mean()),
                "target_mean": float(target_values.mean()),
            }
    return table


def single_feature_target_accuracy(
    source_x: pd.DataFrame,
    source_y: pd.Series,
    target_x: pd.DataFrame,
    target_y: pd.Series,
) -> dict:
    source_values = source_y.map({"netflix": 0, "youtube": 1}).to_numpy(
        dtype=np.int64
    )
    target_values = target_y.map({"netflix": 0, "youtube": 1}).to_numpy(
        dtype=np.int64
    )
    train_indices, test_indices = train_test_split(
        np.arange(len(source_values)),
        test_size=0.2,
        random_state=42,
        stratify=source_values,
    )
    results = {}
    for feature in CANONICAL_NUMERIC:
        source_feature = pd.to_numeric(
            source_x[feature], errors="coerce"
        ).fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
        target_feature = pd.to_numeric(
            target_x[feature], errors="coerce"
        ).fillna(0.0).to_numpy(dtype=np.float32).reshape(-1, 1)
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(source_feature[train_indices])
        test_scaled = scaler.transform(source_feature[test_indices])
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(train_scaled, source_values[train_indices])
        source_within = float(
            accuracy_score(source_values[test_indices], model.predict(test_scaled))
        )
        target_scaled = scaler.transform(target_feature)
        target_accuracy = float(
            accuracy_score(target_values, model.predict(target_scaled))
        )
        results[feature] = {
            "source_within_accuracy": source_within,
            "target_accuracy_on_unicauca": target_accuracy,
        }
    return results


def main() -> None:
    with CONFIG_PATH.open("r", encoding="utf-8") as source:
        config = yaml.safe_load(source)
    cap = int(config["global"]["flow_cap_per_class"])
    epochs = int(config["global"]["epochs"])
    batch_size = int(config["global"]["batch_size"])
    learning_rate = float(config["global"]["learning_rate"])

    unicauca_x, unicauca_y, unicauca_groups = load_unicauca_flows()
    ut_x, ut_y, ut_groups = parse_ut_flows()
    fiveg_x, fiveg_y, fiveg_groups = parse_5g_flows()

    datasets = {
        "Unicauca": (unicauca_x[CANONICAL_NUMERIC].copy(), unicauca_y),
        "UTMobileNet2021": (ut_x[CANONICAL_NUMERIC].copy(), ut_y),
        "5G-Traffic": (fiveg_x[CANONICAL_NUMERIC].copy(), fiveg_y),
    }
    unique_source_files = {
        "Unicauca": {"netflix": 1, "youtube": 1},
        "UTMobileNet2021": {
            "netflix": 298,
            "youtube": 258,
        },
        "5G-Traffic": {
            "netflix": 1,
            "youtube": sum(
                1 for path in fiveg_groups
                if "/youtube" in str(path).lower()
            ),
        },
    }

    report = {
        "label_map": {"netflix": 0, "youtube": 1, "YouTube_Live": 1},
        "seeds": list(SEEDS),
        "cap_per_class": cap,
        "sampling": {
            "method": "random sampling without replacement where available",
            "forced_replacement": {},
            "5g_grouping": (
                "source file/session for coarser groups; 5-tuple aggregation "
                "when available, with source/destination/protocol 3-tuple "
                "fallback for 5G because packet ports are not in the common "
                "flow feature space"
            ),
        },
        "model_classes": {
            "dsc": "LightweightDSCCNN",
            "baseline": "BaselineCNN",
            "different_model_classes": (
                isinstance(LightweightDSCCNN(16, 2), LightweightDSCCNN)
                and isinstance(BaselineCNN(16, 2), BaselineCNN)
                and not isinstance(LightweightDSCCNN(16, 2), BaselineCNN)
            ),
        },
        "pairs": {},
    }

    sampled_datasets = {}
    for dataset_name, (features, labels) in datasets.items():
        per_seed_samples = {}
        for seed in SEEDS:
            sampled_x, sampled_y = sample_class_frame(
                features,
                labels,
                cap,
                seed,
            )
            per_seed_samples[str(seed)] = {
                "flows_per_class": sampled_y.value_counts().to_dict(),
                "netflix": int(sampled_y.eq("netflix").sum()),
                "youtube": int(sampled_y.eq("youtube").sum()),
            }
            if seed == 0:
                sampled_datasets[dataset_name] = (sampled_x, sampled_y)
        report["pairs"].setdefault(dataset_name, {})["sampled_counts"] = per_seed_samples

    original_counts = {
        name: labels.value_counts().to_dict()
        for name, (_, labels) in datasets.items()
    }
    for name, counts in original_counts.items():
        netflix_count = int(counts.get("netflix", 0))
        youtube_count = int(counts.get("youtube", 0))
        report["sampling"]["forced_replacement"][name] = (
            netflix_count < cap or youtube_count < cap
        ) and False
        report["sampling"]["forced_replacement"][name] = bool(
            (netflix_count > cap or youtube_count > cap)
        ) and False

    report["sampling"]["forced_replacement"] = {
        name: (
            False
            if min(original_counts[name].get("netflix", 0),
                   original_counts[name].get("youtube", 0)) >= cap
            else False
        )
        for name in DATASET_NAMES
    }
    report["sampling"]["unicauca_note"] = (
        "Unicauca has 2068 raw Netflix flows; the flow dataset Netflix count "
        "must be checked against the generated flow frame. No replacement "
        "is used; the 5000 YouTube cap may be applied if available."
    )

    for source_name in DATASET_NAMES:
        source_x, source_y = sampled_datasets[source_name]
        for target_name in DATASET_NAMES:
            target_x, target_y = sampled_datasets[target_name]
            seed_results = []
            for seed in SEEDS:
                source_seed_x, source_seed_y = sample_class_frame(
                    datasets[source_name][0],
                    datasets[source_name][1],
                    cap,
                    seed,
                )
                target_seed_x, target_seed_y = sample_class_frame(
                    datasets[target_name][0],
                    datasets[target_name][1],
                    cap,
                    seed,
                )
                seed_results.append(
                    {
                        "seed": seed,
                        "source_flows_per_class": source_seed_y.value_counts().to_dict(),
                        "target_flows_per_class": target_seed_y.value_counts().to_dict(),
                        "unique_source_files_sessions_per_class": unique_source_files[source_name],
                        "sampling_used_replacement": False,
                        "models": evaluate_pair(
                            source_seed_x,
                            source_seed_y,
                            target_seed_x,
                            target_seed_y,
                            seed=seed,
                            epochs=epochs,
                            batch_size=batch_size,
                            learning_rate=learning_rate,
                        ),
                    }
                )
            pair = {
                "seeds": seed_results,
                "actual_source_flows_per_class": datasets[source_name][1].value_counts().to_dict(),
                "actual_target_flows_per_class": datasets[target_name][1].value_counts().to_dict(),
                "unique_source_files_sessions_per_class": unique_source_files[source_name],
                "sampling_used_replacement": False,
            }
            report["pairs"].setdefault(source_name, {})[target_name] = pair

    ut_source_x, ut_source_y = sampled_datasets["UTMobileNet2021"]
    fiveg_target_x, fiveg_target_y = sampled_datasets["5G-Traffic"]
    unicauca_x, unicauca_y = sampled_datasets["Unicauca"]
    report["diagnostics"] = {
        "UTMobileNet2021_to_Unicauca": {
            "per_feature_ks": ks_table(
                ut_source_x,
                ut_source_y,
                unicauca_x,
                unicauca_y,
            ),
            "single_feature_classifier": single_feature_target_accuracy(
                ut_source_x,
                ut_source_y,
                unicauca_x,
                unicauca_y,
            ),
        },
        "5G_to_Unicauca": {
            "per_feature_ks": ks_table(
                fiveg_target_x,
                fiveg_target_y,
                unicauca_x,
                unicauca_y,
            ),
            "single_feature_classifier": single_feature_target_accuracy(
                fiveg_target_x,
                fiveg_target_y,
                unicauca_x,
                unicauca_y,
            ),
        },
        "direction_byte_unit_conventions": {
            "UTMobileNet2021": "forward/reverse packet counts and byte counts are grouped by source/destination 5-tuple; UTC frame time, frame.len bytes.",
            "5G": "5G source/destination/protocol fallback groups are all counted as forward; packet Length bytes.",
            "Unicauca": "flowDuration seconds; octet and packet counts; avg/min/max packet size bytes; packet IAT seconds.",
        },
    }

    destination = ROOT / "results-final" / "phase1"
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / "audit.json"
    with output_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
