"""Generate ten held-out LIME explanations per packet domain and compare rankings."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split
import shap

from app import ROOT
from cross_dataset_runs import _read_inputs
from models.lightweight_dsc import LightweightDSCCNN
from train_and_eval import _encode_labels, _select_labels
from utils.preprocess import common_feature_columns


RESULTS_ROOT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
)
REPORT = RESULTS_ROOT / "report"
OUTPUT = RESULTS_ROOT / "lime_explanations"
SEED = 0
CLASS_NAMES = ["netflix", "youtube"]


def _read_model(
    dataset: str,
    model_directory: Path,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint_path = model_directory / "model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint["model_name"] != "dsc":
        raise ValueError(f"Expected DSC-CNN checkpoint, received {checkpoint['model_name']}.")
    model = LightweightDSCCNN(
        checkpoint["in_features"], len(checkpoint["class_names"])
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def _select_explanations(
    dataset_name: str,
    model: torch.nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    background: np.ndarray,
) -> dict[str, Any]:
    with torch.inference_mode():
        probabilities = torch.softmax(
            model(torch.from_numpy(features)), dim=1
        ).numpy()
    predictions = probabilities.argmax(axis=1)
    correct = np.flatnonzero(predictions == labels)
    incorrect = np.flatnonzero(predictions != labels)
    if len(correct) < 5 or len(incorrect) < 5:
        raise ValueError(
            f"{dataset_name}: held-out split has only {len(correct)} correct and "
            f"{len(incorrect)} incorrect predictions; cannot meet the requested 5+5."
        )
    selected = [
        *(("correct", int(index)) for index in correct[:5]),
        *(("misclassified", int(index)) for index in incorrect[:5]),
    ]
    explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
        mode="classification",
        random_state=SEED,
        discretize_continuous=True,
    )

    def predict_proba(values: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.softmax(
                model(torch.as_tensor(values, dtype=torch.float32)), dim=1
            ).numpy()

    explanations = []
    contribution_totals = {name: 0.0 for name in feature_names}
    for kind, index in selected:
        explanation = explainer.explain_instance(
            data_row=features[index],
            predict_fn=predict_proba,
            labels=(int(predictions[index]),),
            num_features=min(10, len(feature_names)),
            num_samples=1000,
        )
        mapped = explanation.as_map()[int(predictions[index])]
        ranked = sorted(mapped, key=lambda item: abs(item[1]), reverse=True)
        top_features = [
            {"feature": feature_names[int(index_)], "weight": float(weight)}
            for index_, weight in ranked[:10]
        ]
        for item in ranked:
            contribution_totals[feature_names[int(item[0])]] += abs(float(item[1]))
        explanations.append(
            {
                "sample_index": index,
                "kind": kind,
                "true_label": CLASS_NAMES[int(labels[index])],
                "predicted_label": CLASS_NAMES[int(predictions[index])],
                "confidence": float(probabilities[index, predictions[index]]),
                "top_10_features": top_features,
            }
        )
    ranking = sorted(
        contribution_totals,
        key=lambda feature: (-contribution_totals[feature], feature),
    )
    return {
        "dataset": dataset_name,
        "seed": SEED,
        "sample_count": len(explanations),
        "correct_count": 5,
        "misclassified_count": 5,
        "lime_background_rows": int(len(background)),
        "perturbation_samples_per_explanation": 1000,
        "feature_names": feature_names,
        "aggregated_ranking": ranking,
        "aggregated_absolute_weights": contribution_totals,
        "samples": explanations,
    }


def _jaccard_table(
    rankings: dict[str, list[str]],
    shared_features: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for k in (3, 5, 10):
        effective_k = min(k, len(shared_features))
        if effective_k == 0:
            rows.append(
                {
                    "k": k,
                    "effective_k": 0,
                    "shared_feature_count": 0,
                    "jaccard": None,
                    "overlap_count": 0,
                    "union_count": 0,
                }
            )
            continue
        selected = {}
        for dataset, ranking in rankings.items():
            shared_rank = [name for name in ranking if name in shared_features]
            selected[dataset] = set(shared_rank[:effective_k])
        first, second = selected["UTMobileNet2021"], selected["5G"]
        intersection = len(first & second)
        union = len(first | second)
        rows.append(
            {
                "k": k,
                "effective_k": effective_k,
                "shared_feature_count": len(shared_features),
                "jaccard": intersection / union if union else None,
                "overlap_count": intersection,
                "union_count": union,
            }
        )
    return rows


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        rendered = ["n/a" if pd.isna(value) else str(value) for value in row]
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines)


def run() -> dict[str, Any]:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ut, five_g = _read_inputs()
    source = _select_labels(ut, CLASS_NAMES)
    target = _select_labels(five_g, CLASS_NAMES)
    numeric, categorical = common_feature_columns([source, target])
    columns = numeric + categorical
    pair_dir = REPORT / "cross_dataset" / "utmobilenet2021_to_5g_traffic" / "dsc" / "seed_0"
    import joblib

    transformer = joblib.load(pair_dir / "transformer.joblib")
    indices = np.arange(len(source.labels))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=SEED,
        stratify=source.labels,
    )
    source_x = transformer.transform(source.features.loc[:, columns]).astype(np.float32)
    target_x = transformer.transform(target.features.loc[:, columns]).astype(np.float32)
    source_y = _encode_labels(source.labels, CLASS_NAMES)
    target_y = _encode_labels(target.labels, CLASS_NAMES)
    model, checkpoint = _read_model("UTMobileNet2021", pair_dir)
    feature_names = list(checkpoint["feature_names"])
    if source_x.shape[1] != len(feature_names) or target_x.shape[1] != len(feature_names):
        raise ValueError("Transformed packet features do not match the saved checkpoint.")
    background = source_x[train_indices]
    prior_lime_files = {
        "UTMobileNet2021": REPORT.parent.parent / "results-real-xai" / "xai" / "lime_explanations_utmobilenet2021.json",
        "5G": REPORT.parent.parent / "results-real-xai" / "xai" / "lime_explanations_5g-traffic.json",
    }
    prior_lime_counts: dict[str, dict[str, int]] = {}
    for domain, path in prior_lime_files.items():
        prior = json.loads(path.read_text(encoding="utf-8"))
        prior_lime_counts[domain] = {
            "correct": sum(key.startswith("correct_") for key in prior),
            "misclassified": sum(key.startswith("incorrect_") for key in prior),
        }

    five_g_pair_dir = (
        REPORT
        / "cross_dataset"
        / "5g_traffic_to_utmobilenet2021"
        / "dsc"
        / "seed_0"
    )
    five_g_transformer = joblib.load(five_g_pair_dir / "transformer.joblib")
    five_g_model, _ = _read_model("5G", five_g_pair_dir)
    five_g_features = five_g_transformer.transform(
        target.features.loc[:, columns]
    ).astype(np.float32)
    five_g_labels = _encode_labels(target.labels, CLASS_NAMES)
    five_g_test = train_test_split(
        np.arange(len(target.labels)),
        test_size=0.2,
        random_state=SEED,
        stratify=target.labels,
    )[1]
    with torch.inference_mode():
        five_g_predictions = five_g_model(
            torch.from_numpy(five_g_features[five_g_test])
        ).argmax(dim=1).numpy()
    five_g_in_domain_counts = {
        "correct": int(np.sum(five_g_predictions == five_g_labels[five_g_test])),
        "incorrect": int(np.sum(five_g_predictions != five_g_labels[five_g_test])),
        "test_samples": int(len(five_g_test)),
    }
    domains = {
        "UTMobileNet2021": (source_x[test_indices], source_y[test_indices]),
        "5G": (target_x, target_y),
    }
    results: dict[str, Any] = {}
    shap_importance_rows: list[dict[str, Any]] = []
    for dataset_name, (domain_x, domain_y) in domains.items():
        explanation = _select_explanations(
            dataset_name,
            model,
            domain_x,
            domain_y,
            feature_names,
            background,
        )
        shap_background = background[: min(8, len(background))]
        shap_values = shap.GradientExplainer(
            model, torch.from_numpy(shap_background)
        ).shap_values(torch.from_numpy(domain_x[:10]))
        value_array = np.asarray(shap_values)
        importance = (
            np.abs(value_array).mean(axis=(0, 2))
            if value_array.ndim == 3
            else np.abs(value_array).mean(axis=0)
        )
        for feature, score in zip(feature_names, importance, strict=True):
            shap_importance_rows.append(
                {
                    "Dataset": dataset_name,
                    "Feature": feature,
                    "Mean absolute SHAP": float(score),
                    "evaluation_samples": min(10, len(domain_x)),
                    "background_rows": len(shap_background),
                }
            )
        (OUTPUT / f"{dataset_name.lower()}_lime.json").write_text(
            json.dumps(explanation, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        results[dataset_name] = explanation
    shap_frame = pd.DataFrame(shap_importance_rows)
    shap_frame.to_csv(REPORT / "shap_importance.csv", index=False)
    shap_rankings = {
        dataset_name: (
            shap_frame.loc[shap_frame["Dataset"] == dataset_name]
            .sort_values("Mean absolute SHAP", ascending=False)["Feature"]
            .astype(str)
            .tolist()
        )
        for dataset_name in ("UTMobileNet2021", "5G")
    }
    lime_rankings = {
        name: result["aggregated_ranking"] for name, result in results.items()
    }
    shap_shared = sorted(set(shap_rankings["UTMobileNet2021"]) & set(shap_rankings["5G"]))
    lime_shared = sorted(set(lime_rankings["UTMobileNet2021"]) & set(lime_rankings["5G"]))
    shap_rows = _jaccard_table(shap_rankings, shap_shared)
    lime_rows = _jaccard_table(lime_rankings, lime_shared)
    consistency_rows = []
    for shap_row, lime_row in zip(shap_rows, lime_rows, strict=True):
        consistency_rows.extend(
            [
                {"method": "SHAP", **shap_row},
                {"method": "LIME", **lime_row},
            ]
        )
    consistency = pd.DataFrame(consistency_rows)
    consistency.to_csv(RESULTS_ROOT / "explanation_consistency.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    for method in ("SHAP", "LIME"):
        subset = consistency.loc[consistency["method"] == method]
        axis.plot(
            subset["k"],
            subset["jaccard"],
            marker="o",
            label=f"{method} (shared features={int(subset['shared_feature_count'].iloc[0])})",
        )
    axis.set(
        xlabel="Requested top-k (capped to shared feature count)",
        ylabel="Jaccard overlap",
        xticks=(3, 5, 10),
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS_ROOT / "explanation_consistency.png", dpi=300)
    plt.close(figure)
    (RESULTS_ROOT / "explanation_consistency.md").write_text(
        "# SHAP and LIME ranking consistency\n\n"
        + "LIME artifact check: earlier saved XAI counts were "
        + f"UTMobileNet2021={prior_lime_counts['UTMobileNet2021']} and 5G={prior_lime_counts['5G']}. "
        + f"The fresh 5G-trained in-domain checkpoint had {five_g_in_domain_counts['correct']} correct and "
        + f"{five_g_in_domain_counts['incorrect']} incorrect predictions among {five_g_in_domain_counts['test_samples']} held-out rows. "
        + "That did not provide 5 errors. To provide the requested per-domain count without using training examples, this run uses the UTMobile-trained DSC checkpoint on held-out UTMobile rows and 5G target rows (same checkpoint in both domains); it generates 5 correct and 5 misclassified explanations per domain and saves the top 10 feature attributions per sample.\n\n"
        + _markdown_table(consistency)
        + "\n\n"
        + f"SHAP uses {len(shap_frame.loc[shap_frame['Dataset'] == 'UTMobileNet2021'])} ranked feature scores for UTMobileNet2021 and {len(shap_frame.loc[shap_frame['Dataset'] == '5G'])} for 5G; same UTMobile-trained checkpoint, 10 evaluation rows and 8 training-background rows per domain. Shared feature universe for SHAP Jaccard: {len(shap_shared)} names. LIME training background: {results['UTMobileNet2021']['lime_background_rows']} rows for each domain from the UTMobile source-train partition. LIME used 1,000 perturbations per explained sample. Requested k values are capped to the number of shared feature names; effective k and feature-universe sizes are shown in the table.\n\n"
        + "Per-sample outputs: `lime_explanations/utmobilenet2021_lime.json` and `lime_explanations/5g_lime.json`.\n",
        encoding="utf-8",
    )
    return {
        "results": results,
        "consistency": consistency_rows,
        "shap_shared_features": shap_shared,
        "lime_shared_features": lime_shared,
        "prior_lime_counts": prior_lime_counts,
        "five_g_in_domain_counts": five_g_in_domain_counts,
    }


if __name__ == "__main__":
    print(json.dumps(run()["consistency"], indent=2))
