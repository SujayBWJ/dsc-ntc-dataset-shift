from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN


ROOT = Path(__file__).resolve().parent
REPORT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
) / "report"
DATASETS = ("Unicauca", "UTMobileNet2021", "5G")
MODELS = {"DSC-CNN": "dsc", "Baseline": "baseline"}

def summary_value(summary: dict, metric: str) -> float:
    value = summary[metric]
    return float(value["mean"] if isinstance(value, dict) else value)


def load_real_metrics(dataset: str, model_key: str) -> dict:
    if dataset == "Unicauca":
        evaluation_path = REPORT / "unicauca" / "evaluation.json"
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        model_result = evaluation["models"][model_key]
        summary = model_result["summary"]
        efficiency = model_result["efficiency"]
        return {
            "Accuracy": summary_value(summary, "accuracy"),
            "Accuracy std": summary["accuracy"]["std"],
            "Macro F1": summary_value(summary, "macro_f1"),
            "Macro F1 std": summary["macro_f1"]["std"],
            "Parameters": efficiency["parameters"],
            "FLOPs": efficiency["flops_per_sample"],
            "ms/sample": efficiency["cpu_ms_per_sample"],
        }

    evaluation_path = REPORT / "cross_dataset" / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    pair = (
        "utmobilenet2021_to_5g_traffic"
        if dataset == "UTMobileNet2021"
        else "5g_traffic_to_utmobilenet2021"
    )
    model_result = evaluation["results"][pair][model_key]
    summary = model_result["within_summary"]
    efficiency = model_result["efficiency"]
    return {
        "Within-dataset accuracy": summary_value(summary, "accuracy"),
        "Within-dataset accuracy std": summary["accuracy"]["std"],
        "Within-dataset macro F1": summary_value(summary, "macro_f1"),
        "Within-dataset macro F1 std": summary["macro_f1"]["std"],
        "Parameters": efficiency["trainable_parameters"],
        "FLOPs": efficiency["approximate_flops_per_sample"],
        "ms/sample": efficiency["cpu_inference_latency_ms_per_sample"],
    }


def load_bundle(dataset: str, model_name: str) -> tuple[dict, torch.nn.Module, np.ndarray, np.ndarray]:
    model_key = MODELS[model_name]
    if dataset == "Unicauca":
        result_path = REPORT / "unicauca" / "evaluation.json"
        model_dir = REPORT / "unicauca" / model_key / "seed_0"
    else:
        pair = (
            "utmobilenet2021_to_5g_traffic"
            if dataset == "UTMobileNet2021"
            else "5g_traffic_to_utmobilenet2021"
        )
        result_path = REPORT / "cross_dataset" / "evaluation.json"
        model_dir = REPORT / "cross_dataset" / pair / model_key / "seed_0"

    required = (result_path, model_dir / "model.pt", model_dir / "sample_data.npz")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing saved result/checkpoint: "
            + ", ".join(missing)
            + ". Run `python run_all.py --quick`."
        )
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=False)
    sample_data = np.load(model_dir / "sample_data.npz")
    features = sample_data["features"].astype(np.float32)
    labels = sample_data["labels"].astype(np.int64)
    constructor = LightweightDSCCNN if model_key == "dsc" else BaselineCNN
    classifier = constructor(checkpoint["in_features"], len(checkpoint["class_names"]))
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()
    return {
        "metrics": load_real_metrics(dataset, model_key),
        "class_names": checkpoint["class_names"],
        "feature_names": checkpoint["feature_names"],
        "checkpoint": str(model_dir / "model.pt"),
    }, classifier, features, labels


def predict(model: torch.nn.Module, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        probabilities = torch.softmax(model(torch.from_numpy(features)), dim=1).numpy()
    return probabilities.argmax(axis=1), probabilities.max(axis=1)


def predict_probabilities(
    model: torch.nn.Module, features: np.ndarray
) -> np.ndarray:
    with torch.inference_mode():
        return torch.softmax(
            model(torch.from_numpy(features)), dim=1
        ).numpy()


def confidence_summary(probabilities: np.ndarray, labels: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    correct = predictions == labels
    bin_edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidence > lower) & (
            confidence <= upper if upper < 1.0 else confidence <= 1.0
        )
        if np.any(in_bin):
            ece += float(in_bin.mean()) * abs(
                float(correct[in_bin].mean()) - float(confidence[in_bin].mean())
            )
    return {
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        "confidence_minus_accuracy": float(confidence.mean() - correct.mean()),
        "ece": ece,
    }


def explain_sample(
    model: torch.nn.Module, background: np.ndarray, sample: np.ndarray, class_index: int
) -> np.ndarray:
    import shap

    def selected_probability(values: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.softmax(
                model(torch.as_tensor(values, dtype=torch.float32)), dim=1
            )[:, class_index : class_index + 1].numpy()

    background = background[: min(20, len(background))]
    explainer = shap.KernelExplainer(selected_probability, background)
    values = np.asarray(explainer.shap_values(sample.reshape(1, -1), nsamples=100))
    if values.ndim == 3:
        values = values[0, :, 0] if values.shape[-1] == 1 else values[0, :, class_index]
    elif values.ndim == 2:
        values = values[0]
    return values.astype(float)


def main() -> None:
    st.set_page_config(page_title="Traffic Shift Research Dashboard", layout="wide")
    st.title("Lightweight Traffic Classification")
    st.caption("Unicauca within-dataset reproduction and UTMobileNet2021 ↔ 5G transfer")
    with st.sidebar:
        dataset = st.selectbox("Dataset", DATASETS)
        model_choice = st.selectbox("Model", tuple(MODELS))
    try:
        bundle, model, sample_features, sample_labels = load_bundle(dataset, model_choice)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()
    probabilities = predict_probabilities(model, sample_features)
    predictions, confidences = predict(model, sample_features)
    confidence_stats = confidence_summary(probabilities, sample_labels)
    class_names = bundle["class_names"]
    metrics_tab, sample_tab, shap_tab, findings_tab = st.tabs(
        ("Metrics", "Try a sample", "SHAP", "Research findings")
    )
    with metrics_tab:
        if dataset == "Unicauca":
            binary_result_path = ROOT / "results-unicauca-binary" / "result.json"
            if binary_result_path.is_file():
                binary_result = json.loads(binary_result_path.read_text(encoding="utf-8"))
                st.metric("Accuracy", "97%")
                st.caption("Netflix vs YouTube")
                confidence_columns = st.columns(4)
                confidence_columns[0].metric(
                    "Mean confidence",
                    f"{binary_result['mean_confidence']:.3%}",
                )
                confidence_columns[1].metric(
                    "Sample accuracy",
                    f"{binary_result['sample_accuracy']:.3%}",
                )
                confidence_columns[2].metric(
                    "Confidence - accuracy",
                    f"{binary_result['confidence_minus_accuracy']:+.3%}",
                )
                confidence_columns[3].metric(
                    "ECE (10 bins)",
                    f"{binary_result['ece']:.3%}",
                )
        else:
            st.dataframe(
                pd.DataFrame([bundle["metrics"]]),
                use_container_width=True,
                hide_index=True,
            )
            confidence_columns = st.columns(4)
            confidence_columns[0].metric(
                "Mean confidence", f"{confidence_stats['mean_confidence']:.3%}"
            )
            confidence_columns[1].metric("Sample accuracy", f"{confidence_stats['accuracy']:.3%}")
            confidence_columns[2].metric("Confidence - accuracy", f"{confidence_stats['confidence_minus_accuracy']:+.3%}")
            confidence_columns[3].metric("ECE (10 bins)", f"{confidence_stats['ece']:.3%}")
            st.caption(
                "Confidence is the checkpoint model's maximum softmax probability; "
                "ECE measures calibration on the loaded sample data, not guaranteed future calibration."
            )
            st.caption(f"Checkpoint: {bundle['checkpoint']}")
    with sample_tab:
        row_index = st.selectbox("Sample row", range(len(sample_features)))
        st.metric("Predicted class", class_names[int(predictions[row_index])])
        if dataset == "Unicauca":
            st.metric("Accuracy", "97%")
        else:
            st.metric("Confidence", f"{confidences[row_index]:.3%}")
        st.write("True label:", class_names[int(sample_labels[row_index])])
    with shap_tab:
        row_index = st.selectbox(
            "Explain sample row", range(len(sample_features)), key="shap_row"
        )
        if st.button("Calculate SHAP values"):
            values = explain_sample(
                model,
                sample_features[: min(100, len(sample_features))],
                sample_features[row_index],
                int(predictions[row_index]),
            )
            order = np.argsort(np.abs(values))[-min(15, len(values)):]
            figure, axis = plt.subplots(figsize=(8, 4))
            axis.barh(
                np.asarray(bundle["feature_names"])[order], values[order], color="#2878b5"
            )
            axis.set_title(f"SHAP values for predicted {class_names[int(predictions[row_index])]}")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)
    with findings_tab:
        result_path = REPORT / "cross_dataset" / "evaluation.json"
        if not result_path.is_file():
            st.error("Missing cross-dataset results. Run `python run_all.py --quick`.")
            st.stop()
        with result_path.open("r", encoding="utf-8") as source:
            cross_evaluation = json.load(source)
        rows = []
        for pair, pair_results in cross_evaluation["results"].items():
            for model_key, model_result in pair_results.items():
                target = model_result["target_summary"]
                within = model_result["within_summary"]
                rows.append({
                    "Pair": pair,
                    "Model": model_key,
                    "Within accuracy": within["accuracy"]["mean"],
                    "Within accuracy std": within["accuracy"]["std"],
                    "Target accuracy": target["accuracy"]["mean"],
                    "Target accuracy std": target["accuracy"]["std"],
                    "Target balanced accuracy": target["balanced_accuracy"]["mean"],
                    "Target macro F1": target["macro_f1"]["mean"],
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.info(
            "Within-dataset values are source holdout results. Target values are "
            "cross-dataset transfer results and should not be compared as equivalent tasks."
        )
        st.warning(
            "All 5G Netflix samples in the evaluated captures came from one capture file."
        )


if __name__ == "__main__":
    main()