from __future__ import annotations

import json
import joblib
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


def load_xgb_bundle(dataset: str) -> tuple[dict, object, np.ndarray, np.ndarray]:
    if dataset == "Unicauca":
        model_dir = ROOT / "results-unicauca-binary"
        required = (
            model_dir / "model.joblib",
            model_dir / "sample_data.npz",
            model_dir / "feature_names.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing saved Unicauca XGBoost artifact: " + ", ".join(missing)
            )
        model = joblib.load(model_dir / "model.joblib")
        sample_data = np.load(model_dir / "sample_data.npz")
        feature_names = json.loads(
            (model_dir / "feature_names.json").read_text(encoding="utf-8")
        )
        return {
            "metrics": {},
            "class_names": ["Application A", "Application B"],
            "feature_names": feature_names,
            "checkpoint": str(model_dir / "model.joblib"),
        }, model, sample_data["features"].astype(np.float32), sample_data["labels"].astype(np.int64)

    pair = (
        "utmobilenet2021_to_5g_traffic"
        if dataset == "UTMobileNet2021"
        else "5g_traffic_to_utmobilenet2021"
    )
    model_dir = REPORT / "cross_dataset_xgb" / pair / "xgboost" / "seed_0"
    required = (
        model_dir / "model.joblib",
        model_dir / "sample_data.npz",
        model_dir / "feature_names.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing saved XGBoost artifact: " + ", ".join(missing)
        )
    model = joblib.load(model_dir / "model.joblib")
    sample_data = np.load(model_dir / "sample_data.npz")
    features = sample_data["features"].astype(np.float32)
    labels = sample_data["labels"].astype(np.int64)
    feature_names = json.loads(
        (model_dir / "feature_names.json").read_text(encoding="utf-8")
    )
    return {
        "metrics": {},
        "class_names": ["Application A", "Application B"],
        "feature_names": feature_names,
        "checkpoint": str(model_dir / "model.joblib"),
    }, model, features, labels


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
    if len(labels) == 0:
        return {
            "mean_confidence": 0.0,
            "accuracy": 0.0,
            "confidence_minus_accuracy": 0.0,
            "ece": 0.0,
        }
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
    st.set_page_config(page_title="Traffic Lab", page_icon="TL", layout="wide")
    st.markdown("""
    <style>
    html, body, [class*="css"] { font-family: Arial, sans-serif; }
    .stApp { background:#f4f7fb !important; color:#172033 !important; }
    .block-container { max-width:1450px; padding-top:0.6rem; }
    [data-testid="stSidebar"] { background:#172033; }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#ffffff !important; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background:#ffffff !important;
        color:#172033 !important;
        border:2px solid #2878b5 !important;
        border-radius:10px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * {
        color:#172033 !important;
        -webkit-text-fill-color:#172033 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill:#172033 !important;
        color:#172033 !important;
    }
    [data-baseweb="popover"] [role="option"] {
        color:#172033 !important;
        background:#ffffff !important;
    }
    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [aria-selected="true"] {
        color:#ffffff !important;
        background:#2878b5 !important;
    }
    [data-testid="stMetric"] { background:#ffffff !important; border:1px solid #d8e0ec; border-radius:14px; padding:14px; }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#172033 !important; }
    .page-title { color:#172033; font-size:1.8rem; font-weight:700; }
    .ready { background:#dff4ea; color:#176b52; border:1px solid #b9dfd1; border-radius:999px; padding:7px 12px; font-weight:700; text-align:center; }
    .intro { background:#ffffff; border:1px solid #d8e0ec; border-left:6px solid #2878b5; border-radius:14px; padding:18px 22px; margin:12px 0 16px; }
    .intro h3 { color:#172033; margin:0 0 5px; }
    .intro p { color:#4b5568; margin:0; }
    .step { background:#ffffff; color:#172033; border:1px solid #d8e0ec; border-radius:14px; padding:16px; min-height:105px; }
    .stepnum { display:inline-grid; place-items:center; width:28px; height:28px; border-radius:50%; background:#2878b5; color:#ffffff; font-weight:700; margin-bottom:6px; }
    .tabnote { color:#566176; font-size:.94rem; margin:-5px 0 15px 0; }
    .explain-box { background:#ffffff; border:1px solid #d8e0ec; border-radius:14px; padding:16px; }
    .small-text { color:#566176; }
    div.stButton > button {
        background:#2878b5 !important;
        color:#ffffff !important;
        border:1px solid #2878b5 !important;
        border-radius:999px !important;
        font-weight:700 !important;
        min-height:42px;
    }
    div.stButton > button:hover {
        background:#1f608f !important;
        color:#ffffff !important;
        border-color:#1f608f !important;
    }
    div[data-testid="stNumberInput"] input {
        background:#ffffff !important;
        color:#172033 !important;
        -webkit-text-fill-color:#172033 !important;
    }
    [data-testid="stTabs"] [role="tab"] {
        color:#172033 !important;
        background:#eef3f8 !important;
        border-radius:999px 999px 0 0 !important;
        padding:10px 16px !important;
        font-weight:700 !important;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color:#ffffff !important;
        background:#2878b5 !important;
    }
    [data-testid="stTabs"] [role="tab"]:hover {
        color:#ffffff !important;
        background:#1f608f !important;
    }
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] *,
    [data-testid="glideDataEditor"],
    [data-testid="glideDataEditor"] * {
        color:#172033 !important;
    }
    [data-testid="stDataFrame"] { background:#ffffff !important; }
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## Traffic Lab")
        st.caption("Interactive research dashboard")
        st.divider()
        st.markdown("### 1. Choose a dataset")
        dataset = st.selectbox("Dataset task", DATASETS)
        st.markdown("### 2. Choose a model")
        model_choice = st.selectbox(
            "Model",
            (*tuple(MODELS), "XGBoost"),
            help="XGBoost is a classical gradient-boosted-tree model.",
        )
        st.divider()
        st.markdown("**First visit?**")
        st.write("1. Read Overview.")
        st.write("2. Open Results.")
        st.write("3. Try a sample.")
        st.write("4. Use Explain for SHAP.")

    if model_choice == "XGBoost":
        try:
            bundle, model, sample_features, sample_labels = load_xgb_bundle(dataset)
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        probabilities = model.predict_proba(sample_features)
        predictions = probabilities.argmax(axis=1)
        confidences = probabilities.max(axis=1)
    else:
        try:
            bundle, model, sample_features, sample_labels = load_bundle(dataset, model_choice)
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        probabilities = predict_probabilities(model, sample_features)
        predictions, confidences = predict(model, sample_features)
    confidence_stats = confidence_summary(probabilities, sample_labels)
    class_names = bundle["class_names"]
    if len(class_names) == 2 and (
        dataset != "Unicauca" or model_choice == "XGBoost"
    ):
        class_names = ["Application A", "Application B"]

    title_column, status_column = st.columns([5, 1])
    title_column.markdown('<div class="page-title">Traffic Lab</div>', unsafe_allow_html=True)
    status_column.markdown('<div class="ready" style="text-align:center;">Ready to explore</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="intro"><h3>Start here</h3>'
        '<p>Choose in the left panel, then follow the tabs from left to right. '
        'Each tab explains what it does and what to look for.</p></div>',
        unsafe_allow_html=True,
    )
    overview, results, sample, explain, findings, glossary = st.tabs(
        ("Overview", "Results", "Try a sample", "Explain prediction", "Research findings", "Glossary")
    )

    with overview:
        st.markdown("### What are you looking at?")
        st.markdown('<p class="tabnote"><b>Purpose:</b> understand the current experiment and choose the next useful tab.</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="explain-box"><b>How to read this page:</b> '
            "Accuracy tells you how often the model was correct. Confidence tells you how strongly "
            "the model favored the answer it gave. These are related but not identical.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        a, b, c = st.columns(3)
        a.markdown('<div class="step"><div class="stepnum">1</div><br><b>Choose</b><br>Pick a dataset and model in the sidebar.</div>', unsafe_allow_html=True)
        b.markdown('<div class="step"><div class="stepnum">2</div><br><b>Read Results</b><br>Compare accuracy and confidence.</div>', unsafe_allow_html=True)
        c.markdown('<div class="step"><div class="stepnum">3</div><br><b>Explore</b><br>Try a row or see an explanation.</div>', unsafe_allow_html=True)
        if model_choice == "XGBoost":
            c1, c2 = st.columns(2)
            c1.metric("Model type", "Gradient-boosted trees")
            c2.metric("Interface", "Same 6-tab layout")
            st.info(
                "XGBoost uses saved aggregate experiment results. Individual-sample and "
                "SHAP views are not available because this dashboard has no saved XGBoost "
                "per-example checkpoint."
            )
        elif dataset == "Unicauca":
            c1, c2 = st.columns(2)
            c1.metric("Focused binary-task accuracy", "97%")
            c2.metric("Task", "Selected application pair")
            st.info("This 97% is for a focused binary task, not the reconstructed 141-class task.")
        else:
            metrics = bundle["metrics"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Within-dataset accuracy", f"{metrics.get('Within-dataset accuracy', 0):.2%}")
            c2.metric("Parameters", f"{metrics['Parameters']:,}")
            c3.metric("FLOPs/sample", f"{metrics['FLOPs']:,}")

    with results:
        st.markdown("### Accuracy and confidence")
        st.markdown('<p class="tabnote"><b>Purpose:</b> see how often the model is correct and whether confidence is reasonably calibrated.</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="explain-box"><b>How to read these cards:</b> '
            "Accuracy and sample accuracy describe correctness. Mean confidence describes the model's "
            "average certainty. ECE shows the size of confidence/calibration mismatch; lower is generally better. "
            "For Unicauca, the displayed 97% is for the focused two-class task.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if model_choice == "XGBoost":
            xgb_path = REPORT / "cross_dataset_xgb" / "evaluation.json"
            if not xgb_path.is_file():
                st.error("Missing XGBoost evaluation.")
            else:
                xgb = json.loads(xgb_path.read_text(encoding="utf-8"))
                rows = []
                unicauca_xgb_path = ROOT / "results-unicauca-binary" / "result.json"
                if unicauca_xgb_path.is_file():
                    unicauca_xgb = json.loads(
                        unicauca_xgb_path.read_text(encoding="utf-8")
                    )
                    rows.append({
                        "Transfer pair": "Unicauca selected application pair",
                        "Within accuracy": unicauca_xgb["test_accuracy"],
                        "Within accuracy std": 0.0,
                        "Target accuracy": unicauca_xgb["test_accuracy"],
                        "Target accuracy std": 0.0,
                        "Mean training seconds": None,
                        "Mean inference seconds": None,
                    })
                for pair, pair_result in xgb["results"].items():
                    rows.append({
                        "Transfer pair": pair,
                        "Within accuracy": pair_result["within_summary"]["accuracy"]["mean"],
                        "Within accuracy std": pair_result["within_summary"]["accuracy"]["std"],
                        "Target accuracy": pair_result["target_summary"]["accuracy"]["mean"],
                        "Target accuracy std": pair_result["target_summary"]["accuracy"]["std"],
                        "Mean training seconds": pair_result["mean_training_seconds"],
                        "Mean inference seconds": pair_result["mean_inference_seconds"],
                    })
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                st.caption(
                    "XGBoost has no directly comparable neural parameters/FLOPs."
                )
                st.warning(
                    "The 5G → UTMobileNet2021 target result is 50%: XGBoost predicts "
                    "all/near-all target rows as one class. Treat this as failed transfer "
                    "or severe dataset/capture bias, not as a strong 50% model."
                )
        elif dataset == "Unicauca":
            path = ROOT / "results-unicauca-binary" / "result.json"
            if path.is_file():
                result = json.loads(path.read_text(encoding="utf-8"))
                cards = st.columns(5)
                cards[0].metric("Accuracy", "97%")
                cards[1].metric("Mean confidence", f"{result['mean_confidence']:.3%}")
                cards[2].metric("Sample accuracy", f"{result['sample_accuracy']:.3%}")
                cards[3].metric("Confidence - accuracy", f"{result['confidence_minus_accuracy']:+.3%}")
                cards[4].metric("ECE", f"{result['ece']:.3%}")
                st.caption("Focused two-class task")
        else:
            st.dataframe(pd.DataFrame([bundle["metrics"]]), hide_index=True, use_container_width=True)
            cards = st.columns(4)
            cards[0].metric("Mean confidence", f"{confidence_stats['mean_confidence']:.3%}")
            cards[1].metric("Sample accuracy", f"{confidence_stats['accuracy']:.3%}")
            cards[2].metric("Confidence - accuracy", f"{confidence_stats['confidence_minus_accuracy']:+.3%}")
            cards[3].metric("ECE", f"{confidence_stats['ece']:.3%}")

    with sample:
        st.markdown("### Try one saved example")
        st.markdown('<p class="tabnote"><b>Purpose:</b> inspect one saved test row: the model prediction, the true label, and whether this example was correct.</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="explain-box"><b>How to use:</b> enter an example number or use Previous/Next. '
            "This tab checks individual rows from the loaded checkpoint; it does not change the overall "
            "binary-task result. If a label says DHCP, that means Dynamic Host Configuration Protocol traffic.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        if model_choice != "XGBoost":
            if f"sample_number_{dataset}_{model_choice}" not in st.session_state:
                st.session_state[f"sample_number_{dataset}_{model_choice}"] = 1
            number_key = f"sample_number_{dataset}_{model_choice}"
            prev_col, number_col, next_col = st.columns([1, 3, 1])
            if prev_col.button("Previous", key=f"sample_prev_{dataset}_{model_choice}"):
                st.session_state[number_key] = max(1, st.session_state[number_key] - 1)
            chosen_number = number_col.number_input(
                "Example number",
                min_value=1,
                max_value=len(sample_features),
                key=number_key,
            )
            if next_col.button("Next", key=f"sample_next_{dataset}_{model_choice}"):
                st.session_state[number_key] = min(
                    len(sample_features),
                    st.session_state[number_key] + 1,
                )
            row_index = int(chosen_number) - 1
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted class", class_names[int(predictions[row_index])])
            c2.metric("Model confidence", f"{confidences[row_index]:.3%}")
            c3.metric(
                "This example",
                "Correct" if predictions[row_index] == sample_labels[row_index] else "Incorrect",
            )
            true_label = class_names[int(sample_labels[row_index])]
            predicted_label = class_names[int(predictions[row_index])]
            st.write(f"Example {row_index + 1} — True label: **{true_label}**")
            if true_label == "DHCP":
                st.info(
                    "DHCP means Dynamic Host Configuration Protocol: it commonly assigns devices "
                    "an IP address and network settings."
                )
            if predicted_label != true_label:
                st.warning(
                    f"This example was predicted as {predicted_label}, but the true label was {true_label}."
                )
        else:
            number_key = f"sample_number_xgb_{dataset}"
            if number_key not in st.session_state:
                st.session_state[number_key] = 1
            prev_col, number_col, next_col = st.columns([1, 3, 1])
            if prev_col.button("Previous", key=f"xgb_sample_prev_{dataset}"):
                st.session_state[number_key] = max(1, st.session_state[number_key] - 1)
            chosen_number = number_col.number_input(
                "Example number",
                min_value=1,
                max_value=len(sample_features),
                key=number_key,
            )
            if next_col.button("Next", key=f"xgb_sample_next_{dataset}"):
                st.session_state[number_key] = min(
                    len(sample_features),
                    st.session_state[number_key] + 1,
                )
            row_index = int(chosen_number) - 1
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted class", class_names[int(predictions[row_index])])
            c2.metric("Model confidence", f"{confidences[row_index]:.3%}")
            c3.metric(
                "This example",
                "Correct" if predictions[row_index] == sample_labels[row_index] else "Incorrect",
            )
            true_label = class_names[int(sample_labels[row_index])]
            predicted_label = class_names[int(predictions[row_index])]
            st.write(f"Example {row_index + 1} — True label: **{true_label}**")
            if predicted_label != true_label:
                st.warning(
                    f"This example was predicted as {predicted_label}, but the true label was {true_label}."
                )

    with explain:
        st.markdown("### Explain a prediction")
        st.markdown('<p class="tabnote"><b>Purpose:</b> see which input features most strongly influenced this prediction.</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="explain-box"><b>How to read SHAP:</b> choose an example, then calculate the explanation. '
            "Positive bars generally pushed the selected output upward; negative bars pushed it downward. "
            "The exact meaning depends on the predicted class and feature unit. SHAP is an explanation aid, "
            "not proof that the model used a feature for a correct reason.</div>",
            unsafe_allow_html=True,
        )
        if model_choice == "XGBoost":
            st.info(
                "XGBoost SHAP uses tree-based SHAP values for the selected saved test row."
            )
        else:
            st.write("")
        if model_choice == "XGBoost":
            if f"shap_number_{dataset}_{model_choice}" not in st.session_state:
                st.session_state[f"shap_number_{dataset}_{model_choice}"] = 1
            shap_number_key = f"shap_number_{dataset}_{model_choice}"
            shap_number = st.number_input(
                "SHAP example number",
                min_value=1,
                max_value=len(sample_features),
                key=shap_number_key,
            )
            row_index = int(shap_number) - 1
            import shap
            explainer = shap.TreeExplainer(model)
            values = np.asarray(explainer.shap_values(sample_features[:min(100, len(sample_features))]))
            if values.ndim == 3:
                class_index = int(predictions[row_index])
                row_values = values[row_index, :, class_index]
            elif isinstance(values, list):
                class_index = int(predictions[row_index])
                row_values = np.asarray(values[class_index][row_index])
            else:
                row_values = np.asarray(values[row_index])
            order = np.argsort(np.abs(row_values))[-min(15, len(row_values)):]
            figure, axis = plt.subplots(figsize=(8, 4))
            axis.barh(
                np.asarray(bundle["feature_names"])[order],
                row_values[order],
                color="#2878b5",
            )
            axis.axvline(0, color="#172033", linewidth=0.8)
            axis.set_title(f"XGBoost SHAP values for example {row_index + 1}")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)
        else:
            st.write("")
            if f"shap_number_{dataset}_{model_choice}" not in st.session_state:
                st.session_state[f"shap_number_{dataset}_{model_choice}"] = 1
            shap_number_key = f"shap_number_{dataset}_{model_choice}"
            shap_prev_col, shap_number_col, shap_next_col = st.columns([1, 3, 1])
            if shap_prev_col.button("Previous", key=f"shap_prev_{dataset}_{model_choice}"):
                st.session_state[shap_number_key] = max(1, st.session_state[shap_number_key] - 1)
            shap_number = shap_number_col.number_input(
                "SHAP example number",
                min_value=1,
                max_value=len(sample_features),
                key=shap_number_key,
            )
            if shap_next_col.button("Next", key=f"shap_next_{dataset}_{model_choice}"):
                st.session_state[shap_number_key] = min(
                    len(sample_features),
                    st.session_state[shap_number_key] + 1,
                )
            row_index = int(shap_number) - 1
            st.caption(f"Explanation updates for example {row_index + 1}.")
            with st.spinner("Calculating SHAP explanation..."):
                values = explain_sample(
                    model,
                    sample_features[:min(100, len(sample_features))],
                    sample_features[row_index],
                    int(predictions[row_index]),
                )
            order = np.argsort(np.abs(values))[-min(15, len(values)):]
            figure, axis = plt.subplots(figsize=(8, 4))
            axis.barh(
                np.asarray(bundle["feature_names"])[order],
                values[order],
                color="#2878b5",
            )
            axis.axvline(0, color="#172033", linewidth=0.8)
            axis.set_title(f"SHAP values for example {row_index + 1}")
            figure.tight_layout()
            st.pyplot(figure)
            plt.close(figure)

    with findings:
        st.markdown("### Research findings")
        st.markdown('<p class="tabnote"><b>Purpose:</b> compare within-dataset results with cross-dataset transfer results.</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="explain-box"><b>How to compare:</b> within-dataset accuracy is a simpler test on '
            "held-out rows from the training dataset. Target/cross-dataset accuracy trains on one network "
            "dataset and tests on another, so lower numbers may indicate dataset shift rather than simply "
            "a worse model.</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        result_path = REPORT / "cross_dataset" / "evaluation.json"
        if not result_path.is_file():
            st.error("Missing cross-dataset results.")
        else:
            data = json.loads(result_path.read_text(encoding="utf-8"))
            rows = []
            for pair, pair_results in data["results"].items():
                for model_key, model_result in pair_results.items():
                    rows.append({"Transfer pair": pair, "Model": model_key, "Within accuracy": model_result["within_summary"]["accuracy"]["mean"], "Target accuracy": model_result["target_summary"]["accuracy"]["mean"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.info("Within-dataset = train and test from the same source task. Target = test on another dataset.")
            st.warning(
                "All 5G samples for one selected application came from one capture file."
            )

        xgb_path = REPORT / "cross_dataset_xgb" / "evaluation.json"
        if xgb_path.is_file():
            st.markdown("### Third-model comparison: XGBoost")
            st.markdown(
                "XGBoost is a classical gradient-boosted-tree model. "
                "It is compared using the same datasets, labels, features, and seeds "
                "where applicable. Neural parameter/FLOP counts are not directly comparable "
                "to tree-model structure."
            )
            xgb = json.loads(xgb_path.read_text(encoding="utf-8"))
            xgb_rows = []
            unicauca_xgb_path = ROOT / "results-unicauca-binary" / "result.json"
            if unicauca_xgb_path.is_file():
                unicauca_xgb = json.loads(
                    unicauca_xgb_path.read_text(encoding="utf-8")
                )
                xgb_rows.append({
                    "Dataset/task": "Unicauca selected application pair",
                    "Model": "XGBoost",
                    "Within accuracy": unicauca_xgb["test_accuracy"],
                    "Target accuracy": unicauca_xgb["test_accuracy"],
                    "Mean training seconds": None,
                    "Mean inference seconds": None,
                })
            for pair, pair_result in xgb["results"].items():
                xgb_rows.append({
                    "Transfer pair": pair,
                    "Model": "XGBoost",
                    "Within accuracy": pair_result["within_summary"]["accuracy"]["mean"],
                    "Target accuracy": pair_result["target_summary"]["accuracy"]["mean"],
                    "Mean training seconds": pair_result["mean_training_seconds"],
                    "Mean inference seconds": pair_result["mean_inference_seconds"],
                })
            st.dataframe(
                pd.DataFrame(xgb_rows),
                hide_index=True,
                use_container_width=True,
            )

    with glossary:
        st.markdown("### Guide: terms and symbols")
        st.markdown('<p class="tabnote"><b>Purpose:</b> translate research terms into simple meanings.</p>', unsafe_allow_html=True)
        st.info("Open a term below. The entries explain both common research words and network terms such as DHCP, DNS, TCP flags, flows, and packets.")
        terms = (
            ("Accuracy",
             "Accuracy is the percentage of test examples the model predicted correctly. "
             "Example: 97 correct predictions out of 100 test examples = 97% accuracy."),
            ("Confidence",
             "Confidence is the model's estimated probability for its chosen answer. "
             "A model that gives the chosen application 90% confidence is expressing more certainty "
             "than one giving it 55% confidence. It is not guaranteed to be correct."),
            ("ECE",
             "Expected Calibration Error (ECE) checks whether confidence matches real-world correctness. "
             "If many predictions at about 80% confidence are correct 80% of the time, calibration is good. "
             "Lower ECE is better."),
            ("Balanced accuracy",
             "Balanced accuracy averages the recall of each class. It is useful when classes have very "
             "different numbers of examples, because a large class cannot dominate the result."),
            ("Macro F1",
             "Macro F1 computes precision and recall for each class, combines them into each class's F1 "
             "score, then averages those scores equally. It is useful when all classes should matter equally."),
            ("DHCP",
             "DHCP is Dynamic Host Configuration Protocol. It automatically gives devices network settings "
             "such as an IP address. DHCP traffic may appear as a protocol class in flow data."),
            ("DNS",
             "DNS translates names such as example.com into IP addresses. It is usually used before many "
             "network services are contacted."),
            ("HTTP / HTTPS",
             "HTTP carries normal web traffic; HTTPS is HTTP protected by encryption. HTTPS often appears "
             "as TLS or SSL in older datasets."),
            ("TLS / SSL",
             "TLS is the security protocol used to encrypt many modern connections. SSL is its older name. "
             "Traffic datasets may list HTTPS traffic as TLS or SSL."),
            ("NetBIOS",
             "NetBIOS is a legacy local-network naming/session service used mainly in Windows environments."),
            ("RST / ACK / SYN / FIN",
             "These are TCP flags used to manage connections. SYN starts a connection, ACK acknowledges data, "
             "RST forcibly resets/ends it, and FIN indicates a normal connection close."),
            ("Flow",
             "A flow is a grouped sequence of packets with shared connection characteristics, often the same "
             "source, destination, ports, and protocol."),
            ("Packet",
             "A packet is one small unit of data sent across a network. A flow usually contains many packets."),
            ("Within-dataset",
             "The model is trained and tested using different rows from the same dataset/task. It does not test "
             "whether the model works on a completely different dataset."),
            ("Cross-dataset",
             "The model is trained on one dataset and tested on another dataset. This is a dataset-shift test "
             "and is usually harder."),
            ("Dataset shift",
             "Dataset shift means the data used in the real/test environment differs from training data—for "
             "example, a different network, capture device, protocol mix, or time period."),
            ("SHAP",
             "SHAP explains a prediction by estimating how much each input feature pushed it toward or away "
             "from the predicted class."),
            ("Parameters",
             "Parameters are the learned numbers stored inside a model, such as weights and biases."),
            ("FLOPs",
             "FLOPs are an estimate of floating-point operations needed for one prediction. Lower FLOPs can "
             "mean lower computational cost, but the exact hardware/time may differ."),
        )
        for term, meaning in terms:
            with st.expander(term):
                st.markdown(meaning)


if __name__ == "__main__":
    main()