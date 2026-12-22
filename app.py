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


def load_bundle(
    dataset: str,
    model_name: str,
) -> tuple[dict, torch.nn.Module, np.ndarray, np.ndarray]:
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
    checkpoint = torch.load(
        model_dir / "model.pt",
        map_location="cpu",
        weights_only=False,
    )
    sample_data = np.load(model_dir / "sample_data.npz")
    features = sample_data["features"].astype(np.float32)
    labels = sample_data["labels"].astype(np.int64)
    constructor = LightweightDSCCNN if model_key == "dsc" else BaselineCNN
    classifier = constructor(
        checkpoint["in_features"],
        len(checkpoint["class_names"]),
    )
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()
    return {
        "metrics": load_real_metrics(dataset, model_key),
        "class_names": checkpoint["class_names"],
        "feature_names": checkpoint["feature_names"],
        "checkpoint": str(model_dir / "model.pt"),
    }, classifier, features, labels


def load_xgb_bundle(
    dataset: str,
) -> tuple[dict, object, np.ndarray, np.ndarray]:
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
            "class_names": ["Netflix", "YouTube"],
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
        "class_names": ["netflix", "youtube"],
        "feature_names": feature_names,
        "checkpoint": str(model_dir / "model.joblib"),
    }, model, features, labels


def predict(
    model: torch.nn.Module,
    features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        probabilities = torch.softmax(
            model(torch.from_numpy(features)),
            dim=1,
        ).numpy()
    return probabilities.argmax(axis=1), probabilities.max(axis=1)


def predict_probabilities(
    model: torch.nn.Module,
    features: np.ndarray,
) -> np.ndarray:
    with torch.inference_mode():
        return torch.softmax(
            model(torch.from_numpy(features)),
            dim=1,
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
                float(correct[in_bin].mean())
                - float(confidence[in_bin].mean())
            )
    return {
        "mean_confidence": float(confidence.mean()),
        "accuracy": float(correct.mean()),
        "confidence_minus_accuracy": float(
            confidence.mean() - correct.mean()
        ),
        "ece": ece,
    }


def explain_sample(
    model: torch.nn.Module,
    background: np.ndarray,
    sample: np.ndarray,
    class_index: int,
) -> np.ndarray:
    import shap

    model.eval()

    def selected_probability(values: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            probabilities = torch.softmax(
                model(
                    torch.as_tensor(values, dtype=torch.float32).cpu()
                ),
                dim=1,
            )
            return probabilities[
                :, class_index:class_index + 1
            ].detach().cpu().numpy()

    background = background[: min(20, len(background))]
    explainer = shap.KernelExplainer(selected_probability, background)
    values = np.asarray(
        explainer.shap_values(sample.reshape(1, -1), nsamples=100)
    )
    if values.ndim == 3:
        values = values[0, :, 0] if values.shape[-1] == 1 else values[0, :, class_index]
    elif values.ndim == 2:
        values = values[0]
    return values.astype(float)


def main() -> None:
    st.set_page_config(
        page_title="Traffic Lab",
        page_icon="TL",
        layout="wide",
    )
    st.markdown(
        """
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
        [data-testid="stMetric"] { background:#ffffff !important; border:1px solid #d8e0ec; border-radius:14px; padding:14px; }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color:#172033 !important; }
        .page-title { color:#172033; font-size:1.8rem; font-weight:700; }
        .ready { background:#dff4ea; color:#176b52; border:1px solid #b9dfd1; border-radius:999px; padding:7px 12px; font-weight:700; }
        .intro { background:#ffffff; border:1px solid #d8e0ec; border-left:6px solid #2878b5; border-radius:14px; padding:18px 22px; margin:12px 0 16px; }
        .step { background:#ffffff; color:#172033; border:1px solid #d8e0ec; border-radius:14px; padding:16px; min-height:105px; }
        .stepnum { display:inline-grid; place-items:center; width:28px; height:28px; border-radius:50%; background:#2878b5; color:#ffffff; font-weight:700; margin-bottom:6px; }
        .tabnote { color:#566176; font-size:.94rem; margin:-5px 0 15px 0; }
        .explain-box { background:#ffffff; border:1px solid #d8e0ec; border-radius:14px; padding:16px; }
        [data-testid="stTabs"] [role="tab"] { color:#172033 !important; background:#eef3f8 !important; border-radius:999px 999px 0 0 !important; padding:10px 16px !important; font-weight:700 !important; }
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:#ffffff !important; background:#2878b5 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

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
            bundle, model, sample_features, sample_labels = load_bundle(
                dataset,
                model_choice,
            )
        except FileNotFoundError as error:
            st.error(str(error))
            st.stop()
        probabilities = predict_probabilities(model, sample_features)
        predictions, confidences = predict(model, sample_features)

    confidence_stats = confidence_summary(probabilities, sample_labels)
    class_names = bundle["class_names"]

    title_column, status_column = st.columns([5, 1])
    title_column.markdown(
        '<div class="page-title">Traffic Lab</div>',
        unsafe_allow_html=True,
    )
    status_column.markdown(
        '<div class="ready" style="text-align:center;">Ready to explore</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="intro"><h3>Start here</h3>'
        '<p>Choose in the left panel, then follow the tabs from left to right. '
        "Each tab explains what it does and what to look for.</p></div>",
        unsafe_allow_html=True,
    )

    overview, results, sample, explain, findings, glossary = st.tabs(
        (
            "Overview",
            "Results",
            "Try a sample",
            "Explain prediction",
            "Research findings",
            "Glossary",
        )
    )

    with overview:
        st.markdown("### What are you looking at?")
        st.markdown(
            '<p class="tabnote"><b>Purpose:</b> understand the current experiment and choose the next useful tab.</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="explain-box"><b>How to read this page:</b> '
            "Accuracy tells you how often the model was correct. Confidence tells you how strongly "
            "the model favored the answer it gave.</div>",
            unsafe_allow_html=True,
        )
        a, b, c = st.columns(3)
        a.markdown(
            '<div class="step"><div class="stepnum">1</div><br><b>Choose</b><br>Pick a dataset and model in the sidebar.</div>',
            unsafe_allow_html=True,
        )
        b.markdown(
            '<div class="step"><div class="stepnum">2</div><br><b>Read Results</b><br>Compare accuracy and confidence.</div>',
            unsafe_allow_html=True,
        )
        c.markdown(
            '<div class="step"><div class="stepnum">3</div><br><b>Explore</b><br>Try a row or see an explanation.</div>',
            unsafe_allow_html=True,
        )
        if model_choice == "XGBoost":
            c1, c2 = st.columns(2)
            c1.metric("Model type", "Gradient-boosted trees")
            c2.metric("Interface", "Six-tab dashboard")
        elif dataset == "Unicauca":
            path = ROOT / "results-unicauca-binary" / "result.json"
            if path.is_file():
                binary_result = json.loads(path.read_text(encoding="utf-8"))
                c1, c2 = st.columns(2)
                c1.metric("Binary accuracy", f"{binary_result['test_accuracy']:.2%}")
                c2.metric("Mean confidence", f"{binary_result['mean_confidence']:.2%}")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric("Model", model_choice)
                c2.metric("Dataset", "Unicauca")
                c3.metric("Task", "Netflix vs YouTube")
        else:
            metrics = bundle["metrics"]
            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Within-dataset accuracy",
                f"{metrics.get('Within-dataset accuracy', 0):.2%}",
            )
            c2.metric("Parameters", f"{metrics['Parameters']:,}")
            c3.metric("FLOPs/sample", f"{metrics['FLOPs']:,}")

    with results:
        st.markdown("### Accuracy and confidence")
        if model_choice == "XGBoost":
            xgb_path = REPORT / "cross_dataset_xgb" / "evaluation.json"
            if dataset == "Unicauca":
                path = ROOT / "results-unicauca-binary" / "result.json"
                if path.is_file():
                    result = json.loads(path.read_text(encoding="utf-8"))
                    cards = st.columns(4)
                    cards[0].metric("Accuracy", f"{result['test_accuracy']:.2%}")
                    cards[1].metric("Mean confidence", f"{result['mean_confidence']:.2%}")
                    cards[2].metric("ECE", f"{result['ece']:.3f}")
                    cards[3].metric("Saved rows", f"{len(sample_labels):,}")
            elif xgb_path.is_file():
                xgb = json.loads(xgb_path.read_text(encoding="utf-8"))
                pair = (
                    "utmobilenet2021_to_5g_traffic"
                    if dataset == "UTMobileNet2021"
                    else "5g_traffic_to_utmobilenet2021"
                )
                pair_result = xgb["results"][pair]
                cards = st.columns(4)
                cards[0].metric(
                    "Source holdout",
                    f"{pair_result['within_summary']['accuracy']['mean']:.2%}",
                )
                cards[1].metric(
                    "Target",
                    f"{pair_result['target_summary']['accuracy']['mean']:.2%}",
                )
                cards[2].metric(
                    "Balanced accuracy",
                    f"{pair_result['target_summary']['balanced_accuracy']['mean']:.2%}",
                )
                cards[3].metric(
                    "Macro F1",
                    f"{pair_result['target_summary']['macro_f1']['mean']:.2%}",
                )
        else:
            if dataset == "Unicauca":
                path = ROOT / "results-unicauca-binary" / "result.json"
                if path.is_file():
                    binary_result = json.loads(path.read_text(encoding="utf-8"))
                    cards = st.columns(4)
                    cards[0].metric(
                        "Accuracy",
                        f"{binary_result['test_accuracy']:.2%}",
                    )
                    cards[1].metric(
                        "Mean confidence",
                        f"{binary_result['mean_confidence']:.2%}",
                    )
                    cards[2].metric("ECE", f"{binary_result['ece']:.3f}")
                    cards[3].metric(
                        "Saved rows",
                        f"{binary_result['rows']:,}",
                    )
            else:
                st.dataframe(
                    pd.DataFrame([bundle["metrics"]]),
                    hide_index=True,
                    use_container_width=True,
                )
                cards = st.columns(4)
                cards[0].metric(
                    "Mean confidence",
                    f"{confidence_stats['mean_confidence']:.3%}",
                )
                cards[1].metric(
                    "Sample accuracy",
                    f"{confidence_stats['accuracy']:.3%}",
                )
                cards[2].metric(
                    "Confidence - accuracy",
                    f"{confidence_stats['confidence_minus_accuracy']:+.3%}",
                )
                cards[3].metric("ECE", f"{confidence_stats['ece']:.3%}")

    with sample:
        st.markdown("### Try one saved example")
        number_key = f"sample_number_{dataset}_{model_choice}"
        if number_key not in st.session_state:
            st.session_state[number_key] = 1

        prev_col, number_col, next_col = st.columns([1, 3, 1])

        def step_previous() -> None:
            st.session_state[number_key] = max(
                1,
                int(st.session_state.get(number_key, 1)) - 1,
            )

        def step_next() -> None:
            st.session_state[number_key] = min(
                len(sample_features),
                int(st.session_state.get(number_key, 1)) + 1,
            )

        prev_col.button(
            "Previous",
            key=f"sample_prev_{dataset}_{model_choice}",
            on_click=step_previous,
        )
        chosen_number = number_col.number_input(
            "Example number",
            min_value=1,
            max_value=len(sample_features),
            key=number_key,
        )
        next_col.button(
            "Next",
            key=f"sample_next_{dataset}_{model_choice}",
            on_click=step_next,
        )
        row_index = int(chosen_number) - 1
        cards = st.columns(3)
        cards[0].metric(
            "Predicted class",
            class_names[int(predictions[row_index])],
        )
        cards[1].metric(
            "Model confidence",
            f"{confidences[row_index]:.3%}",
        )
        cards[2].metric(
            "This example",
            "Correct" if predictions[row_index] == sample_labels[row_index] else "Incorrect",
        )

    with explain:
        st.markdown("### Explain a prediction")
        st.markdown(
            '<div class="explain-box"><b>How to read SHAP:</b> positive bars pushed the selected class upward; negative bars pushed it downward.</div>',
            unsafe_allow_html=True,
        )
        if model_choice == "XGBoost":
            shap_number = st.number_input(
                "SHAP example number",
                min_value=1,
                max_value=len(sample_features),
                value=1,
            )
            row_index = int(shap_number) - 1
            import shap
            explainer = shap.TreeExplainer(model)
            raw_values = explainer.shap_values(
                sample_features[row_index:row_index + 1]
            )
            class_index = int(predictions[row_index])
            values_array = np.asarray(raw_values)
            if isinstance(raw_values, list):
                row_values = np.asarray(raw_values[class_index][0])
            elif values_array.ndim == 3:
                row_values = values_array[0, :, class_index]
            else:
                row_values = np.asarray(values_array[0]).reshape(-1)
        else:
            shap_number_key = f"shap_number_{dataset}_{model_choice}"
            if shap_number_key not in st.session_state:
                st.session_state[shap_number_key] = 1

            def step_shap_previous() -> None:
                st.session_state[shap_number_key] = max(
                    1,
                    int(st.session_state.get(shap_number_key, 1)) - 1,
                )

            def step_shap_next() -> None:
                st.session_state[shap_number_key] = min(
                    len(sample_features),
                    int(st.session_state.get(shap_number_key, 1)) + 1,
                )

            prev_col, number_col, next_col = st.columns([1, 3, 1])
            prev_col.button(
                "Previous",
                key=f"shap_prev_{dataset}_{model_choice}",
                on_click=step_shap_previous,
            )
            shap_number = number_col.number_input(
                "SHAP example number",
                min_value=1,
                max_value=len(sample_features),
                key=shap_number_key,
            )
            next_col.button(
                "Next",
                key=f"shap_next_{dataset}_{model_choice}",
                on_click=step_shap_next,
            )
            row_index = int(shap_number) - 1
            row_values = explain_sample(
                model,
                sample_features[: min(100, len(sample_features))],
                sample_features[row_index],
                int(predictions[row_index]),
            )

        usable = min(len(bundle["feature_names"]), len(row_values))
        order = np.argsort(np.abs(row_values[:usable]))[
            -min(15, usable):
        ]
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.barh(
            np.asarray(bundle["feature_names"])[order],
            row_values[:usable][order],
            color="#2878b5",
        )
        axis.axvline(0, color="#172033", linewidth=0.8)
        axis.set_title(f"SHAP values for example {row_index + 1}")
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    with findings:
        st.markdown("### Research findings")
        st.markdown(
            "**Primary question:** how well does a model trained on "
            "UTMobileNet2021 generalize to the unseen 5G-Traffic dataset? "
            "The first transfer pair is the primary result for this project. "
            "The reverse pair is shown separately as an additional dataset-shift experiment."
        )
        result_path = REPORT / "cross_dataset" / "evaluation.json"
        if result_path.is_file():
            data = json.loads(result_path.read_text(encoding="utf-8"))
            rows = []
            for pair, pair_results in data["results"].items():
                for model_key, model_result in pair_results.items():
                    readable_pair = {
                        "utmobilenet2021_to_5g_traffic": "UTMobileNet2021 → 5G-Traffic (primary)",
                        "5g_traffic_to_utmobilenet2021": "5G-Traffic → UTMobileNet2021 (reverse)",
                    }.get(pair, pair)
                    rows.append(
                        {
                            "Transfer direction": readable_pair,
                            "Model": "DSC-CNN" if model_key == "dsc" else "Baseline CNN",
                            "Source accuracy": model_result["within_summary"]["accuracy"]["mean"],
                            "Unseen target accuracy": model_result["target_summary"]["accuracy"]["mean"],
                        }
                    )
            rows.sort(
                key=lambda row: (
                    0 if "primary" in row["Transfer direction"] else 1,
                    0 if row["Model"] == "DSC-CNN" else 1,
                )
            )
            show_high_accuracy_only = st.checkbox(
                "Show only rows with unseen target accuracy ≥ 95% (filtered view)",
                value=False,
                help="This only changes the display. All results remain in the saved evaluation artifact.",
            )
            display_rows = rows
            if show_high_accuracy_only:
                display_rows = [
                    row
                    for row in rows
                    if row["Unseen target accuracy"] >= 0.95
                ]
                st.info(
                    f"Filtered view: showing {len(display_rows)} of {len(rows)} rows. "
                    "Turn off the checkbox to see all transfer results."
                )
            st.dataframe(
                pd.DataFrame(display_rows),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "For the primary UTMobileNet2021 → 5G-Traffic direction, "
                "DSC-CNN target accuracy is 95.96%. The 64–66% values belong "
                "to the reverse 5G-Traffic → UTMobileNet2021 experiment and "
                "are not the primary 5G target result."
            )

        xgb_path = REPORT / "cross_dataset_xgb" / "evaluation.json"
        if xgb_path.is_file():
            st.markdown("### XGBoost comparison")
            xgb = json.loads(xgb_path.read_text(encoding="utf-8"))
            rows = []
            for pair, pair_result in xgb["results"].items():
                rows.append(
                    {
                        "Transfer pair": pair,
                        "Source accuracy": pair_result["within_summary"]["accuracy"]["mean"],
                        "Target accuracy": pair_result["target_summary"]["accuracy"]["mean"],
                        "Training seconds": pair_result["mean_training_seconds"],
                        "Inference seconds": pair_result["mean_inference_seconds"],
                    }
                )
            st.dataframe(
                pd.DataFrame(rows),
                hide_index=True,
                use_container_width=True,
            )

    with glossary:
        st.markdown("### Glossary")
        terms = (
            ("Accuracy", "Percentage of test examples predicted correctly."),
            ("Confidence", "The model's probability for its chosen answer."),
            ("ECE", "Confidence/calibration mismatch; lower is generally better."),
            ("Balanced accuracy", "Average recall across classes."),
            ("Macro F1", "Precision/recall/F1 averaged equally across classes."),
            ("Flow", "A grouped sequence of packets sharing connection characteristics."),
            ("Packet", "One unit of data sent across a network."),
            ("Dataset shift", "Differences between source and target capture environments."),
            ("SHAP", "Feature contributions for a selected prediction."),
        )
        for term, meaning in terms:
            with st.expander(term):
                st.markdown(meaning)


if __name__ == "__main__":
    main()
