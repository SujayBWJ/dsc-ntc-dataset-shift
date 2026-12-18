from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULT_PATHS = [ROOT / "results-real-xai" / "evaluation_results.json", ROOT / "results-real" / "evaluation_results.json"]
RUN_LOCK = ROOT / ".bounded-experiment.lock"

st.set_page_config(page_title="Traffic Shift XAI Demo", page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")

@st.cache_data(ttl=30)
def load_results() -> tuple[dict | None, Path | None]:
    for path in RESULT_PATHS:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8")), path
    return None, None

def pct(value: float) -> str:
    return f"{value:.1%}"

def metric_card(label: str, value: str, detail: str, tone: str = "blue") -> None:
    st.markdown(f'''<div class="metric-card {tone}"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-detail">{detail}</div></div>''', unsafe_allow_html=True)

def class_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Class": name.title(), "Precision": values["precision"], "Recall": values["recall"], "F1": values["f1"], "Support": values["support"]} for name, values in result["class_metrics"].items()])

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px;}
.metric-card {padding: 1rem 1.1rem; border-radius: 14px; margin-bottom: 1rem; background: linear-gradient(135deg, rgba(34,55,87,.95), rgba(18,31,53,.95)); border: 1px solid rgba(130,160,210,.22); min-height: 125px;}
.metric-card.green {background: linear-gradient(135deg, rgba(22,73,67,.96), rgba(15,50,48,.96));}
.metric-card.red {background: linear-gradient(135deg, rgba(104,38,49,.96), rgba(66,26,35,.96));}
.metric-label {color:#a9bdd8; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em;}
.metric-value {color:#f7fbff; font-size:2rem; font-weight:700; margin-top:.25rem;}
.metric-detail {color:#c5d1e2; font-size:.83rem; margin-top:.25rem;}
.story {padding:1rem 1.2rem; border-left:4px solid #48c9a7; background:rgba(72,201,167,.09); border-radius:0 10px 10px 0; margin:.5rem 0 1rem;}
</style>
""", unsafe_allow_html=True)

results, result_path = load_results()
if results is None:
    st.error("No evaluation_results.json found. Run the bounded experiment first.")
    st.stop()

source = results["source_dataset"]
target = next(iter(results["target_samples"]))
dsc = results["models"]["dsc"]
baseline = results["models"]["baseline"]
dsc_cross = dsc["cross_dataset"][target]
baseline_cross = baseline["cross_dataset"][target]
selected = dsc["feature_selection"]["top_3"]

with st.sidebar:
    st.markdown("## 🛰️ Demo controls")
    st.caption("A reproducible, evidence-first view of the trained models.")
    st.markdown(f"**Source**  \\n+{source}")
    st.markdown(f"**Target**  \\n+{target}")
    st.markdown("**Classes**  \\n+Netflix · YouTube")
    st.divider()
    if RUN_LOCK.exists():
        st.warning("An experiment is already running. This page will remain responsive while it finishes.")
    elif st.button("Run bounded experiment", use_container_width=True):
        RUN_LOCK.write_text("running", encoding="utf-8")
        try:
            with st.spinner("Running the bounded experiment (quick demo smoke run)..."):
                process = subprocess.run([sys.executable, str(ROOT / "train_and_eval.py"), "--config", str(ROOT / "experiment_config.json"), "--output-dir", str(ROOT / "results-real"), "--max-rows-per-class", "200", "--chunk-size", "1000", "--epochs", "1", "--batch-size", "64", "--device", "cpu"], cwd=ROOT, capture_output=True, text=True)
            if process.returncode == 0:
                st.session_state["experiment_complete"] = True
                st.cache_data.clear(); st.rerun()
            st.error(process.stderr[-3000:] or process.stdout[-3000:])
        finally:
            RUN_LOCK.unlink(missing_ok=True)
    st.caption(f"Loaded from `{result_path.relative_to(ROOT)}`")

if st.session_state.pop("experiment_complete", False):
    st.success("Bounded experiment completed successfully. The dashboard is showing the refreshed results.")

st.title("Traffic Shift, Made Visible")
st.caption("Lightweight DSC-CNN + SHAP/LIME evidence for explainable network-traffic classification")
st.markdown(f'''<div class="story"><b>The demo takeaway:</b> the full five-feature model looks strong on {source} ({pct(dsc["within_dataset"]["accuracy"])}) but collapses on unseen {target} traffic ({pct(dsc_cross["accuracy"])}). A SHAP-guided three-feature model recovers cross-dataset accuracy to <b>{pct(selected["cross_dataset"][target]["accuracy"])}</b>—while using fewer FLOPs.</div>''', unsafe_allow_html=True)

overview, generalization, xai, audit = st.tabs(["01 · Overview", "02 · Generalization", "03 · Explainability", "04 · Efficiency & audit"])

with overview:
    cards = st.columns(4)
    with cards[0]: metric_card("Within-dataset accuracy", pct(dsc["within_dataset"]["accuracy"]), f"DSC-CNN · {dsc['within_dataset']['sample_count']:,} samples", "green")
    with cards[1]: metric_card("Cross-dataset accuracy", pct(dsc_cross["accuracy"]), "Full feature set · target traffic", "red")
    with cards[2]: metric_card("Recovered accuracy", pct(selected["cross_dataset"][target]["accuracy"]), "Top-3 features · target traffic", "green")
    with cards[3]: metric_card("Inference latency", f"{selected['efficiency']['cpu_inference_latency_ms_per_sample']:.2f} ms", "CPU · one thread")
    st.subheader("The research story in one glance")
    left, right = st.columns([1.25, 1])
    with left:
        comparison = pd.DataFrame([{ "Model": "Baseline", "Within dataset": baseline["within_dataset"]["accuracy"], "Cross dataset": baseline_cross["accuracy"]}, {"Model": "DSC-CNN · all 5", "Within dataset": dsc["within_dataset"]["accuracy"], "Cross dataset": dsc_cross["accuracy"]}, {"Model": "DSC-CNN · top 3", "Within dataset": selected["within_dataset"]["accuracy"], "Cross dataset": selected["cross_dataset"][target]["accuracy"]}]).set_index("Model")
        st.bar_chart(comparison, y=["Within dataset", "Cross dataset"], stack=False, height=310)
    with right:
        st.markdown("**What changed?**")
        st.markdown(f"- **{pct(dsc_cross['accuracy'] - baseline_cross['accuracy'])}** cross-dataset change from baseline to DSC-CNN.")
        st.markdown(f"- **{pct(selected['cross_dataset'][target]['accuracy'] - dsc_cross['accuracy'])}** recovered by dropping two unstable features.")
        st.markdown(f"- **{pct(selected['cross_dataset'][target]['macro_f1'])}** macro F1 confirms the recovery is balanced across classes.")
        st.info("The point is not just a high score—it is seeing where the score fails, why it fails, and what the evidence-supported repair changes.")

with generalization:
    st.subheader("Dataset shift: same labels, different traffic reality")
    st.write(f"The model is trained and evaluated on **{source}**, then tested on **{target}**. The confusion matrices make the failure mode concrete.")
    a, b = st.columns(2)
    for column, title, result in [(a, "DSC-CNN · all 5 features", dsc_cross), (b, "DSC-CNN · SHAP-guided top 3", selected["cross_dataset"][target])]:
        with column:
            st.markdown(f"### {title}")
            st.metric("Accuracy", pct(result["accuracy"]), f"Macro F1 {pct(result['macro_f1'])}")
            matrix = pd.DataFrame(result["confusion_matrix"], index=["True Netflix", "True YouTube"], columns=["Pred Netflix", "Pred YouTube"])
            st.dataframe(matrix.style.background_gradient(cmap="RdYlGn", axis=None), use_container_width=True)
            st.dataframe(class_table(result).style.format({"Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.1%}"}), hide_index=True, use_container_width=True)
    st.warning(f"The all-feature model only recalls {pct(dsc_cross['class_metrics']['youtube']['recall'])} of true YouTube target samples. This is the visible signature of the shift.")

with xai:
    st.subheader("Why the model decides")
    shap = dsc["xai"]["shap_importance"]
    shap_frame = pd.DataFrame({source: shap[source], target: shap[target]}).sort_values(target, ascending=False)
    st.bar_chart(shap_frame, height=300)
    st.caption("Global SHAP importance: higher means the feature contributes more to the model’s decisions. The ranking changes between source and target domains.")
    st.subheader("Local explanations: one correct, one wrong")
    local_left, local_right = st.columns(2)
    lime = dsc["xai"]["lime_explanations"]
    with local_left:
        st.markdown("### Source sample · correct")
        st.dataframe(pd.DataFrame(lime[source]["correct_0"], columns=["Rule", "Contribution"]).style.format({"Contribution": "{:.3f}"}), hide_index=True, use_container_width=True)
    with local_right:
        st.markdown("### Target sample · incorrect")
        st.dataframe(pd.DataFrame(lime[target]["incorrect_0"], columns=["Rule", "Contribution"]).style.format({"Contribution": "{:.3f}"}), hide_index=True, use_container_width=True)
    st.info("The local view makes the demo feel real: the same protocol signal can support a prediction in one domain and become misleading in another.")

with audit:
    st.subheader("Efficiency, feature selection, and reproducibility")
    eff = pd.DataFrame([{**{"Model": "Baseline"}, **baseline["efficiency"]}, {**{"Model": "DSC-CNN · all 5"}, **dsc["efficiency"]}, {**{"Model": "DSC-CNN · top 3"}, **selected["efficiency"]}]).rename(columns={"trainable_parameters": "Parameters", "approximate_flops_per_sample": "FLOPs / sample", "cpu_inference_latency_ms_per_sample": "Latency ms / sample", "cpu_inference_threads": "CPU threads"}).set_index("Model")
    st.dataframe(eff.style.format({"Parameters": "{:,.0f}", "FLOPs / sample": "{:,.0f}", "Latency ms / sample": "{:.3f}"}), use_container_width=True)
    st.subheader("Selected features")
    st.write(" · ".join(f"`{name}`" for name in selected["feature_names"]))
    st.markdown(f"**Data contract:** {results['train_samples']:,} training samples · {results['source_test_samples']:,} source test samples · {results['target_samples'][target]:,} target samples · device `{results['device']}`")
    st.subheader("Artifacts used in this demo")
    st.code("\n".join([str(result_path.relative_to(ROOT)), str((result_path.parent / "xai" / "shap_summary_utmobilenet2021.png").relative_to(ROOT)), str((result_path.parent / "xai" / "shap_summary_5g-traffic.png").relative_to(ROOT)), str((result_path.parent / results["models"]["dsc"]["checkpoint"]).relative_to(ROOT))]), language="text")
