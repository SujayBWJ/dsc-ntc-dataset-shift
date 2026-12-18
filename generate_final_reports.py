"""Generate CSV, Markdown, and figure deliverables from saved experiment results."""

from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

from app import load_bundle


ROOT = Path(__file__).resolve().parent
OUTPUT = Path(
    os.environ.get(
        "PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2")
    )
) / "report"
PAPER_ACCURACY = 0.9996
PAPER_PARAMETERS = 30_611
PAPER_FLOPS = 627_000


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _paper_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    result = _read_json(OUTPUT / "unicauca" / "evaluation.json")
    rows = []
    efficiency_rows = []
    for model_key, model in result["models"].items():
        summary = model["summary"]
        efficiency = model["efficiency"]
        rows.append(
            {
                "Model": "DSC-CNN" if model_key == "dsc" else "Standard-conv baseline",
                "Accuracy mean": summary["accuracy"]["mean"],
                "Accuracy std": summary["accuracy"]["std"],
                "Macro precision mean": summary["macro_precision"]["mean"],
                "Macro precision std": summary["macro_precision"]["std"],
                "Macro recall mean": summary["macro_recall"]["mean"],
                "Macro recall std": summary["macro_recall"]["std"],
                "Macro F1 mean": summary["macro_f1"]["mean"],
                "Macro F1 std": summary["macro_f1"]["std"],
                "Parameters": efficiency["parameters"],
                "FLOPs/sample": efficiency["flops_per_sample"],
                "CPU ms/sample": efficiency["cpu_ms_per_sample"],
            }
        )
        efficiency_rows.append(
            {
                "Dataset/model": f"Unicauca / {rows[-1]['Model']}",
                "Parameters": efficiency["parameters"],
                "FLOPs/sample": efficiency["flops_per_sample"],
                "CPU ms/sample": efficiency["cpu_ms_per_sample"],
                "Timing": "1 CPU thread, 100 warmup + 1,000 timed forwards",
            }
        )
    rows.append(
        {
            "Model": "Base paper reference",
            "Accuracy mean": PAPER_ACCURACY,
            "Accuracy std": np.nan,
            "Macro precision mean": np.nan,
            "Macro precision std": np.nan,
            "Macro recall mean": np.nan,
            "Macro recall std": np.nan,
            "Macro F1 mean": np.nan,
            "Macro F1 std": np.nan,
            "Parameters": PAPER_PARAMETERS,
            "FLOPs/sample": PAPER_FLOPS,
            "CPU ms/sample": np.nan,
        }
    )
    return pd.DataFrame(rows), pd.DataFrame(efficiency_rows)


def _cross_table() -> tuple[pd.DataFrame, dict[str, Any]]:
    data = _read_json(OUTPUT / "cross_dataset" / "evaluation.json")
    rows = []
    for pair, models in data["results"].items():
        for model_key, result in models.items():
            summary = result["target_summary"]
            rows.append(
                {
                    "Pair": pair,
                    "Model": "DSC-CNN" if model_key == "dsc" else "Baseline",
                    "Accuracy mean": summary["accuracy"]["mean"],
                    "Accuracy std": summary["accuracy"]["std"],
                    "Balanced accuracy mean": summary["balanced_accuracy"]["mean"],
                    "Balanced accuracy std": summary["balanced_accuracy"]["std"],
                    "Macro F1 mean": summary["macro_f1"]["mean"],
                    "Macro F1 std": summary["macro_f1"]["std"],
                    "Predicted Netflix fraction mean": summary["predicted_netflix_fraction"]["mean"],
                    "Predicted Netflix fraction std": summary["predicted_netflix_fraction"]["std"],
                    "Accuracy min": summary["accuracy"]["min"],
                    "Accuracy max": summary["accuracy"]["max"],
                }
            )
    return pd.DataFrame(rows), data


def _shap_importance() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset in ("Unicauca", "UTMobileNet2021", "5G"):
        bundle, model, features, _ = load_bundle(dataset, "DSC-CNN")
        background = torch.from_numpy(features[: min(8, len(features))])
        selected = features[: min(10, len(features))]
        values = shap.GradientExplainer(model, background).shap_values(
            torch.from_numpy(selected)
        )
        values_array = np.asarray(values)
        if values_array.ndim == 3:
            importance = np.abs(values_array).mean(axis=(0, 2))
        else:
            importance = np.abs(values_array).mean(axis=0)
        for feature, score in zip(bundle["feature_names"], importance, strict=True):
            rows.append(
                {
                    "Dataset": dataset,
                    "Feature": feature,
                    "Mean absolute SHAP": float(score),
                }
            )
        print(f"SHAP calculated: {dataset}, n={len(selected)}, features={len(importance)}")
    return pd.DataFrame(rows)


def _figures(
    cross: pd.DataFrame,
    cross_json: dict[str, Any],
    efficiency: pd.DataFrame,
    shap_table: pd.DataFrame,
) -> None:
    figure, axis = plt.subplots(figsize=(11, 5))
    for pair, models in cross_json["results"].items():
        for model, result in models.items():
            points = result["per_seed"]
            axis.plot(
                [item["seed"] for item in points],
                [item["target"]["accuracy"] for item in points],
                marker="o",
                label=f"{pair} / {model}",
            )
    axis.set(xlabel="Seed", ylabel="Target accuracy", ylim=(0, 1))
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT / "cross_accuracy_per_seed.png", dpi=300)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(14, 5))
    for axis, column, title in zip(
        axes,
        ("Parameters", "FLOPs/sample", "CPU ms/sample"),
        ("Trainable parameters", "Approximate FLOPs/sample", "CPU ms/sample"),
        strict=True,
    ):
        axis.bar(efficiency["Dataset/model"], efficiency[column], color="#2878b5")
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=55, labelsize=7)
    figure.tight_layout()
    figure.savefig(OUTPUT / "efficiency_bars.png", dpi=300)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(15, 6))
    for axis, dataset in zip(axes, ("Unicauca", "UTMobileNet2021", "5G"), strict=True):
        subset = shap_table.loc[shap_table["Dataset"] == dataset].nlargest(
            12, "Mean absolute SHAP"
        )
        axis.barh(subset["Feature"][::-1], subset["Mean absolute SHAP"][::-1])
        axis.set_title(dataset)
        axis.tick_params(axis="y", labelsize=7)
    figure.suptitle("DSC-CNN mean absolute SHAP importance (domain-specific feature spaces)")
    figure.tight_layout()
    figure.savefig(OUTPUT / "shap_importance_across_domains.png", dpi=300)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(14, 5))
    for axis, metric, title in zip(
        axes,
        ("Accuracy mean", "Balanced accuracy mean", "Macro F1 mean"),
        ("Accuracy", "Balanced accuracy", "Macro F1"),
        strict=True,
    ):
        pivot = cross.pivot(index="Pair", columns="Model", values=metric)
        pivot.plot(kind="bar", ax=axis, ylim=(0, 1), rot=35)
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(OUTPUT / "utmobile_vs_5g_comparison.png", dpi=300)
    plt.close(figure)


def generate(*, reuse_shap: bool = False) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paper, efficiency = _paper_tables()
    cross, cross_json = _cross_table()
    extra_efficiency = []
    for pair, models in cross_json["results"].items():
        dataset = "UTMobileNet2021" if pair.startswith("utmobilenet") else "5G"
        for model_key, result in models.items():
            measured = result["efficiency"]
            extra_efficiency.append(
                {
                    "Dataset/model": (
                        f"{dataset} / "
                        f"{'DSC-CNN' if model_key == 'dsc' else 'Standard-conv baseline'}"
                    ),
                    "Parameters": measured["trainable_parameters"],
                    "FLOPs/sample": measured["approximate_flops_per_sample"],
                    "CPU ms/sample": measured["cpu_inference_latency_ms_per_sample"],
                    "Timing": "1 CPU thread, 5 warmup + 50 timed forwards",
                }
            )
    efficiency = pd.concat(
        (efficiency, pd.DataFrame(extra_efficiency)), ignore_index=True
    )
    shap_path = OUTPUT / "shap_importance.csv"
    if reuse_shap and shap_path.is_file():
        shap_table = pd.read_csv(shap_path)
    else:
        shap_table = _shap_importance()
    paper.to_csv(OUTPUT / "unicauca_vs_paper.csv", index=False)
    cross.to_csv(OUTPUT / "cross_dataset.csv", index=False)
    efficiency.to_csv(OUTPUT / "efficiency.csv", index=False)
    shap_table.to_csv(OUTPUT / "shap_importance.csv", index=False)
    paper_display = paper.astype(object).where(paper.notna(), "n/a")
    paper_md = _markdown_table(paper_display)
    cross_md = _markdown_table(cross)
    efficiency_md = _markdown_table(efficiency)
    unicauca = _read_json(OUTPUT / "unicauca" / "evaluation.json")
    dsc = unicauca["models"]["dsc"]
    baseline = unicauca["models"]["baseline"]
    dsc_accuracy = dsc["summary"]["accuracy"]
    baseline_accuracy = baseline["summary"]["accuracy"]
    ut_to_5g_baseline = cross_json["results"]["utmobilenet2021_to_5g_traffic"]["baseline"]["target_summary"]["accuracy"]
    feature_count = len(
        torch.load(
            OUTPUT / "unicauca" / "dsc" / "seed_0" / "model.pt",
            map_location="cpu",
            weights_only=False,
        )["feature_names"]
    )
    (OUTPUT / "unicauca_vs_paper.md").write_text(
        "# Unicauca vs base paper\n\n"
        + paper_md
        + "\n\n"
        + "Gap note (five lines):\n"
        + "- The paper reports 99.96% accuracy, 30,611 parameters, and 627,000 FLOPs.\n"
        + f"- This run measured {len(unicauca['class_names'])} Unicauca `web_service` classes and {feature_count} transformed input features.\n"
        + f"- DSC accuracy was {dsc_accuracy['mean']:.2%} ± {dsc_accuracy['std']:.2%}; baseline accuracy was {baseline_accuracy['mean']:.2%} ± {baseline_accuracy['std']:.2%}.\n"
        + f"- The DSC model has {dsc['efficiency']['parameters']:,} parameters and {dsc['efficiency']['flops_per_sample']:,} estimated FLOPs/sample.\n"
        + "- The repository did not contain a verified paper class list or full protocol; this is not an exact reproduction.\n",
        encoding="utf-8",
    )
    (OUTPUT / "cross_dataset.md").write_text(
        "# UTMobileNet2021 ↔ 5G packet-level results\n\n"
        + cross_md
        + "\n\n"
        + f"Seed-instability note: in this five-seed run, UTMobileNet2021→5G baseline accuracy ranged from {ut_to_5g_baseline['min']:.2%} to {ut_to_5g_baseline['max']:.2%}. The earlier 10-seed all-feature analysis is a separate experiment and is not pooled with this packet-feature run.\n",
        encoding="utf-8",
    )
    (OUTPUT / "efficiency.md").write_text(
        "# Efficiency measurements\n\n"
        + efficiency_md
        + "\n\n"
        + "The baseline matches the DSC stem, branch structure, kernels, normalization, pooling, and classifier; its depthwise-separable convolutions are replaced by standard convolutions. Unicauca timing used 100 warmups and 1,000 timed forwards; packet model values use the existing runner's five warmups and 50 timed forwards. FLOPs are forward-hook estimates implemented in the project (Conv1d/Linear multiply-add counted as 2 operations, i.e. 1 MAC = 2 FLOPs; other operators are excluded). FLOPs differ from the paper's 0.627M because this run uses 46 transformed input features and 141 observed classes rather than the paper's reported experimental setup, and the counting convention/tool coverage may differ. The measurements show DSC has fewer estimated FLOPs but higher CPU latency in all measured model pairs; that is consistent with depthwise convolutions being memory-bound, but no hardware profiler was run, so the cause is not directly established.\n",
        encoding="utf-8",
    )
    (OUTPUT / "LIMITATIONS.md").write_text(
        "# Limitations\n\n"
        "- Only the Netflix/YouTube overlap is evaluated across UTMobileNet2021 and 5G.\n"
        "- Unicauca is not cross-comparable to packet-domain data (flow features vs packet features).\n"
        "- All 5G Netflix samples originate from one capture file.\n"
        "- Unicauca was capped at 200 sampled rows per `web_service` class; packet datasets were capped at 2,000 rows per class by the existing loader.\n"
        "- Unicauca uses 3 seeds; packet cross-dataset experiments use 5 seeds. Prior seed-instability artifact used 10 seeds.\n"
        "- All model training and CPU timing were run on a single CPU environment; no GPU result is claimed.\n"
        "- The repository did not include a verified base-paper class list or full reproduction protocol; all 141 observed Unicauca `web_service` labels were used.\n"
        "- Packet loader caps while traversing files; the sampled rows are not a group-aware or randomized file-level sample. This remains a sampling limitation.\n",
        encoding="utf-8",
    )
    _figures(cross, cross_json, efficiency, shap_table)
    print("Final report artifacts generated under", OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-shap", action="store_true")
    generate(reuse_shap=parser.parse_args().reuse_shap)
