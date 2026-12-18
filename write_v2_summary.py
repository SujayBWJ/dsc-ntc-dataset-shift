"""Write a report-ready summary strictly from generated result artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = Path(
    os.environ.get("PROJECT_RESULTS_ROOT", str(ROOT / "results-final-v2"))
)
REPORT = RESULTS_ROOT / "report"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _pct(mean: float, std: float | None = None) -> str:
    value = f"{mean:.2%}"
    return value if std is None else f"{value} ± {std:.2%}"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def generate() -> None:
    unicauca = _read_json(REPORT / "unicauca" / "evaluation.json")
    diagnosis = _read_json(RESULTS_ROOT / "unicauca_diagnosis" / "random_forest.json")
    topk = _read_json(RESULTS_ROOT / "unicauca_diagnosis" / "top_k_results.json")
    cross = _read_json(REPORT / "cross_dataset" / "evaluation.json")
    efficiency = pd.read_csv(REPORT / "efficiency.csv")
    consistency = pd.read_csv(RESULTS_ROOT / "explanation_consistency.csv")
    lime_results = {
        dataset: _read_json(RESULTS_ROOT / "lime_explanations" / filename)
        for dataset, filename in (
            ("UTMobileNet2021", "utmobilenet2021_lime.json"),
            ("5G", "5g_lime.json"),
        )
    }

    within_rows = []
    for model_key, result in unicauca["models"].items():
        summary = result["summary"]
        within_rows.append(
            [
                f"Unicauca all-{len(unicauca['class_names'])} labels",
                model_key,
                _pct(summary["accuracy"]["mean"], summary["accuracy"]["std"]),
                _pct(summary["macro_precision"]["mean"], summary["macro_precision"]["std"]),
                _pct(summary["macro_recall"]["mean"], summary["macro_recall"]["std"]),
                _pct(summary["macro_f1"]["mean"], summary["macro_f1"]["std"]),
            ]
        )
    within_rows.append(
        [
            "Unicauca all labels",
            "RandomForest (200 trees)",
            _pct(diagnosis["accuracy"]),
            _pct(diagnosis["macro_precision"]),
            _pct(diagnosis["macro_recall"]),
            _pct(diagnosis["macro_f1"]),
        ]
    )
    for k, result in topk.items():
        for model_key, model_result in result["models"].items():
            summary = model_result["summary"]
            within_rows.append(
                [
                    f"Unicauca top-{k}",
                    model_key,
                    _pct(summary["accuracy"]["mean"], summary["accuracy"]["std"]),
                    _pct(summary["macro_precision"]["mean"], summary["macro_precision"]["std"]),
                    _pct(summary["macro_recall"]["mean"], summary["macro_recall"]["std"]),
                    _pct(summary["macro_f1"]["mean"], summary["macro_f1"]["std"]),
                ]
            )

    cross_rows = []
    baseline_spread = {}
    for pair, models in cross["results"].items():
        for model_key, result in models.items():
            summary = result["target_summary"]
            cross_rows.append(
                [
                    pair,
                    model_key,
                    _pct(summary["accuracy"]["mean"], summary["accuracy"]["std"]),
                    _pct(summary["balanced_accuracy"]["mean"], summary["balanced_accuracy"]["std"]),
                    _pct(summary["macro_f1"]["mean"], summary["macro_f1"]["std"]),
                    _pct(
                        summary["predicted_netflix_fraction"]["mean"],
                        summary["predicted_netflix_fraction"]["std"],
                    ),
                ]
            )
            if model_key == "baseline":
                values = [seed["target"]["accuracy"] for seed in result["per_seed"]]
                baseline_spread[pair] = {
                    "min": min(values),
                    "max": max(values),
                    "per_seed": values,
                }

    within = _table(
        ["Dataset/task", "Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1"],
        within_rows,
    )
    cross_table = _table(
        ["Transfer pair", "Model", "Accuracy", "Balanced accuracy", "Macro F1", "Predicted Netflix fraction"],
        cross_rows,
    )
    efficiency_table = _table(
        ["Dataset/model", "Parameters", "FLOPs/sample", "CPU ms/sample"],
        [
            [
                row["Dataset/model"],
                int(row["Parameters"]),
                int(row["FLOPs/sample"]),
                f"{row['CPU ms/sample']:.4f}",
            ]
            for _, row in efficiency.iterrows()
        ],
    )
    consistency_table = _table(
        ["Method", "Requested k", "Effective k", "Shared features", "Jaccard"],
        [
            [
                row.method,
                int(row.k),
                int(row.effective_k),
                int(row.shared_feature_count),
                "insufficient shared features" if pd.isna(row.jaccard) else f"{row.jaccard:.4f}",
            ]
            for row in consistency.itertuples(index=False)
        ],
    )
    seed_lines = []
    for pair, spread in baseline_spread.items():
        seed_lines.append(
            f"- `{pair}` baseline accuracy: {_pct(spread['min'])}–{_pct(spread['max'])}; "
            f"per-seed values: " + ", ".join(_pct(value) for value in spread["per_seed"]) + "."
        )
    raw_limitations = (
        ROOT / "results-final" / "report" / "LIMITATIONS.md"
    ).read_text(encoding="utf-8")
    summary = (
        "# Report summary\n\n"
        "## Experimental setup\n\n"
        f"- Datasets: Unicauca ({len(unicauca['class_names'])} observed `web_service` labels), "
        "UTMobileNet2021 (Netflix and YouTube), and 5G (Netflix and YouTube; YouTube Live merged).\n"
        f"- Unicauca: {unicauca['sampled_rows']:,} capped rows from {unicauca['rows_read']:,} source rows; "
        f"{len(unicauca['seeds'])} seeds; group split by `flow_key`; cap={unicauca['per_class_cap']} per label.\n"
        f"- Packet data: {cross['row_cap_per_class']:,} packet rows per class for each domain; "
        f"{len(cross['seeds'])} seeds per transfer direction; labels and sampled counts are recorded in "
        "`report/cross_dataset/evaluation.json`.\n"
        "- Numeric scaling and categorical encoding were fitted on source training data only.\n\n"
        "## Within-dataset results\n\n"
        + within
        + "\n\n"
        + f"Seed-0 group split diagnostics: majority-class test accuracy {_pct(diagnosis['majority_class_accuracy'])}; "
        + f"{diagnosis['labels_fewer_than_10_sampled']} labels had fewer than 10 samples in the capped Unicauca sample "
        + f"({diagnosis['labels_fewer_than_10_raw']} in raw counts). RandomForest was evaluated on "
        + f"{diagnosis['test_samples']:,} held-out rows. Top-k confusion matrices are saved under "
        "`unicauca_diagnosis/top_10/` and `unicauca_diagnosis/top_15/`.\n\n"
        "## Cross-dataset results\n\n"
        + cross_table
        + "\n\n"
        + "Per-seed baseline spread:\n"
        + "\n".join(seed_lines)
        + "\n\n5G Netflix originates from one capture file.\n\n"
        "## Efficiency\n\n"
        + efficiency_table
        + "\n\nFLOPs are project forward-hook estimates: Conv1d/Linear multiply-add counted as 2 FLOPs per MAC; non-Conv/Linear operations are not counted. The measured DSC models had fewer estimated FLOPs and higher CPU latency; depthwise memory-bound execution is a plausible explanation, not directly profiled.\n\n"
        "## Explanation consistency\n\n"
        + consistency_table
        + "\n\nSHAP ranks used 10 evaluation samples per domain and 8 background rows. LIME used 10 held-out samples per dataset (5 correct, 5 misclassified), 1,000 perturbations per sample, and the source training partition as its tabular reference data; the exact row count is in each JSON artifact.\n\n"
        "## Limitations\n\n"
        + raw_limitations.strip()
        + "\n\nAdditional current-run limitations: all 5G Netflix samples came from one capture file; packet sampling was capped by rows during recursive file traversal and was not group-aware; Unicauca uses aggregated flow features while the cross-dataset task uses packet features, so it is not cross-comparable.\n\n"
        "## Future work\n\n"
        "- Obtain the paper's exact class list, preprocessing code, and train/test protocol before claiming a strict reproduction.\n"
        "- Repeat packet sampling with file/session-aware splits and broader capture coverage.\n"
        "- Profile CPU hardware counters to test the memory-bound explanation for depthwise latency.\n"
        "- Validate explanation ranking stability on larger held-out and background samples.\n"
    )
    (RESULTS_ROOT / "REPORT_SUMMARY.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    generate()
