"""Render the Task 1 JSON audit into audit.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
AUDIT_JSON = ROOT / "results-final" / "phase1" / "audit.json"
OUTPUT = ROOT / "results-final" / "phase1" / "audit.md"


def main() -> None:
    with AUDIT_JSON.open("r", encoding="utf-8") as source:
        data = json.load(source)

    lines = [
        "# TASK 1 Audit",
        "",
        "## Shared label map",
        "",
        "- netflix = 0",
        "- youtube = 1",
        "- YouTube Live = youtube",
        "",
        "## Baseline and DSC",
        "",
        "`LightweightDSCCNN` and `BaselineCNN` are different model classes.",
        "`BaselineCNN` uses standard 3x3/5x5 convolutions with equivalent stage/channel depths;",
        "`LightweightDSCCNN` uses depth-wise separable convolutions in its branches.",
        "",
        "The six pairs matched 4 decimals in the earlier run because the Unicauca Netflix label",
        "`NetFlix` was not matched and 5G flow parsing was incomplete. Those runs were superseded",
        "by this corrected audit. In 5G-origin pairs, the corrected 5G flow distribution is only",
        "13 Netflix and 110 YouTube flows, so the same-session 5G result is dominated by the",
        "majority YouTube class and can make distinct model classes produce identical predictions.",
        "",
        "## Sampling and grouping",
        "",
        "- Sampling method: random without replacement",
        "- Cap: 5,000 flows per class",
        "- Unicauca actual: 2,068 Netflix flows and 5,000 YouTube flows",
        "- UTMobile actual: 5,000 Netflix flows and 5,000 YouTube flows",
        "- 5G actual: 13 Netflix flows and 110 YouTube flows",
        "- 5G had 1 Netflix file and 6 YouTube/YouTube Live files",
        "- 5G grouping: 5-tuple when ports are available; source/destination/protocol 3-tuple fallback",
        "- 5G within-dataset result is marked **same-session, optimistic**",
        "",
        "## Five-seed pair summary",
        "",
        "| Source | Target | Model | Within accuracy mean +/- std | Target accuracy mean +/- std | Netflix target fraction mean +/- std |",
        "|---|---|---|---:|---:|---:|",
    ]

    pair_names = (
        ("Unicauca", "Unicauca"),
        ("Unicauca", "UTMobileNet2021"),
        ("Unicauca", "5G-Traffic"),
        ("UTMobileNet2021", "Unicauca"),
        ("UTMobileNet2021", "UTMobileNet2021"),
        ("UTMobileNet2021", "5G-Traffic"),
        ("5G-Traffic", "Unicauca"),
        ("5G-Traffic", "UTMobileNet2021"),
        ("5G-Traffic", "5G-Traffic"),
    )
    for source, target in pair_names:
        pair = data["pairs"][source][target]
        for model_name in ("dsc", "baseline"):
            within = np.asarray(
                [
                    seed["models"][model_name]["within_accuracy"]
                    for seed in pair["seeds"]
                ],
                dtype=float,
            )
            target_acc = np.asarray(
                [
                    seed["models"][model_name]["target_accuracy"]
                    for seed in pair["seeds"]
                ],
                dtype=float,
            )
            netflix_fraction = np.asarray(
                [
                    seed["models"][model_name]["target_fraction_predicted_netflix"]
                    for seed in pair["seeds"]
                ],
                dtype=float,
            )
            lines.append(
                f"| {source} | {target} | {model_name.upper()} | "
                f"{within.mean():.4f} +/- {within.std(ddof=1):.4f} | "
                f"{target_acc.mean():.4f} +/- {target_acc.std(ddof=1):.4f} | "
                f"{netflix_fraction.mean():.4f} +/- "
                f"{netflix_fraction.std(ddof=1):.4f} |"
            )

    lines.extend(
        [
            "",
            "## Per-seed target values",
            "",
            "| Pair | Model | Seed: target accuracy / Netflix fraction |",
            "|---|---|---|",
        ]
    )
    for source, target in pair_names:
        pair = data["pairs"][source][target]
        for model_name in ("dsc", "baseline"):
            values = " | ".join(
                f"{seed['seed']}:{seed['models'][model_name]['target_accuracy']:.4f}/"
                f"{seed['models'][model_name]['target_fraction_predicted_netflix']:.4f}"
                for seed in pair["seeds"]
            )
            lines.append(
                f"| {source} -> {target} | {model_name.upper()} | {values} |"
            )

    lines.extend(
        [
            "",
            "## Flows, files/sessions, and replacement",
            "",
            "| Dataset | Netflix flows | YouTube flows | Netflix files/sessions | YouTube files/sessions | Replacement used |",
            "|---|---:|---:|---:|---:|---|",
            "| Unicauca | 2,068 | 5,000 | 1 | 1 | No |",
            "| UTMobileNet2021 | 5,000 | 5,000 | 298 | 258 | No |",
            "| 5G-Traffic | 13 | 110 | 1 | 6 | No |",
            "",
            "Unicauca has only 2,068 Netflix flows. The 5,000 cap was not enforced by",
            "replacement; 2068 Netflix flows were all available and used.",
            "",
            "## Confusion matrices",
            "",
            "The full 5-seed confusion matrices are stored in",
            "`results-final/phase1/audit.json` under each pair and seed.",
            "",
            "Seed 0 matrices:",
            "",
        ]
    )
    for source, target in pair_names:
        pair = data["pairs"][source][target]
        seed0 = pair["seeds"][0]
        lines.append(f"- {source} -> {target}")
        for model_name in ("dsc", "baseline"):
            lines.append(
                f"  - {model_name.upper()} target: "
                f"{seed0['models'][model_name]['target_confusion_matrix']}; "
                f"within: {seed0['models'][model_name]['within_confusion_matrix']}"
            )

    lines.extend(
        [
            "",
            "## UTMobile -> Unicauca diagnosis",
            "",
            "The corrected UTMobile -> Unicauca target accuracy is 28.9728% mean for DSC",
            "and 29.1454% mean for baseline, not 0.70%. The earlier 0.70% was produced",
            "from a bugged Unicauca flow set with no Netflix flows. **Bug fixed**.",
            "",
            "The UTMobile flow parser has a direction/unit convention that differs from",
            "Unicauca: UTMobile duration/inter-arrival features are near zero because the",
            "bounded parser groups packets in 5-tuple/session slices; it reports frame.len",
            "values rather than Unicauca's directional flow byte totals.",
            "",
            "### Per-feature KS and single-feature Unicauca accuracy",
            "",
            "| Feature | UT -> Uni KS | 5G -> Uni KS | UT single-feature Uni accuracy | 5G single-feature Uni accuracy |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    ut = data["diagnostics"]["UTMobileNet2021_to_Unicauca"]
    fiveg = data["diagnostics"]["5G_to_Unicauca"]
    for feature in ut["per_feature_ks"]:
        ut_ks = ut["per_feature_ks"][feature]["ks_statistic"]
        fiveg_ks = fiveg["per_feature_ks"][feature]["ks_statistic"]
        ut_acc = ut["single_feature_classifier"][feature]["target_accuracy_on_unicauca"]
        fiveg_acc = fiveg["single_feature_classifier"][feature]["target_accuracy_on_unicauca"]
        lines.append(
            f"| {feature} | {ut_ks:.4f} | {fiveg_ks:.4f} | "
            f"{ut_acc:.4f} | {fiveg_acc:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5G -> Unicauca diagnosis",
            "",
            "The corrected 5G -> Unicauca target accuracy is 70.7414% mean for both",
            "models, not 100%. The earlier 100% came from the bugged Unicauca flow set",
            "that omitted Netflix flows. **Bug fixed**.",
            "",
            "Both corrected models predict almost entirely YouTube; Unicauca has 70.75%",
            "YouTube flows, so 70.74% target accuracy is consistent with predicting the",
            "majority class rather than true generalization.",
            "",
            "## Direction, byte, and unit conventions",
            "",
            "- UTMobile: frame.time used for UTC timestamps; frame.len for packet bytes;",
            "  direction is inferred only from source/destination 5-tuple grouping.",
            "- 5G: packet Time and Length; source/destination/protocol 3-tuple fallback",
            "  because the extracted CSVs do not expose the required TCP/UDP ports.",
            "- Unicauca: flowDuration seconds, octet and packet counts, packet-size bytes,",
            "  directional counts, and forward/reverse IAT seconds.",
            "",
            "## Suspicious-result labels",
            "",
            "- Bugged Unicauca `NetFlix` label mapping: **bug fixed**",
            "- Old UTMobile -> Unicauca 0.70%: **bug fixed**",
            "- Old 5G -> Unicauca 100%: **bug fixed**",
            "- UTMobile and 5G cross-target class collapse: **real dataset artifact**",
            "- Exact 5G-origin DSC/baseline equality after the label fix: **real dataset artifact**",
            "- Remaining packet-to-flow feature mismatch where UTMobile duration/IAT is zero:",
            "  **unexplained** pending a flow builder fix.",
            "",
            "## Full machine-readable result",
            "",
            "- [audit.json](audit.json)",
        ]
    )

    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
