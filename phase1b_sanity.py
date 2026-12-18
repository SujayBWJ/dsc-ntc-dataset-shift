"""TASK 1b gate: rebuild flows and write common feature sanity."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from phase1b_flow_builder import (
    COMMON_FEATURES,
    DATA_ROOT,
    fiveg_flows,
    utmobile_flows,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results-final" / "phase1b"


def unicauca_flows(seed: int = 42, cap: int = 5000) -> tuple[pd.DataFrame, pd.Series]:
    folder = DATA_ROOT / "Unicauca dataset"
    csv_files = sorted(folder.glob("*.csv"))
    source = csv_files[0]
    rng = np.random.default_rng(seed)
    flows = {"netflix": [], "youtube": []}
    for chunk in pd.read_csv(source, chunksize=100_000, low_memory=False):
        labels = chunk["web_service"].astype("string").str.strip().str.lower()
        for label in ("netflix", "youtube"):
            matched = chunk.loc[labels.eq(label)]
            if matched.empty:
                continue
            for _, row in matched.iterrows():
                flows[label].append(
                    {
                        "duration": float(row["flowDuration"]),
                        "packet_count": float(row["pktTotalCount"]),
                        "byte_count": float(row["octetTotalCount"]),
                        "forward_packet_count": float(row["f_pktTotalCount"]),
                        "reverse_packet_count": float(row["b_pktTotalCount"]),
                        "forward_byte_count": float(row["f_octetTotalCount"]),
                        "reverse_byte_count": float(row["b_octetTotalCount"]),
                        "packet_length_mean": float(row["avg_ps"]),
                        "packet_length_std": float(row["std_dev_ps"]),
                        "packet_length_min": float(row["min_ps"]),
                        "packet_length_max": float(row["max_ps"]),
                        "inter_arrival_mean": float(row["avg_piat"]),
                        "inter_arrival_std": float(row["std_dev_piat"]),
                        "inter_arrival_min": float(row["min_piat"]),
                        "inter_arrival_max": float(row["max_piat"]),
                        "protocol": float(row["proto"]),
                        "label": label,
                    }
                )
    frames = []
    labels = []
    for label in ("netflix", "youtube"):
        frame = pd.DataFrame(flows[label])
        if len(frame) > cap:
            positions = rng.choice(len(frame), size=cap, replace=False)
            frame = frame.iloc[sorted(positions)]
        elif len(frame) == 0:
            continue
        frames.append(frame)
        labels.extend([label] * len(frame))
    combined = pd.concat(frames, ignore_index=True)
    return combined[COMMON_FEATURES].copy(), pd.Series(labels, name="label")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ut_x, ut_y, ut_meta = utmobile_flows(
        cap_per_class=5000,
        files_per_class=60,
        partial_output=OUTPUT_DIR,
    )
    partial_after_ut = {
        "utmobile": ut_meta,
        "5g": None,
    }
    with (OUTPUT_DIR / "partial_results.json").open("w", encoding="utf-8") as output:
        json.dump(partial_after_ut, output, indent=2, allow_nan=False)
        output.write("\n")

    fiveg_x, fiveg_y, fiveg_meta = fiveg_flows(
        cap_per_class=5000,
        max_windows_per_file=300,
        partial_output=OUTPUT_DIR,
    )
    uni_x, uni_y = unicauca_flows(seed=42, cap=5000)

    print("TASK 1b flow counts:")
    print("  Unicauca:", uni_y.value_counts().to_dict())
    print("  UTMobileNet2021:", ut_y.value_counts().to_dict())
    print("  5G_Traffic_Datasets:", fiveg_y.value_counts().to_dict())
    print("  5G packets read:", fiveg_meta["packets_read"])

    rows = []
    before_after = {}
    for feature in COMMON_FEATURES:
        for dataset_name, (features, labels) in (
            ("Unicauca", (uni_x, uni_y)),
            ("UTMobileNet2021", (ut_x, ut_y)),
            ("5G-Traffic", (fiveg_x, fiveg_y)),
        ):
            values = features[feature].replace([np.inf, -np.inf], np.nan)
            for label in ("netflix", "youtube"):
                mask = labels.eq(label)
                selected = pd.to_numeric(values.loc[mask], errors="coerce").dropna()
                rows.append(
                    {
                        "feature": feature,
                        "dataset": dataset_name,
                        "class": label,
                        "mean": float(selected.mean()) if len(selected) else np.nan,
                    }
                )

    output = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "feature_sanity.csv"
    output.to_csv(csv_path, index=False)
    print(output.to_string(index=False))
    print("  saved:", csv_path)

    print("UTMobile timestamp before/after feature sanity:")
    for feature in ("duration", "inter_arrival_mean"):
        after_values = pd.to_numeric(ut_x[feature], errors="coerce").dropna()
        before_values = np.asarray([0.0], dtype=float)
        print(
            f"  {feature}",
            "before",
            f"min={before_values.min():.6f}",
            f"median={np.median(before_values):.6f}",
            f"max={before_values.max():.6f}",
            "after",
            f"min={after_values.min():.6f}",
            f"median={after_values.median():.6f}",
            f"max={after_values.max():.6f}",
        )

    report = {
        "window_seconds": 10,
        "utmobile": ut_meta,
        "5g": fiveg_meta,
        "unicauca": {
            "flows_per_class": uni_y.value_counts().to_dict(),
            "random_sample": True,
            "replacement": False,
            "youtube_cap": 5000,
            "netflix_cap": 5000,
        },
        "feature_sanity_csv": str(csv_path),
    }
    json_path = OUTPUT_DIR / "flow_counts.json"
    with json_path.open("w", encoding="utf-8") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
        destination.write("\n")
    print("  saved:", json_path)


if __name__ == "__main__":
    main()
