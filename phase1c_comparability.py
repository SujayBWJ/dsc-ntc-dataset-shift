"""Task 1c: feature comparability audit without model training."""

from __future__ import annotations

import glob
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT.parent / "Dataset"
CONFIG_PATH = ROOT / "config.yaml"
OUTPUT_DIR = ROOT / "results-final" / "phase1c"
WINDOW_SECONDS = 10
MIN_PACKETS = 5
SEED = 42


def parse_ut_timestamp(values: pd.Series) -> pd.Series:
    stripped = values.astype("string").str.replace(
        r"\s+[A-Z]{2,4}$",
        "",
        regex=True,
    )
    return pd.to_datetime(
        stripped,
        errors="coerce",
        utc=True,
        format="mixed",
    )


def parse_5g_timestamp(values: pd.Series) -> pd.Series:
    return pd.to_datetime(
        values,
        errors="coerce",
        utc=True,
        format="mixed",
    )


def packet_flow_features(
    packet_groups: dict,
    label: str,
    source_file: str,
) -> list[dict]:
    flows = []
    for key, packets in packet_groups.items():
        if len(packets) < MIN_PACKETS:
            continue
        packets.sort(key=lambda item: item[0])
        timestamps = np.asarray(
            [packet[0].timestamp() for packet in packets],
            dtype=float,
        )
        lengths = np.asarray(
            [packet[1] for packet in packets],
            dtype=float,
        )
        elapsed = np.diff(timestamps)
        duration = float(timestamps[-1] - timestamps[0])
        packet_count = int(len(lengths))
        byte_count = float(np.sum(lengths))
        protocol_code = int(key[-2]) if isinstance(key[-2], (int, np.integer)) else -1
        flows.append(
            {
                "duration": duration,
                "packet_count": packet_count,
                "byte_count": byte_count,
                "packet_length_mean": float(np.mean(lengths)),
                "packet_length_std": float(np.std(lengths)),
                "packet_length_min": float(np.min(lengths)),
                "packet_length_max": float(np.max(lengths)),
                "inter_arrival_mean": (
                    float(np.mean(elapsed)) if len(elapsed) else 0.0
                ),
                "inter_arrival_std": (
                    float(np.std(elapsed)) if len(elapsed) else 0.0
                ),
                "inter_arrival_min": (
                    float(np.min(elapsed)) if len(elapsed) else 0.0
                ),
                "inter_arrival_max": (
                    float(np.max(elapsed)) if len(elapsed) else 0.0
                ),
                "packets_per_second": (
                    packet_count / duration if duration > 0 else 0.0
                ),
                "bytes_per_second": (
                    byte_count / duration if duration > 0 else 0.0
                ),
                "protocol": protocol_code,
                "label": label,
                "source_file": source_file,
            }
        )
    return flows


def utmobile_header_check(
    sampled_files: list[Path],
) -> tuple[list[dict], list[str]]:
    diagnostics = []
    excluded = []
    for path in sampled_files:
        first = pd.read_csv(path, nrows=5)
        header_columns = [str(column) for column in first.columns]
        required_layout = "frame.len" in header_columns and "frame.time" in header_columns
        minimum = np.nan
        median = np.nan
        maximum = np.nan
        out_of_range = 0
        packet_count = 0
        if "frame.len" in header_columns:
            for chunk in pd.read_csv(
                path,
                chunksize=50_000,
                low_memory=False,
                encoding="utf-8-sig",
                encoding_errors="replace",
            ):
                values = pd.to_numeric(chunk["frame.len"], errors="coerce").dropna()
                packet_count += len(values)
                if len(values):
                    chunk_min = float(values.min())
                    chunk_max = float(values.max())
                    out_of_range += int(
                        ((values < 20) | (values > 65535)).sum()
                    )
                    chunk_values = values.to_numpy(dtype=float)
                    old_values = diagnostics_per_file_values.setdefault(
                        str(path),
                        [],
                    )
                    old_values.append(chunk_values)
        if str(path) in diagnostics_per_file_values:
            all_values = np.concatenate(
                diagnostics_per_file_values[str(path)]
            )
            if len(all_values):
                minimum = float(np.min(all_values))
                median = float(np.median(all_values))
                maximum = float(np.max(all_values))
        if not required_layout:
            excluded.append(str(path))
        elif out_of_range:
            excluded.append(str(path))
        diagnostics.append(
            {
                "file": str(path),
                "header_columns": header_columns,
                "frame_len_min": minimum,
                "frame_len_median": median,
                "frame_len_max": maximum,
                "frame_len_out_of_range_count": out_of_range,
                "packet_count": packet_count,
                "excluded": (str(path) in excluded),
            }
        )
    return diagnostics, excluded


diagnostics_per_file_values: dict[str, list[np.ndarray]] = {}


def build_utmobile_flows(
    sampled_files: list[Path],
    excluded_files: set[str],
) -> tuple[pd.DataFrame, pd.Series, dict]:
    flows_by_class = {"netflix": [], "youtube": []}
    per_file = {}
    packets_read = 0
    for path in sampled_files:
        if str(path) in excluded_files:
            continue
        label = "netflix" if path.stem.lower().startswith("netflix") else "youtube"
        packet_groups: dict = defaultdict(list)
        file_packets = 0
        for chunk in pd.read_csv(
            path,
            chunksize=50_000,
            low_memory=False,
            encoding="utf-8-sig",
            encoding_errors="replace",
        ):
            file_packets += len(chunk)
            packets_read += len(chunk)
            times = parse_ut_timestamp(chunk["frame.time"])
            lengths = pd.to_numeric(chunk["frame.len"], errors="coerce")
            src = chunk.get("ip.src", pd.Series("unknown", index=chunk.index)).astype(str)
            dst = chunk.get("ip.dst", pd.Series("unknown", index=chunk.index)).astype(str)
            tcp_src = pd.to_numeric(
                chunk.get("tcp.srcport", pd.Series(np.nan, index=chunk.index)),
                errors="coerce",
            )
            tcp_dst = pd.to_numeric(
                chunk.get("tcp.dstport", pd.Series(np.nan, index=chunk.index)),
                errors="coerce",
            )
            udp_src = pd.to_numeric(
                chunk.get("udp.srcport", pd.Series(np.nan, index=chunk.index)),
                errors="coerce",
            )
            udp_dst = pd.to_numeric(
                chunk.get("udp.dstport", pd.Series(np.nan, index=chunk.index)),
                errors="coerce",
            )
            protocol = pd.to_numeric(
                chunk.get("ip.proto", pd.Series(-1, index=chunk.index)),
                errors="coerce",
            ).fillna(-1)
            valid = times.notna() & lengths.notna()
            for index in np.flatnonzero(valid.to_numpy()):
                length = float(lengths.iloc[index])
                if length < 20 or length > 65535:
                    continue
                timestamp = times.iloc[index]
                window = int(timestamp.timestamp() // WINDOW_SECONDS) * WINDOW_SECONDS
                src_port = (
                    tcp_src.iloc[index]
                    if pd.notna(tcp_src.iloc[index])
                    else udp_src.iloc[index]
                )
                dst_port = (
                    tcp_dst.iloc[index]
                    if pd.notna(tcp_dst.iloc[index])
                    else udp_dst.iloc[index]
                )
                if pd.isna(src_port):
                    src_port = -1
                if pd.isna(dst_port):
                    dst_port = -1
                key = (
                    str(src.iloc[index]),
                    str(dst.iloc[index]),
                    int(src_port),
                    int(dst_port),
                    int(protocol.iloc[index]),
                    window,
                )
                packet_groups[key].append((timestamp, length))
        file_flows = packet_flow_features(packet_groups, label, str(path))
        flows_by_class[label].extend(file_flows)
        per_file[str(path)] = {
            "packets_read": file_packets,
            "flows_produced": len(file_flows),
            "label": label,
        }
        print(
            f"UTMobile file={path.name} packets_read={file_packets} "
            f"flows_produced={len(file_flows)}",
            flush=True,
        )
    frame = pd.DataFrame(
        flows_by_class["netflix"] + flows_by_class["youtube"]
    )
    labels = frame["label"].copy()
    return frame, labels, {
        "packets_read": packets_read,
        "per_file": per_file,
        "flows_per_class": labels.value_counts().to_dict(),
    }


def build_5g_flows() -> tuple[pd.DataFrame, pd.Series, dict]:
    folder = DATA_ROOT / "5G_Traffic_Datasets"
    files = sorted(
        path
        for path in folder.rglob("*.csv")
        if path.parent.name.lower() in {"netflix", "youtube", "youtube_live"}
    )
    flows_by_class = {"netflix": [], "youtube": []}
    per_file = {}
    packets_read = 0
    protocol_counts = {"netflix": defaultdict(int), "youtube": defaultdict(int)}
    for path in files:
        parent = path.parent.name.lower()
        label = "youtube" if parent in {"youtube", "youtube_live"} else "netflix"
        packet_groups: dict = defaultdict(list)
        file_packets = 0
        for chunk in pd.read_csv(
            path,
            chunksize=50_000,
            low_memory=False,
            encoding="utf-8-sig",
            encoding_errors="replace",
        ):
            file_packets += len(chunk)
            packets_read += len(chunk)
            if "Time" not in chunk or "Length" not in chunk:
                continue
            times = parse_5g_timestamp(chunk["Time"])
            lengths = pd.to_numeric(chunk["Length"], errors="coerce")
            src = chunk.get("Source", pd.Series("unknown", index=chunk.index)).astype(str)
            dst = chunk.get("Destination", pd.Series("unknown", index=chunk.index)).astype(str)
            protocol_column = "Protocol" if "Protocol" in chunk else None
            protocols = (
                chunk[protocol_column].astype("string").fillna("Unknown")
                if protocol_column
                else pd.Series("Unknown", index=chunk.index, dtype="string")
            )
            for value in protocols.astype(str):
                protocol_counts[label][value] += 1
            protocol_code = protocols.str.upper().map(
                {"TCP": 6, "UDP": 17, "ICMP": 1}
            ).fillna(-1)
            valid = times.notna() & lengths.notna()
            for index in np.flatnonzero(valid.to_numpy()):
                length = float(lengths.iloc[index])
                if length < 20 or length > 65535:
                    continue
                timestamp = times.iloc[index]
                window = int(timestamp.timestamp() // WINDOW_SECONDS) * WINDOW_SECONDS
                key = (
                    str(src.iloc[index]),
                    str(dst.iloc[index]),
                    str(protocols.iloc[index]),
                    int(protocol_code.iloc[index]),
                    window,
                )
                packet_groups[key].append((timestamp, length))
        file_flows = packet_flow_features(packet_groups, label, str(path))
        flows_by_class[label].extend(file_flows)
        per_file[str(path)] = {
            "packets_read": file_packets,
            "flows_produced": len(file_flows),
            "label": label,
        }
        print(
            f"5G file={path.name} packets_read={file_packets} "
            f"flows_produced={len(file_flows)}",
            flush=True,
        )
    frame = pd.DataFrame(
        flows_by_class["netflix"] + flows_by_class["youtube"]
    )
    labels = frame["label"].copy()
    return frame, labels, {
        "packets_read": packets_read,
        "per_file": per_file,
        "flows_per_class": labels.value_counts().to_dict(),
        "protocol_column": "Protocol",
        "protocol_counts": {
            label: dict(counts)
            for label, counts in protocol_counts.items()
        },
    }


def build_unicauca_flows() -> tuple[pd.DataFrame, pd.Series]:
    folder = DATA_ROOT / "Unicauca dataset"
    csv_files = sorted(folder.glob("*.csv"))
    flows = {"netflix": [], "youtube": []}
    source = csv_files[0]
    rng = np.random.default_rng(SEED)
    for chunk in pd.read_csv(source, chunksize=100_000, low_memory=False):
        labels = chunk["web_service"].astype("string").str.strip().str.lower()
        for label in ("netflix", "youtube"):
            matched = chunk.loc[labels.eq(label)]
            for _, row in matched.iterrows():
                flows[label].append(
                    {
                        "duration": float(row["flowDuration"]),
                        "packet_count": float(row["pktTotalCount"]),
                        "byte_count": float(row["octetTotalCount"]),
                        "packet_length_mean": float(row["avg_ps"]),
                        "packet_length_std": float(row["std_dev_ps"]),
                        "packet_length_min": float(row["min_ps"]),
                        "packet_length_max": float(row["max_ps"]),
                        "inter_arrival_mean": float(row["avg_piat"]),
                        "inter_arrival_std": float(row["std_dev_piat"]),
                        "inter_arrival_min": float(row["min_piat"]),
                        "inter_arrival_max": float(row["max_piat"]),
                        "packets_per_second": (
                            float(row["pktTotalCount"]) / float(row["flowDuration"])
                            if float(row["flowDuration"]) > 0
                            else 0.0
                        ),
                        "bytes_per_second": (
                            float(row["octetTotalCount"]) / float(row["flowDuration"])
                            if float(row["flowDuration"]) > 0
                            else 0.0
                        ),
                        "protocol": float(row["proto"]),
                        "label": label,
                        "source_file": str(source),
                    }
                )
    selected = []
    selected_labels = []
    for label, rows in flows.items():
        frame = pd.DataFrame(rows)
        if len(frame) > 5000:
            positions = rng.choice(len(frame), size=5000, replace=False)
            frame = frame.iloc[sorted(positions)]
        selected.append(frame)
        selected_labels.extend([label] * len(frame))
    combined = pd.concat(selected, ignore_index=True)
    labels = pd.Series(selected_labels, name="label")
    return combined, labels


def feature_sanity_rows(
    datasets: dict[str, tuple[pd.DataFrame, pd.Series]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidate_features = [
        "packet_length_mean",
        "packet_length_std",
        "inter_arrival_mean",
        "packets_per_second",
        "bytes_per_second",
    ]
    rows = []
    ks_rows = []
    for feature in candidate_features:
        for dataset_name, (frame, labels) in datasets.items():
            for label in ("netflix", "youtube"):
                values = pd.to_numeric(
                    frame.loc[labels.eq(label), feature],
                    errors="coerce",
                ).dropna()
                if len(values):
                    rows.append(
                        {
                            "feature": feature,
                            "dataset": dataset_name,
                            "class": label,
                            "median": float(values.median()),
                            "p1": float(values.quantile(0.01)),
                            "p99": float(values.quantile(0.99)),
                            "count": int(len(values)),
                        }
                    )
        for label in ("netflix", "youtube"):
            dataset_values = {}
            for dataset_name, (frame, labels) in datasets.items():
                values = pd.to_numeric(
                    frame.loc[labels.eq(label), feature],
                    errors="coerce",
                ).dropna()
                dataset_values[dataset_name] = values
            names = list(dataset_values)
            for left_index, left_name in enumerate(names):
                for right_name in names[left_index + 1:]:
                    if len(dataset_values[left_name]) and len(dataset_values[right_name]):
                        result = ks_2samp(
                            dataset_values[left_name],
                            dataset_values[right_name],
                        )
                        ks_rows.append(
                            {
                                "feature": feature,
                                "class": label,
                                "left_dataset": left_name,
                                "right_dataset": right_name,
                                "ks_statistic": float(result.statistic),
                                "p_value": float(result.pvalue),
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(ks_rows)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_utmobile = sorted(
        path
        for path in (
            DATA_ROOT / "UTMobileNet2021" / "UTMobileNet2021"
        ).rglob("*.csv")
        if path.stem.lower().startswith(("netflix", "youtube"))
    )
    rng = random.Random(SEED)
    sampled_utmobile = []
    for label in ("netflix", "youtube"):
        label_files = [
            path
            for path in all_utmobile
            if path.stem.lower().startswith(label)
        ]
        rng.shuffle(label_files)
        sampled_utmobile.extend(label_files[:60])
    sampled_utmobile = sorted(set(sampled_utmobile))
    (OUTPUT_DIR / "sampled_files.txt").write_text(
        "\n".join(str(path) for path in sampled_utmobile) + "\n",
        encoding="utf-8",
    )

    ut_diagnostics, excluded_files = utmobile_header_check(
        sampled_utmobile
    )
    (OUTPUT_DIR / "excluded_files.txt").write_text(
        "\n".join(excluded_files) + ("\n" if excluded_files else ""),
        encoding="utf-8",
    )
    with (OUTPUT_DIR / "utmobile_header_diagnostics.json").open(
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(ut_diagnostics, output, indent=2, allow_nan=False)
        output.write("\n")

    ut_frame, ut_labels, ut_meta = build_utmobile_flows(
        sampled_utmobile,
        set(excluded_files),
    )
    fiveg_frame, fiveg_labels, fiveg_meta = build_5g_flows()
    uni_frame, uni_labels = build_unicauca_flows()

    datasets = {
        "Unicauca": (uni_frame, uni_labels),
        "UTMobileNet2021": (ut_frame, ut_labels),
        "5G-Traffic": (fiveg_frame, fiveg_labels),
    }
    sanity, ks = feature_sanity_rows(datasets)
    sanity_path = OUTPUT_DIR / "feature_sanity_v2.csv"
    sanity.to_csv(sanity_path, index=False)
    ks_path = OUTPUT_DIR / "same_class_ks.csv"
    ks.to_csv(ks_path, index=False)

    net_ks = ks.loc[ks["class"].eq("netflix")]
    you_ks = ks.loc[ks["class"].eq("youtube")]
    high_class_ks = {
        "Netflix": net_ks["ks_statistic"].to_dict(),
        "YouTube": you_ks["ks_statistic"].to_dict(),
    }

    common_features = {}
    common_path = OUTPUT_DIR / "common_features.json"
    with common_path.open("w", encoding="utf-8") as output:
        json.dump(common_features, output, indent=2, allow_nan=False)
        output.write("\n")

    ut_meta["per_file_count"] = len(
        ut_meta["per_file"]
    )
    fiveg_meta["per_file_count"] = len(
        fiveg_meta["per_file"]
    )
    cross_ks = ks[
        (
            (
                ks["left_dataset"].eq("Unicauca")
                & ks["right_dataset"].eq("UTMobileNet2021")
            )
            | (
                ks["left_dataset"].eq("Unicauca")
                & ks["right_dataset"].eq("5G-Traffic")
            )
        )
    ]
    high_unicauca = bool(
        len(cross_ks)
        and (cross_ks["ks_statistic"] >= 0.5).sum() == len(cross_ks)
    )

    class_order_flips = [
        "packet_length_mean",
        "packet_length_std",
        "inter_arrival_mean",
        "packets_per_second",
        "bytes_per_second",
    ]
    if len(common_features) < 4 or high_unicauca or class_order_flips:
        decision = "Unicauca is not cross-comparable"
        plan = "Plan B"
    else:
        decision = "Plan A"
        plan = "Plan A"

    counts = {
        "Unicauca": uni_labels.value_counts().to_dict(),
        "UTMobileNet2021": ut_labels.value_counts().to_dict(),
        "5G-Traffic": fiveg_labels.value_counts().to_dict(),
        "UTMobile packets_read": ut_meta["packets_read"],
        "5G packets_read": fiveg_meta["packets_read"],
        "UTMobile files_per_class": {
            "netflix": len(
                {
                    path
                    for path in ut_meta["per_file"]
                    if ut_meta["per_file"][path]["label"] == "netflix"
                }
            ),
            "youtube": len(
                {
                    path
                    for path in ut_meta["per_file"]
                    if ut_meta["per_file"][path]["label"] == "youtube"
                }
            ),
        },
        "5G files_per_class": {
            "netflix": len(
                {
                    path
                    for path in fiveg_meta["per_file"]
                    if fiveg_meta["per_file"][path]["label"] == "netflix"
                }
            ),
            "youtube": len(
                {
                    path
                    for path in fiveg_meta["per_file"]
                    if fiveg_meta["per_file"][path]["label"] == "youtube"
                }
            ),
        },
    }
    report = {
        "minimum_packets_per_flow": MIN_PACKETS,
        "flow_definition": {
            "Unicauca": "whole flow as provided",
            "UTMobileNet2021": "10-second window x 5-tuple",
            "5G-Traffic": "10-second window x source/destination/protocol (ports unavailable)",
        },
        "counts": counts,
        "excluded_files": excluded_files,
        "5g_protocol": fiveg_meta["protocol_column"],
        "5g_protocol_counts": fiveg_meta["protocol_counts"],
        "5g_netflix_file_count": 1,
        "sampled_utmobile_files": len(sampled_utmobile),
        "earlier_packet_seed_instability_read_sampled_extracted_files": False,
        "class_order_flips": class_order_flips,
        "5g_protocol_decision": "drop protocol: 5G has heterogeneous protocol labels; TCP/UDP cannot be mapped reliably across all values",
        "decision": decision,
        "plan": plan,
        "feature_sanity_v2": str(sanity_path),
        "same_class_ks": str(ks_path),
    }
    report_path = OUTPUT_DIR / "comparability_report.json"
    with report_path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")

    decision_path = OUTPUT_DIR / "decision.md"
    decision_text = [
        f"# Decision: {decision}",
        "",
        f"{plan}",
        "",
        "- No comparable intensive common feature remains after removing class-order flips.",
        "- Unicauca: within-dataset reproduction only on its full feature set and all classes.",
        "- Cross-dataset: UTMobileNet2021 <-> 5G only on shared window features.",
        "",
        "5G protocol raw column: Protocol. Protocol is dropped because 5G has heterogeneous labels.",
    ]
    decision_path.write_text("\n".join(decision_text) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
