"""TASK 1b: rebuild packet flows in fixed 10-second windows."""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.yaml"
DATA_ROOT = ROOT.parent / "Dataset"
WINDOW_SECONDS = 10
SEED = 42

COMMON_FEATURES = [
    "duration",
    "packet_count",
    "byte_count",
    "forward_packet_count",
    "reverse_packet_count",
    "forward_byte_count",
    "reverse_byte_count",
    "packet_length_mean",
    "packet_length_std",
    "packet_length_min",
    "packet_length_max",
    "inter_arrival_mean",
    "inter_arrival_std",
    "inter_arrival_min",
    "inter_arrival_max",
    "protocol",
]


def parse_ut_timestamp(values: pd.Series) -> pd.Series:
    text = values.astype("string")
    stripped = text.str.replace(r"\s+[A-Z]{2,4}$", "", regex=True)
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


def finalize_window_flows(
    packet_groups: dict,
    label: str,
    file_name: str,
) -> list[dict]:
    flows = []
    for key, packets in packet_groups.items():
        if not packets:
            continue
        packets.sort(key=lambda item: item[0])
        times = np.asarray([item[0].timestamp() for item in packets], dtype=float)
        lengths = np.asarray([item[1] for item in packets], dtype=float)
        if not np.isfinite(lengths).all():
            lengths = lengths[np.isfinite(lengths)]
        if len(lengths) == 0:
            continue
        elapsed = np.diff(times)
        elapsed = elapsed[np.isfinite(elapsed)]
        duration = float(times[-1] - times[0]) if len(times) >= 2 else 0.0
        forward_count = int(len(lengths))
        protocol = int(key[-2]) if str(key[-2]).lstrip("-").isdigit() else -1
        flows.append(
            {
                "duration": duration,
                "packet_count": forward_count,
                "byte_count": float(np.nansum(lengths)),
                "forward_packet_count": forward_count,
                "reverse_packet_count": 0,
                "forward_byte_count": float(np.nansum(lengths)),
                "reverse_byte_count": 0.0,
                "packet_length_mean": float(np.mean(lengths)),
                "packet_length_std": float(np.std(lengths)),
                "packet_length_min": float(np.min(lengths)),
                "packet_length_max": float(np.max(lengths)),
                "inter_arrival_mean": float(np.mean(elapsed)) if len(elapsed) else 0.0,
                "inter_arrival_std": float(np.std(elapsed)) if len(elapsed) else 0.0,
                "inter_arrival_min": float(np.min(elapsed)) if len(elapsed) else 0.0,
                "inter_arrival_max": float(np.max(elapsed)) if len(elapsed) else 0.0,
                "protocol": protocol,
                "label": label,
                "source_file": file_name,
            }
        )
    return flows


def utmobile_flows(
    cap_per_class: int = 5000,
    files_per_class: int = 60,
    partial_output: Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    folder = Path(config["datasets"]["utmobile"]["path"])
    files = sorted(
        path
        for path in folder.rglob("*.csv")
        if path.stem.lower().startswith(("netflix", "youtube"))
    )
    sampled_files = []
    for label in ("netflix", "youtube"):
        label_files = [path for path in files if path.stem.lower().startswith(label)]
        random.Random(SEED).shuffle(label_files)
        sampled_files.extend(label_files[:files_per_class])
    files = sorted(set(sampled_files))
    if partial_output is not None:
        partial_output.mkdir(parents=True, exist_ok=True)
        (partial_output / "sampled_files.txt").write_text(
            "\n".join(str(path) for path in files) + "\n",
            encoding="utf-8",
        )
    flows_by_class: dict[str, list[dict]] = {"netflix": [], "youtube": []}
    per_file = {}
    packets_read = 0
    print("UTMobile timestamp diagnostic:")
    diagnostics = 0
    for path in files:
        label = "netflix" if path.stem.lower().startswith("netflix") else "youtube"
        if len(flows_by_class[label]) >= cap_per_class:
            continue
        packet_groups: dict = defaultdict(list)
        file_packets = 0
        file_windows: set[int] = set()
        for chunk in pd.read_csv(
            path,
            chunksize=50_000,
            low_memory=False,
        ):
            file_packets += len(chunk)
            packets_read += len(chunk)
            if "frame.time" not in chunk or "frame.len" not in chunk:
                continue
            times = parse_ut_timestamp(chunk["frame.time"])
            lengths = pd.to_numeric(chunk["frame.len"], errors="coerce")
            src = chunk.get("ip.src", pd.Series("unknown", index=chunk.index)).astype(str)
            dst = chunk.get("ip.dst", pd.Series("unknown", index=chunk.index)).astype(str)
            tcp_src = pd.to_numeric(chunk.get("tcp.srcport", pd.Series(np.nan, index=chunk.index)), errors="coerce")
            tcp_dst = pd.to_numeric(chunk.get("tcp.dstport", pd.Series(np.nan, index=chunk.index)), errors="coerce")
            udp_src = pd.to_numeric(chunk.get("udp.srcport", pd.Series(np.nan, index=chunk.index)), errors="coerce")
            udp_dst = pd.to_numeric(chunk.get("udp.dstport", pd.Series(np.nan, index=chunk.index)), errors="coerce")
            protocol = pd.to_numeric(chunk.get("ip.proto", pd.Series(-1, index=chunk.index)), errors="coerce").fillna(-1)
            if diagnostics < 3:
                sample = chunk.iloc[:5]
                print(
                    f"  file={path.name}",
                    "column=frame.time",
                    f"dtype={sample['frame.time'].dtype}",
                    f"first5={sample['frame.time'].tolist()}",
                    "units=nanosecond timestamp text in CDT",
                )
                diagnostics += 1
            valid = times.notna() & lengths.notna()
            for index in np.flatnonzero(valid.to_numpy()):
                timestamp = times.iloc[index]
                epoch = timestamp.timestamp()
                window = int(epoch // WINDOW_SECONDS) * WINDOW_SECONDS
                src_port = tcp_src.iloc[index]
                dst_port = tcp_dst.iloc[index]
                if pd.isna(src_port):
                    src_port = udp_src.iloc[index]
                if pd.isna(dst_port):
                    dst_port = udp_dst.iloc[index]
                if pd.isna(src_port):
                    src_port = -1
                if pd.isna(dst_port):
                    dst_port = -1
                protocol_value = int(protocol.iloc[index])
                key = (
                    str(src.iloc[index]),
                    str(dst.iloc[index]),
                    int(src_port),
                    int(dst_port),
                    protocol_value,
                    window,
                )
                packet_groups[key].append(
                    (timestamp, float(lengths.iloc[index]))
                )
        file_flows = finalize_window_flows(packet_groups, label, str(path))
        remaining = cap_per_class - len(flows_by_class[label])
        if len(file_flows) > remaining:
            rng = np.random.default_rng(SEED)
            positions = rng.choice(len(file_flows), size=remaining, replace=False)
            file_flows = [file_flows[position] for position in sorted(positions)]
        flows_by_class[label].extend(file_flows)
        per_file[str(path)] = {
            "packets_read": file_packets,
            "flows_produced": len(file_flows),
            "label": label,
        }
        print(
            f"UTMobile file={path.name} packets_read={file_packets} "
            f"flows_produced={len(file_flows)} cumulative_{label}="
            f"{len(flows_by_class[label])}",
            flush=True,
        )
    frame_rows = flows_by_class["netflix"] + flows_by_class["youtube"]
    frame = pd.DataFrame(frame_rows)
    features = frame[COMMON_FEATURES].copy()
    labels = frame["label"].copy()
    return features, labels, {
        "packets_read": packets_read,
        "per_file": per_file,
        "flows_per_class": labels.value_counts().to_dict(),
    }


def fiveg_flows(
    cap_per_class: int = 5000,
    max_windows_per_file: int = 300,
    partial_output: Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict]:
    folder = Path(config["datasets"]["5g"]["path"])
    files = sorted(
        path
        for path in folder.rglob("*.csv")
        if path.parent.name.lower() in {"netflix", "youtube", "youtube_live"}
    )
    flows_by_class: dict[str, list[dict]] = {"netflix": [], "youtube": []}
    per_file = {}
    packets_read = 0
    for path in files:
        parent = path.parent.name.lower()
        label = "youtube" if parent in {"youtube", "youtube_live"} else "netflix"
        if len(flows_by_class[label]) >= cap_per_class:
            continue
        packet_groups: dict = defaultdict(list)
        file_packets = 0
        file_windows: set[int] = set()
        for chunk in pd.read_csv(
            path,
            chunksize=50_000,
            low_memory=False,
        ):
            file_packets += len(chunk)
            packets_read += len(chunk)
            if "Time" not in chunk or "Length" not in chunk:
                continue
            times = parse_5g_timestamp(chunk["Time"])
            lengths = pd.to_numeric(chunk["Length"], errors="coerce")
            src = chunk.get("Source", pd.Series("unknown", index=chunk.index)).astype(str)
            dst = chunk.get("Destination", pd.Series("unknown", index=chunk.index)).astype(str)
            protocols = chunk.get("Protocol", pd.Series("Unknown", index=chunk.index)).astype(str)
            protocol_code = protocols.map(
                {"TCP": 6, "UDP": 17, "ICMP": 1}
            ).fillna(-1)
            valid = times.notna() & lengths.notna()
            for index in np.flatnonzero(valid.to_numpy()):
                timestamp = times.iloc[index]
                window = int(timestamp.timestamp() // WINDOW_SECONDS) * WINDOW_SECONDS
                key = (
                    str(src.iloc[index]),
                    str(dst.iloc[index]),
                    str(protocols.iloc[index]),
                    int(protocol_code.iloc[index]),
                    window,
                )
                packet_groups[key].append(
                    (timestamp, float(lengths.iloc[index]))
                )
                file_windows.add(window)
            if len(file_windows) >= max_windows_per_file:
                break
        file_flows = finalize_window_flows(packet_groups, label, str(path))
        remaining = cap_per_class - len(flows_by_class[label])
        if len(file_flows) > remaining:
            rng = np.random.default_rng(SEED)
            positions = rng.choice(len(file_flows), size=remaining, replace=False)
            file_flows = [file_flows[position] for position in sorted(positions)]
        flows_by_class[label].extend(file_flows)
        per_file[str(path)] = {
            "packets_read": file_packets,
            "flows_produced": len(file_flows),
            "label": label,
        }
        print(
            f"5G file={path.name} packets_read={file_packets} "
            f"flows_produced={len(file_flows)} cumulative_{label}="
            f"{len(flows_by_class[label])}",
            flush=True,
        )
    frame_rows = flows_by_class["netflix"] + flows_by_class["youtube"]
    frame = pd.DataFrame(frame_rows)
    features = frame[COMMON_FEATURES].copy()
    labels = frame["label"].copy()
    return features, labels, {
        "packets_read": packets_read,
        "per_file": per_file,
        "flows_per_class": labels.value_counts().to_dict(),
    }


with CONFIG_PATH.open("r", encoding="utf-8") as source:
    config = yaml.safe_load(source)
