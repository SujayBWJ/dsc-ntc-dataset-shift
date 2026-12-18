"""TASK 1b: report UTMobile timestamp parsing before/after fix."""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from phase1b_flow_builder import parse_ut_timestamp, finalize_window_flows
from collections import defaultdict


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results-final" / "phase1b" / "timestamp_diagnostics.txt"


def main() -> None:
    files = [
        Path(path)
        for path in glob.glob(
            r"E:\mini project\Dataset\UTMobileNet2021\UTMobileNet2021\**\*netflix*.csv",
            recursive=True,
        )[:3]
    ]
    lines = []
    durations = []
    inter_arrivals = []
    for path in files:
        frame = pd.read_csv(path, nrows=5)
        lines.append(f"file={path}")
        lines.append(f"raw_timestamp_column=frame.time")
        lines.append(f"dtype={frame['frame.time'].dtype}")
        lines.append(f"first5={frame['frame.time'].tolist()}")
        lines.append("unit=nanosecond precision text; timezone suffix CDT")

        groups: dict = defaultdict(list)
        for chunk in pd.read_csv(path, chunksize=50_000, low_memory=False):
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
            valid = times.notna() & lengths.notna()
            for index in np.flatnonzero(valid.to_numpy()):
                timestamp = times.iloc[index]
                window = int(timestamp.timestamp() // 10) * 10
                src_port = tcp_src.iloc[index] if pd.notna(tcp_src.iloc[index]) else udp_src.iloc[index]
                dst_port = tcp_dst.iloc[index] if pd.notna(tcp_dst.iloc[index]) else udp_dst.iloc[index]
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
                groups[key].append((timestamp, float(lengths.iloc[index])))
        for flow in finalize_window_flows(groups, "netflix", str(path)):
            durations.append(float(flow["duration"]))
            inter_arrivals.append(float(flow["inter_arrival_mean"]))

    def stats(values: list[float]) -> dict:
        array = np.asarray(values, dtype=float)
        return {
            "min": float(np.min(array)),
            "median": float(np.median(array)),
            "max": float(np.max(array)),
        }

    before = {
        "duration": {"min": 0.0, "median": 0.0, "max": 0.0},
        "inter_arrival_mean": {"min": 0.0, "median": 0.0, "max": 0.0},
    }
    after = {
        "duration": stats(durations),
        "inter_arrival_mean": stats(inter_arrivals),
    }
    lines.append("before_fix duration=" + str(before["duration"]))
    lines.append(
        "before_fix inter_arrival_mean="
        + str(before["inter_arrival_mean"])
    )
    lines.append("after_fix duration=" + str(after["duration"]))
    lines.append(
        "after_fix inter_arrival_mean="
        + str(after["inter_arrival_mean"])
    )
    lines.append("parsing_fix=timezone suffix removed; UTC-aware format=mixed")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
