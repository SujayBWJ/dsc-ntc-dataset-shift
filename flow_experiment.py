"""Flow-level cross-dataset experiment across Unicauca, UTMobile, and 5G."""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as np_pd
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN


ROOT = Path(__file__).resolve().parent
DATASETS = ROOT.parent / "Dataset"
SEED = 42
MAX_FLOWS_PER_CLASS = 5000

CANONICAL_NUMERIC = [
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
]


def reservoir_rows(frame: pd.DataFrame, label: str, reservoir: dict[str, list[pd.DataFrame]], seed: int, limit: int) -> None:
    if len(reservoir[label]) == 0:
        reservoir[label].append(frame)
        return
    rng = np.random.default_rng(seed)
    current = pd.concat(reservoir[label], ignore_index=True)
    combined = pd.concat([current, frame], ignore_index=True)
    if len(combined) > limit:
        positions = rng.choice(len(combined), size=limit, replace=False)
        reservoir[label] = [combined.iloc[sorted(positions)].copy()]
    else:
        reservoir[label] = [combined]


def load_unicauca_flows() -> tuple[pd.DataFrame, pd.Series, dict]:
    archive = DATASETS / "Unicauca dataset.zip"
    reservoir: dict[str, list[pd.DataFrame]] = {"netflix": [], "youtube": []}
    per_file: dict[str, int] = {str(archive): 0}
    with zipfile.ZipFile(archive) as z:
        member = next(i for i in z.infolist() if i.filename.lower().endswith(".csv"))
        with z.open(member) as stream:
            for chunk in pd.read_csv(stream, chunksize=50_000, low_memory=False):
                chunk["web_service"] = chunk["web_service"].astype("string").str.strip()
                for label in reservoir:
                    source_label = "youtube" if label == "youtube" else "netflix"
                    labels = chunk["web_service"].astype("string").str.strip()
                    matched = chunk[
                        labels.str.lower().eq(source_label)
                    ].copy()
                    if matched.empty:
                        continue
                    per_file[str(archive)] += len(matched)
                    sampled = matched
                    if len(matched) > 1000:
                        sampled = matched.iloc[
                            np.random.default_rng(SEED).choice(
                                len(matched),
                                size=min(1000, len(matched)),
                                replace=False,
                            )
                        ]
                    numeric = pd.DataFrame(
                        {
                            "duration": pd.to_numeric(sampled["flowDuration"], errors="coerce"),
                            "packet_count": pd.to_numeric(sampled["pktTotalCount"], errors="coerce"),
                            "byte_count": pd.to_numeric(sampled["octetTotalCount"], errors="coerce"),
                            "forward_packet_count": pd.to_numeric(sampled["f_pktTotalCount"], errors="coerce"),
                            "reverse_packet_count": pd.to_numeric(sampled["b_pktTotalCount"], errors="coerce"),
                            "forward_byte_count": pd.to_numeric(sampled["f_octetTotalCount"], errors="coerce"),
                            "reverse_byte_count": pd.to_numeric(sampled["b_octetTotalCount"], errors="coerce"),
                            "packet_length_mean": pd.to_numeric(sampled["avg_ps"], errors="coerce"),
                            "packet_length_std": pd.to_numeric(sampled["std_dev_ps"], errors="coerce"),
                            "packet_length_min": pd.to_numeric(sampled["min_ps"], errors="coerce"),
                            "packet_length_max": pd.to_numeric(sampled["max_ps"], errors="coerce"),
                            "inter_arrival_mean": pd.to_numeric(sampled["avg_piat"], errors="coerce"),
                            "inter_arrival_std": pd.to_numeric(sampled["std_dev_piat"], errors="coerce"),
                            "inter_arrival_min": pd.to_numeric(sampled["min_piat"], errors="coerce"),
                            "inter_arrival_max": pd.to_numeric(sampled["max_piat"], errors="coerce"),
                            "protocol": pd.to_numeric(sampled["proto"], errors="coerce").fillna(-1).astype(str),
                        }
                    )
                    reservoir_rows(numeric, label, reservoir, SEED, MAX_FLOWS_PER_CLASS)

    frames = []
    labels = []
    for label, pieces in reservoir.items():
        if not pieces:
            continue
        frame = pieces[0].iloc[:MAX_FLOWS_PER_CLASS].copy()
        frames.append(frame)
        labels.extend([label] * len(frame))
    return pd.concat(frames, ignore_index=True), pd.Series(labels, name="label"), {"unicauca": per_file}


def parse_ut_flows() -> tuple[pd.DataFrame, pd.Series, dict]:
    archive = DATASETS / "UTMobileNet2021.zip"
    flows: dict[str, list[dict]] = defaultdict(list)
    per_file: dict[str, int] = {}
    rng = random.Random(SEED)
    with zipfile.ZipFile(archive) as z:
        members = [
            i for i in z.infolist()
            if i.filename.lower().endswith(".csv")
            and ("/netflix_" in i.filename.lower() or "/youtube_" in i.filename.lower())
        ]
        rng.shuffle(members)
        for member in members:
            label = "netflix" if "/netflix_" in member.filename.lower() else "youtube"
            if sum(per_file.get(f"{label}:{member.filename}", 0) for _ in [0]) >= MAX_FLOWS_PER_CLASS:
                continue
            if sum(len(values) for key, values in flows.items() if key == label) >= MAX_FLOWS_PER_CLASS:
                continue
            with z.open(member) as stream:
                try:
                    chunk = pd.read_csv(stream, nrows=5000, low_memory=False)
                except Exception:
                    continue
            if "frame.time" not in chunk or "frame.len" not in chunk:
                continue
            time_values = pd.to_datetime(chunk["frame.time"], errors="coerce", utc=True, format="mixed")
            packet_lengths = pd.to_numeric(chunk["frame.len"], errors="coerce")
            src = chunk.get("ip.src", pd.Series("unknown", index=chunk.index)).astype(str)
            dst = chunk.get("ip.dst", pd.Series("unknown", index=chunk.index)).astype(str)
            protocol = pd.to_numeric(chunk.get("ip.proto", pd.Series(-1, index=chunk.index)), errors="coerce").fillna(-1)
            src_port = pd.to_numeric(chunk.get("tcp.srcport", pd.Series(np.nan, index=chunk.index)), errors="coerce")
            dst_port = pd.to_numeric(chunk.get("tcp.dstport", pd.Series(np.nan, index=chunk.index)), errors="coerce")
            grouped = {}
            for index in range(len(chunk)):
                key = (str(src.iloc[index]), str(dst.iloc[index]), str(src_port.iloc[index]), str(dst_port.iloc[index]), str(protocol.iloc[index]))
                grouped.setdefault(key, []).append((time_values.iloc[index], packet_lengths.iloc[index]))
            for key, packets in grouped.items():
                packets.sort(key=lambda item: item[0] if pd.notna(item[0]) else pd.Timestamp.min.tz_localize("UTC"))
                lengths = np.asarray([value for _, value in packets if pd.notna(value)], dtype=float)
                times = pd.Series([time for time, _ in packets]).dropna()
                if len(lengths) == 0:
                    continue
                elapsed = times.diff().dt.total_seconds().dropna().to_numpy()
                duration = (times.iloc[-1] - times.iloc[0]).total_seconds() if len(times) >= 2 else 0.0
                forward = pd.Series([row for row in packets if pd.notna(row[1])])
                feature = {
                    "duration": duration,
                    "packet_count": len(lengths),
                    "byte_count": float(lengths.sum()),
                    "forward_packet_count": len(lengths),
                    "reverse_packet_count": 0,
                    "forward_byte_count": float(lengths.sum()),
                    "reverse_byte_count": 0.0,
                    "packet_length_mean": float(np.mean(lengths)),
                    "packet_length_std": float(np.std(lengths)),
                    "packet_length_min": float(np.min(lengths)),
                    "packet_length_max": float(np.max(lengths)),
                    "inter_arrival_mean": float(np.mean(elapsed)) if len(elapsed) else 0.0,
                    "inter_arrival_std": float(np.std(elapsed)) if len(elapsed) else 0.0,
                    "inter_arrival_min": float(np.min(elapsed)) if len(elapsed) else 0.0,
                    "inter_arrival_max": float(np.max(elapsed)) if len(elapsed) else 0.0,
                    "protocol": str(key[-1]),
                }
                if sum(len(values) for key_name, values in flows.items() if key_name == label) < MAX_FLOWS_PER_CLASS:
                    flows[label].append(feature)
            per_file[member.filename] = len(chunk)
            if all(sum(len(values) for key_name, values in flows.items() if key_name == label) >= MAX_FLOWS_PER_CLASS for label in ("netflix", "youtube")):
                break

    frames = []
    labels = []
    for label, values in flows.items():
        frame = pd.DataFrame(values[:MAX_FLOWS_PER_CLASS])
        frames.append(frame)
        labels.extend([label] * len(frame))
    return pd.concat(frames, ignore_index=True), pd.Series(labels, name="label"), per_file


def parse_5g_flows() -> tuple[pd.DataFrame, pd.Series, dict]:
    archive = DATASETS / "5G_Traffic_Datasets.zip"
    flows: dict[str, list[dict]] = defaultdict(list)
    per_file: dict[str, int] = {}
    rng = random.Random(SEED)
    with zipfile.ZipFile(archive) as z:
        members = []
        for i in z.infolist():
            if not i.filename.lower().endswith(".csv"):
                continue
            parent = Path(i.filename).parent.name
            if parent.lower() in {"youtube", "youtube_live", "netflix"}:
                members.append(i)
        rng.shuffle(members)
        for member in members:
            parent = Path(member.filename).parent.name
            label = "youtube" if parent.lower().startswith("youtube") else "netflix"
            if sum(len(values) for key, values in flows.items() if key == label) >= MAX_FLOWS_PER_CLASS:
                continue
            with z.open(member) as stream:
                try:
                    chunk = pd.read_csv(stream, nrows=5000, low_memory=False)
                except Exception:
                    continue
            time_col = "Time" if "Time" in chunk else None
            if time_col is None or "Length" not in chunk:
                continue
            times = pd.to_datetime(chunk[time_col], errors="coerce", utc=True, format="mixed")
            lengths = pd.to_numeric(chunk["Length"], errors="coerce")
            src = chunk.get("Source", pd.Series("unknown", index=chunk.index)).astype(str)
            dst = chunk.get("Destination", pd.Series("unknown", index=chunk.index)).astype(str)
            protocol = chunk.get("Protocol", pd.Series("Unknown", index=chunk.index)).astype(str)
            groups = {}
            for index in range(len(chunk)):
                key = (str(src.iloc[index]), str(dst.iloc[index]), str(protocol.iloc[index]))
                groups.setdefault(key, []).append((times.iloc[index], lengths.iloc[index]))
            for key, packets in groups.items():
                packets.sort(key=lambda item: item[0] if pd.notna(item[0]) else pd.Timestamp.min.tz_localize("UTC"))
                vals = np.asarray([value for _, value in packets if pd.notna(value)], dtype=float)
                valid_times = pd.Series([value for value, _ in packets]).dropna()
                if len(vals) == 0:
                    continue
                elapsed = valid_times.diff().dt.total_seconds().dropna().to_numpy()
                duration = (valid_times.iloc[-1] - valid_times.iloc[0]).total_seconds() if len(valid_times) >= 2 else 0.0
                if sum(len(values) for k, values in flows.items() if k == label) < MAX_FLOWS_PER_CLASS:
                    flows[label].append(
                        {
                            "duration": duration,
                            "packet_count": len(vals),
                            "byte_count": float(vals.sum()),
                            "forward_packet_count": len(vals),
                            "reverse_packet_count": 0,
                            "forward_byte_count": float(vals.sum()),
                            "reverse_byte_count": 0.0,
                            "packet_length_mean": float(np.mean(vals)),
                            "packet_length_std": float(np.std(vals)),
                            "packet_length_min": float(np.min(vals)),
                            "packet_length_max": float(np.max(vals)),
                            "inter_arrival_mean": float(np.mean(elapsed)) if len(elapsed) else 0.0,
                            "inter_arrival_std": float(np.std(elapsed)) if len(elapsed) else 0.0,
                            "inter_arrival_min": float(np.min(elapsed)) if len(elapsed) else 0.0,
                            "inter_arrival_max": float(np.max(elapsed)) if len(elapsed) else 0.0,
                            "protocol": str(key[-1]),
                        }
                    )
            per_file[member.filename] = len(chunk)
            if all(sum(len(values) for k, values in flows.items() if k == name) >= MAX_FLOWS_PER_CLASS for name in ("netflix", "youtube")):
                break

    frames = []
    labels = []
    for label, values in flows.items():
        frame = pd.DataFrame(values[:MAX_FLOWS_PER_CLASS])
        frames.append(frame)
        labels.extend([label] * len(frame))
    return pd.concat(frames, ignore_index=True), pd.Series(labels, name="label"), per_file


def train_and_evaluate(source_features: pd.DataFrame, source_labels: pd.Series, target_features: pd.DataFrame, target_labels: pd.Series, seed: int) -> tuple[dict, dict]:
    indices = np.arange(len(source_labels))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=seed, stratify=source_labels)
    numeric = [name for name in CANONICAL_NUMERIC if name in source_features]
    transformer = ColumnTransformer(
        [("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    train_x = np.ascontiguousarray(
        transformer.fit_transform(source_features.iloc[train_idx]),
        dtype=np.float32,
    )
    source_test_x = np.ascontiguousarray(
        transformer.transform(source_features.iloc[test_idx]),
        dtype=np.float32,
    )
    target_x = np.ascontiguousarray(
        transformer.transform(target_features),
        dtype=np.float32,
    )
    test_y = source_labels.iloc[test_idx].map({"netflix": 0, "youtube": 1}).to_numpy(dtype=np.int64)
    target_y = target_labels.map({"netflix": 0, "youtube": 1}).to_numpy(dtype=np.int64)
    train_y = source_labels.iloc[train_idx].map({"netflix": 0, "youtube": 1}).to_numpy(dtype=np.int64)
    output = {}
    for name, model in (
        ("dsc", LightweightDSCCNN(train_x.shape[1], 2)),
        ("baseline", BaselineCNN(train_x.shape[1], 2)),
    ):
        dataset = TensorDataset(torch.from_numpy(train_x.astype(np.float32)), torch.from_numpy(train_y))
        loader = DataLoader(dataset, batch_size=128, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = torch.nn.CrossEntropyLoss()
        model.train()
        best_loss = float("inf")
        patience = 3
        stalled = 0
        for _ in range(20):
            epoch_loss = 0.0
            for batch_x, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
            if epoch_loss < best_loss - 1e-4:
                best_loss = epoch_loss
                stalled = 0
            else:
                stalled += 1
                if stalled >= patience:
                    break
        model.eval()
        def predict(features: np.ndarray) -> np.ndarray:
            with torch.inference_mode():
                logits = model(torch.from_numpy(features.astype(np.float32)))
                return logits.argmax(dim=1).cpu().numpy()
        source_pred = predict(source_test_x)
        target_pred = predict(target_x)
        output[name] = {
            "within_accuracy": float(accuracy_score(test_y, source_pred)),
            "cross_accuracy": float(accuracy_score(target_y, target_pred)),
            "target_fraction_predicted_netflix": float(np.mean(target_pred == 0)),
            "train_samples": len(train_idx),
            "source_test_samples": len(test_idx),
            "target_samples": len(target_y),
        }
    return output, {"feature_names": numeric}


def main() -> None:
    unicauca_x, unicauca_y, unicauca_files = load_unicauca_flows()
    ut_x, ut_y, ut_files = parse_ut_flows()
    fiveg_x, fiveg_y, fiveg_files = parse_5g_flows()
    datasets = {
        "Unicauca": (unicauca_x, unicauca_y),
        "UTMobileNet2021": (ut_x, ut_y),
        "5G-Traffic": (fiveg_x, fiveg_y),
    }
    results = {}
    for source_name, (source_x, source_y) in datasets.items():
        results[source_name] = {}
        for target_name, (target_x, target_y) in datasets.items():
            results[source_name][target_name], _ = train_and_evaluate(
                source_x,
                source_y,
                target_x,
                target_y,
                SEED,
            )
    destination = ROOT / "results-final" / "flow_experiment"
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": SEED,
        "sampling": {
            "max_flows_per_class": MAX_FLOWS_PER_CLASS,
            "random_across_files": True,
            "source_file_counts": {
                "Unicauca": unicauca_files,
                "UTMobileNet2021": ut_files,
                "5G-Traffic": fiveg_files,
            },
        },
        "canonical_features": CANONICAL_NUMERIC,
        "results": results,
    }
    path = destination / "flow_cross_dataset.json"
    with path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
