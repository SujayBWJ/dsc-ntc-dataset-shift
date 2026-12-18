"""Load labeled traffic records and fit leakage-safe feature transforms."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LabelSource = Literal["column", "parent_directory", "filename_app"]


@dataclass(frozen=True)
class TrafficDataset:
    """A bounded in-memory view of one labeled dataset."""

    name: str
    features: pd.DataFrame
    labels: pd.Series


def _column_key(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lstrip("\ufeff").lower())


def _find_column(columns: list[Any], requested: str) -> Any | None:
    requested_key = _column_key(requested)
    return next(
        (column for column in columns if _column_key(column) == requested_key),
        None,
    )


def _source_paths(path: Path) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    if path.is_dir():
        files = sorted(
            file
            for file in path.rglob("*")
            if file.suffix.lower() in {".csv", ".tsv"}
        )
    elif path.suffix.lower() in {".csv", ".tsv"}:
        files = [path]
    else:
        raise ValueError(f"Expected a CSV/TSV file or directory, got: {path}")
    if not files:
        raise ValueError(f"No CSV files found under: {path}")
    return files


def _read_csv_chunks(source: Any, chunk_size: int) -> Iterator[pd.DataFrame]:
    if hasattr(source, "read"):
        start = source.tell()
        sample = source.read(64 * 1024)
        source.seek(start)
        if isinstance(sample, bytes):
            sample = sample.decode("utf-8-sig", errors="replace")
    else:
        with Path(source).open("r", encoding="utf-8-sig", errors="replace") as stream:
            sample = stream.read(64 * 1024)
    candidate_rows = {
        candidate: list(
            csv.reader(io.StringIO(sample), delimiter=candidate)
        )[:20]
        for candidate in (",", "\t", ";", "|")
    }

    def delimiter_score(candidate: str) -> tuple[int, float]:
        counts = [
            len(row)
            for row in candidate_rows[candidate]
            if row and any(field.strip() for field in row)
        ]
        if not counts:
            return 0, 0.0
        frequencies = {count: counts.count(count) for count in set(counts)}
        consistent_count = max(frequencies.values())
        average_fields = sum(counts) / len(counts)
        return consistent_count, average_fields

    delimiter = max(candidate_rows, key=delimiter_score)
    first_row = next(
        (row for row in candidate_rows[delimiter] if row and any(field.strip() for field in row)),
        [],
    )
    header_keys = {_column_key(field) for field in first_row}
    header_present = bool(
        header_keys.intersection(
            {"time", "timestamp", "no", "protocol", "length", "info"}
        )
        or any(
            str(field).strip().startswith("ip.")
            or str(field).strip().startswith("frame.")
            or str(field).strip().startswith("tcp.")
            or str(field).strip().startswith("udp.")
            for field in first_row
        )
    )
    headerless_columns = {
        4: ["Time", "Source", "Destination", "Length"],
        5: ["Time", "Source", "Destination", "Protocol", "Length"],
        6: ["No.", "Time", "Source", "Destination", "Protocol", "Length"],
        7: ["No.", "Time", "Source", "Destination", "Protocol", "Length", "Info"],
    }
    if not header_present and len(first_row) not in headerless_columns:
        raise ValueError(
            "Could not identify a supported CSV header or headerless packet "
            f"layout ({len(first_row)} columns)."
        )

    reader = pd.read_csv(
        source,
        sep=delimiter,
        header=0 if header_present else None,
        names=None if header_present else headerless_columns[len(first_row)],
        chunksize=chunk_size,
        low_memory=False,
        encoding="utf-8-sig",
    )
    try:
        yield from reader
    finally:
        reader.close()


def _iter_csv_chunks(
    path: Path, chunk_size: int
) -> Iterator[tuple[str, Iterator[pd.DataFrame]]]:
    if path.is_dir():
        files = _source_paths(path)
        for file in files:
            relative = file.relative_to(path)
            yield relative.as_posix(), _read_csv_chunks(file, chunk_size)
        return

    if path.suffix.lower() in {".csv", ".tsv"}:
        yield (Path(path.parent.name) / path.name).as_posix(), _read_csv_chunks(
            path, chunk_size
        )
        return

    if path.suffix.lower() != ".zip":
        raise ValueError(
            f"Expected a CSV/TSV file, CSV directory, or ZIP archive: {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(f"Dataset archive does not exist: {path}")

    with zipfile.ZipFile(path) as archive:
        members = sorted(
            (
                member
                for member in archive.infolist()
                if not member.is_dir()
                and member.filename.lower().endswith(".csv")
            ),
            key=lambda member: member.filename,
        )
        if not members:
            raise ValueError(f"No CSV files found in archive: {path}")
        for member in members:
            with archive.open(member) as stream:
                chunks = _read_csv_chunks(stream, chunk_size)
                try:
                    yield member.filename, chunks
                finally:
                    chunks.close()


def _packet_features(
    frame: pd.DataFrame,
    label_column: Any | None,
    previous_time: float | None = None,
) -> tuple[pd.DataFrame, float | None]:
    result = pd.DataFrame(index=frame.index)
    label_key = _column_key(label_column) if label_column is not None else None
    columns = list(frame.columns)
    time_column = _find_column(columns, "Time") or _find_column(
        columns, "Timestamp"
    ) or _find_column(columns, "frame.time")
    protocol_column = _find_column(columns, "Protocol")

    excluded = {
        "no",
        "number",
        "frame",
        "frameno",
        "framenumber",
        "id",
        "index",
        "source",
        "destination",
        "info",
        "time",
        "timestamp",
    }

    for column in columns:
        key = _column_key(column)
        if key == label_key or key in excluded or column == protocol_column:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.notna().any():
            result[str(column).strip()] = values.astype(np.float64)

    if time_column is not None and _column_key(time_column) != label_key:
        raw_time = frame[time_column]
        numeric_time = pd.to_numeric(raw_time, errors="coerce")
        if numeric_time.notna().sum() >= max(1, int(0.8 * len(raw_time))):
            elapsed = numeric_time
        else:
            parsed_time = pd.to_datetime(raw_time, errors="coerce", utc=True, format="mixed")
            if parsed_time.notna().sum() < max(1, int(0.8 * len(raw_time))):
                timestamp_text = raw_time.astype("string").str.extract(
                    r"((?:\d{4}-\d{2}-\d{2}|[A-Za-z]{3}\s+\d{1,2},?\s+\d{4})"
                    r"\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)",
                    expand=False,
                )
                normalized_time = pd.to_datetime(
                    timestamp_text, errors="coerce", utc=True, format="mixed"
                )
                if normalized_time.notna().sum() > parsed_time.notna().sum():
                    parsed_time = normalized_time
            elapsed = (
                parsed_time - pd.Timestamp("1970-01-01", tz="UTC")
            ).dt.total_seconds()
        differences = elapsed.diff().abs()
        if len(differences) and previous_time is not None and pd.notna(elapsed.iloc[0]):
            differences.iloc[0] = abs(float(elapsed.iloc[0]) - previous_time)
        differences = differences.fillna(0.0)
        result["inter_arrival_seconds"] = differences.astype(np.float64)
        valid_times = elapsed.dropna()
        if not valid_times.empty:
            previous_time = float(valid_times.iloc[-1])

    packet_length_column = (
        _find_column(columns, "Length")
        or _find_column(columns, "frame.len")
        or _find_column(columns, "frame.cap_len")
        or _find_column(columns, "ip.len")
    )
    if packet_length_column is not None:
        packet_length = pd.to_numeric(
            frame[packet_length_column], errors="coerce"
        )
        result["packet_length"] = packet_length.astype(np.float64)

    protocol_values: pd.Series | None = None
    if protocol_column is not None and _column_key(protocol_column) != label_key:
        protocol_values = frame[protocol_column].astype("string").fillna("Unknown")
    elif _find_column(columns, "ip.proto") is not None:
        ip_protocol = pd.to_numeric(
            frame[_find_column(columns, "ip.proto")], errors="coerce"
        )
        protocol_map = {
            1.0: "ICMP",
            6.0: "TCP",
            17.0: "UDP",
            47.0: "GRE",
            50.0: "ESP",
            58.0: "IPv6_ICMP",
        }
        protocol_values = ip_protocol.map(protocol_map).fillna("Unknown").astype(str)

    if protocol_values is not None:
        result["protocol"] = protocol_values

    if result.empty or not any(pd.api.types.is_numeric_dtype(result[column]) for column in result):
        raise ValueError(
            "No numeric traffic features could be derived from columns "
            f"{columns!r}. Provide numeric traffic fields or packet timestamps."
        )
    return result, previous_time


def load_traffic_dataset(
    name: str,
    path: str | Path,
    *,
    label_source: LabelSource = "column",
    label_column: str = "label",
    label_map: Mapping[str, str] | None = None,
    max_rows_per_class: int = 100_000,
    chunk_size: int = 50_000,
) -> TrafficDataset:
    """Load CSV records from a file, directory, or ZIP without full extraction.

    For ``label_source="parent_directory"``, the label is the name of the
    directory containing each CSV file (or ZIP member). An optional label map
    converts dataset-specific labels to a common set; labels not present in the
    map are skipped.
    """
    if not name.strip():
        raise ValueError("name must be a non-empty string.")
    if label_source not in ("column", "parent_directory", "filename_app"):
        raise ValueError(
            "label_source must be 'column', 'parent_directory', or 'filename_app'."
        )
    if max_rows_per_class < 1 or chunk_size < 1:
        raise ValueError("max_rows_per_class and chunk_size must be positive.")

    dataset_path = Path(path)
    if dataset_path.suffix.lower() != ".zip" and not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")

    row_counts: defaultdict[str, int] = defaultdict(int)
    feature_parts: list[pd.DataFrame] = []
    label_parts: list[pd.Series] = []
    label_mapping = dict(label_map) if label_map is not None else None

    for source_name, chunks in _iter_csv_chunks(dataset_path, chunk_size):
        path_label = Path(source_name).parent.name
        filename_app = Path(source_name).stem.split("_", 1)[0]
        if (
            label_source == "filename_app"
            and label_mapping is not None
            and filename_app not in label_mapping
        ):
            continue
        if (
            label_source == "parent_directory"
            and label_mapping is not None
            and path_label not in label_mapping
        ):
            continue
        if (
            label_source == "parent_directory"
            and row_counts.get(label_mapping.get(path_label, path_label) if label_mapping else path_label, 0)
            >= max_rows_per_class
        ):
            continue
        if (
            label_source == "filename_app"
            and row_counts.get(
                label_mapping.get(filename_app, filename_app)
                if label_mapping
                else filename_app,
                0,
            )
            >= max_rows_per_class
        ):
            continue
        previous_time: float | None = None
        for chunk in chunks:
            normalized_to_column: dict[str, Any] = {}
            for column in chunk.columns:
                key = _column_key(column)
                if key in normalized_to_column:
                    raise ValueError(
                        f"Ambiguous duplicate CSV columns in {source_name}: {column}"
                    )
                normalized_to_column[key] = column

            actual_label_column: Any | None = None
            if label_source == "column":
                actual_label_column = normalized_to_column.get(_column_key(label_column))
                if actual_label_column is None:
                    raise ValueError(
                        f"Label column {label_column!r} is missing from {source_name}."
                    )
                raw_labels = chunk[actual_label_column].astype("string").str.strip()
            elif label_source == "parent_directory":
                if not path_label:
                    raise ValueError(
                        f"Cannot infer a label from the parent directory of {source_name}."
                    )
                raw_labels = pd.Series(path_label, index=chunk.index, dtype="string")
            else:
                if not filename_app:
                    raise ValueError(
                        f"Cannot infer an application label from {source_name}."
                    )
                raw_labels = pd.Series(
                    filename_app, index=chunk.index, dtype="string"
                )

            raw_labels = raw_labels.fillna("").astype(str)
            chunk_features, previous_time = _packet_features(
                chunk, actual_label_column, previous_time
            )
            valid = raw_labels.ne("")
            if label_mapping is not None:
                mapped = raw_labels.map(label_mapping)
                valid &= mapped.notna()
                raw_labels = mapped.fillna("").astype(str)

            selected_indices: list[Any] = []
            selected_labels: list[str] = []
            for label in pd.unique(raw_labels[valid]):
                available = max_rows_per_class - row_counts[label]
                if available <= 0:
                    continue
                indices = raw_labels.index[valid & raw_labels.eq(label)][:available]
                selected_indices.extend(indices.tolist())
                selected_labels.extend([label] * len(indices))
                row_counts[label] += len(indices)

            if not selected_indices:
                continue
            feature_parts.append(chunk_features.loc[selected_indices].reset_index(drop=True))
            label_parts.append(
                pd.Series(selected_labels, name="label", dtype="string")
            )
            if (
                label_source == "parent_directory"
                and row_counts[
                    label_mapping.get(path_label, path_label)
                    if label_mapping
                    else path_label
                ]
                >= max_rows_per_class
            ):
                break
            if (
                label_source == "filename_app"
                and row_counts[
                    label_mapping.get(filename_app, filename_app)
                    if label_mapping
                    else filename_app
                ]
                >= max_rows_per_class
            ):
                break

    if not feature_parts:
        raise ValueError(
            f"No labeled records were loaded from {dataset_path}. "
            "Check the label source and label mapping."
        )
    features = pd.concat(feature_parts, ignore_index=True, sort=False)
    labels = pd.concat(label_parts, ignore_index=True).astype(str)
    return TrafficDataset(name=name, features=features, labels=labels)


def common_feature_columns(
    datasets: list[TrafficDataset],
) -> tuple[list[str], list[str]]:
    """Return shared numeric and categorical columns in source column order."""
    if not datasets:
        raise ValueError("At least one dataset is required.")
    source = datasets[0].features
    shared = set(source.columns)
    for dataset in datasets[1:]:
        shared.intersection_update(dataset.features.columns)

    numeric = [
        column
        for column in source.columns
        if column in shared
        and all(
            pd.api.types.is_numeric_dtype(dataset.features[column])
            for dataset in datasets
        )
    ]
    categorical = [
        column
        for column in source.columns
        if column in shared
        and all(
            not pd.api.types.is_numeric_dtype(dataset.features[column])
            for dataset in datasets
        )
    ]
    if not numeric:
        raise ValueError(
            "The datasets have no shared numeric features to train on."
        )
    return numeric, categorical


def create_feature_transformer(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Build a training-only imputation, scaling, and category encoder."""
    if not numeric_features:
        raise ValueError("At least one numeric feature is required.")

    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "numeric",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_features,
        )
    ]
    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
