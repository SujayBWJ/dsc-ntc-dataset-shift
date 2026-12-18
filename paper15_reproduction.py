"""Attempt the paper's 15-class Unicauca protocol using the published DSC code."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from paper_lcnn import Separable_Inception_network


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Dataset" / "Unicauca dataset" / (
    "Unicauca-dataset-April-June-2019-Network-flows.csv"
)
OUTPUT = ROOT / "results-paper-reproduction"
CLASSES = [
    "Google", "DNS", "TLS", "Unknown", "Microsoft", "HTTP", "Facebook",
    "Amazon", "GoogleServices", "BitTorrent", "YouTube", "Messenger",
    "HTTP_Proxy", "Office365", "NetBIOS",
]
PER_CLASS = 15_000
EXCLUDED = {
    "flow_key", "src_ip_numeric", "src_ip", "src_port", "dst_ip", "dst_port",
    "flowStart", "flowEnd", "web_service", "category",
}


def reservoir_sample(path: Path) -> pd.DataFrame:
    rng = random.Random(42)
    retained: dict[str, list] = {name: [] for name in CLASSES}
    seen = {name: 0 for name in CLASSES}
    for chunk in pd.read_csv(path, chunksize=100_000, low_memory=False):
        labels = chunk["web_service"].astype("string").str.strip()
        for label in CLASSES:
            incoming = chunk.loc[labels.eq(label)]
            for row in incoming.itertuples(index=False, name="pandas_row"):
                seen[label] += 1
                if len(retained[label]) < PER_CLASS:
                    retained[label].append(row)
                else:
                    position = rng.randrange(seen[label])
                    if position < PER_CLASS:
                        retained[label][position] = row
    frame = pd.DataFrame([row for label in CLASSES for row in retained[label]])
    frame.columns = pd.read_csv(path, nrows=1).columns
    frame["web_service"] = pd.Categorical(
        frame["web_service"], categories=CLASSES, ordered=True
    ).astype("string")
    if any(len(retained[name]) != PER_CLASS for name in CLASSES):
        raise ValueError("Not enough rows in one of the paper's 15 selected classes.")
    return frame


def main() -> int:
    torch.manual_seed(42)
    np.random.seed(42)
    frame = reservoir_sample(DATA)
    feature_columns = [
        column for column in frame.columns
        if column not in EXCLUDED
        and not column.lower().startswith(("f_flowstart", "b_flowstart", "f_flowend", "b_flowend"))
    ]
    numeric = [
        column for column in feature_columns
        if pd.to_numeric(frame[column], errors="coerce").notna().all()
    ]
    categorical = [column for column in feature_columns if column not in numeric]
    transformers = [(
        "numeric",
        Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
        numeric,
    )]
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    all_indices = np.arange(len(frame))
    train_val, test = train_test_split(
        all_indices, test_size=0.10, random_state=42,
        stratify=frame["web_service"].astype("string"),
    )
    transformer = ColumnTransformer(transformers, remainder="drop")
    train_val_x = transformer.fit_transform(frame.iloc[train_val][feature_columns])
    test_x = transformer.transform(frame.iloc[test][feature_columns])
    train_val_y = pd.Categorical(
        frame.iloc[train_val]["web_service"], categories=CLASSES
    ).codes
    test_y = pd.Categorical(
        frame.iloc[test]["web_service"], categories=CLASSES
    ).codes
    train_rel, val_rel = train_test_split(
        np.arange(len(train_val)), test_size=0.10, random_state=42,
        stratify=train_val_y,
    )
    train_x = train_val_x[train_rel]
    val_x = train_val_x[val_rel]
    train_y = train_val_y[train_rel]
    val_y = train_val_y[val_rel]

    def loaders() -> tuple[DataLoader, DataLoader, DataLoader]:
        return (
            DataLoader(TensorDataset(torch.from_numpy(train_x.astype(np.float32).reshape(-1, 1, train_x.shape[1])), torch.from_numpy(train_y.astype(np.int64))), batch_size=128, shuffle=True),
            DataLoader(TensorDataset(torch.from_numpy(val_x.astype(np.float32).reshape(-1, 1, val_x.shape[1])), torch.from_numpy(val_y.astype(np.int64))), batch_size=128),
            DataLoader(TensorDataset(torch.from_numpy(test_x.astype(np.float32).reshape(-1, 1, test_x.shape[1])), torch.from_numpy(test_y.astype(np.int64))), batch_size=128),
        )

    train_loader, val_loader, test_loader = loaders()
    model = Separable_Inception_network(len(CLASSES), pool_size=2, width_mult=0.75)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, 28):
        model.train()
        correct = total = 0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
        model.eval()
        val_correct = val_total = 0
        with torch.inference_mode():
            for features, labels in val_loader:
                val_correct += (model(features).argmax(1) == labels).sum().item()
                val_total += len(labels)
        print(f"Epoch {epoch}/27 train={correct/total:.4%} val={val_correct/val_total:.4%}")

    predictions = []
    truths = []
    model.eval()
    with torch.inference_mode():
        for features, labels in test_loader:
            predictions.extend(model(features).argmax(1).tolist())
            truths.extend(labels.tolist())
    accuracy = accuracy_score(truths, predictions)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": "paper-style 15-class Unicauca: 15k/class, 90/10 test, 90/10 train/validation",
        "test_accuracy": accuracy,
        "features": int(train_x.shape[1]),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "classes": CLASSES,
    }
    (OUTPUT / "paper15_result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
