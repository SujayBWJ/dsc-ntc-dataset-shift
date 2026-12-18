"""Honest paper-like Kaggle Unicauca top-15 ceiling check."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


DATA = Path(
    r"C:\Users\sujay\ip-network-traffic-flows-labeled-with-87-apps"
    r"\Dataset-Unicauca-Version2-87Atts.csv"
)
OUTPUT = Path(__file__).resolve().parent / "results-kaggle-top15"
CLASSES = [
    "GOOGLE", "HTTP", "HTTP_PROXY", "SSL", "HTTP_CONNECT", "YOUTUBE",
    "AMAZON", "MICROSOFT", "GMAIL", "WINDOWS_UPDATE", "SKYPE", "FACEBOOK",
    "DROPBOX", "YAHOO", "TWITTER",
]
PER_CLASS = 15_000
EXCLUDED = {
    "Flow.ID", "Source.IP", "Source.Port", "Destination.IP",
    "Destination.Port", "Timestamp", "Label", "L7Protocol", "ProtocolName",
}


def balanced_sample(path: Path) -> pd.DataFrame:
    rng = random.Random(42)
    reservoirs = {name: [] for name in CLASSES}
    seen = {name: 0 for name in CLASSES}

    for chunk in pd.read_csv(path, chunksize=250_000, low_memory=False):
        labels = chunk["ProtocolName"].astype("string").str.strip()
        for name in CLASSES:
            incoming = chunk.loc[labels.eq(name)]
            for row in incoming.itertuples(index=False, name=None):
                seen[name] += 1
                if len(reservoirs[name]) < PER_CLASS:
                    reservoirs[name].append(row)
                else:
                    position = rng.randrange(seen[name])
                    if position < PER_CLASS:
                        reservoirs[name][position] = row
        print(
            "sampled",
            {name: min(seen[name], PER_CLASS) for name in CLASSES},
        )

    columns = pd.read_csv(path, nrows=1).columns
    frame = pd.DataFrame(
        [row for name in CLASSES for row in reservoirs[name]],
        columns=columns,
    )
    counts = frame["ProtocolName"].astype("string").str.strip().value_counts()
    if any(counts.get(name, 0) != PER_CLASS for name in CLASSES):
        raise ValueError(f"Incomplete class reservoirs: {counts.to_dict()}")
    return frame


def main() -> int:
    frame = balanced_sample(DATA)
    labels = frame["ProtocolName"].astype("string").str.strip()
    features = [column for column in frame.columns if column not in EXCLUDED]
    numeric = [
        column for column in features
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    frame[numeric] = frame[numeric].replace([float("inf"), float("-inf")], pd.NA)
    frame[numeric] = frame[numeric].fillna(frame[numeric].median())
    constant = [column for column in numeric if frame[column].nunique(dropna=False) <= 1]
    numeric = [column for column in numeric if column not in constant]

    train, test = train_test_split(
        frame.index.to_numpy(),
        test_size=0.10,
        random_state=42,
        stratify=labels,
    )
    y_train = pd.Categorical(labels.iloc[train], categories=CLASSES).codes
    y_test = pd.Categorical(labels.iloc[test], categories=CLASSES).codes
    model = ExtraTreesClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=1,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(frame.iloc[train][numeric], y_train)
    predictions = model.predict(frame.iloc[test][numeric])
    accuracy = accuracy_score(y_test, predictions)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {
        "protocol": "paper-like Kaggle raw top-15: 15k/class, 90/10 test",
        "test_accuracy": float(accuracy),
        "rows": int(len(frame)),
        "features": len(numeric),
        "removed_constant_features": constant,
        "classes": CLASSES,
        "excluded_columns": sorted(EXCLUDED),
        "warning": "Not exact paper reproduction: prepared CSV/notebook and 73-feature protocol are unavailable.",
    }
    (OUTPUT / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
