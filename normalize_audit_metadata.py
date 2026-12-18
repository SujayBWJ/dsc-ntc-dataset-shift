"""Normalize audited unique file/session counts from phase 0."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PATH = ROOT / "results-final" / "phase1" / "audit.json"


def main() -> None:
    with PATH.open("r", encoding="utf-8") as source:
        data = json.load(source)

    source_counts = {
        "Unicauca": {"netflix": 1, "youtube": 1},
        "UTMobileNet2021": {"netflix": 298, "youtube": 258},
        "5G-Traffic": {"netflix": 1, "youtube": 6},
    }
    for source_name, targets in data["pairs"].items():
        if isinstance(targets, dict):
            if "sampled_counts" in targets:
                targets.pop("sampled_counts", None)
            for target_name, pair in targets.items():
                if not isinstance(pair, dict):
                    continue
                pair["unique_source_files_sessions_per_class"] = dict(
                    source_counts[source_name]
                )
                for seed in pair.get("seeds", []):
                    seed["unique_source_files_sessions_per_class"] = dict(
                        source_counts[source_name]
                    )
    for source_name, counts in source_counts.items():
        if source_name in data["pairs"]:
            data["pairs"][source_name]["source_unique_files_sessions"] = dict(
                counts
            )

    with PATH.open("w", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
