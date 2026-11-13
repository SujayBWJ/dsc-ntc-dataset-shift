"""Top-k feature-overlap metrics for comparing dataset explanations."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


def _validate_importance(
    importance: Mapping[str, float], argument_name: str
) -> list[tuple[str, float]]:
    if not isinstance(importance, Mapping) or not importance:
        raise ValueError(f"{argument_name} must be a non-empty feature mapping.")

    validated: list[tuple[str, float]] = []
    for feature, score in importance.items():
        if not isinstance(feature, str) or not feature:
            raise ValueError(f"{argument_name} feature names must be non-empty strings.")
        try:
            numeric_score = float(score)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{argument_name} scores must be finite numbers."
            ) from error
        if not math.isfinite(numeric_score):
            raise ValueError(f"{argument_name} scores must be finite numbers.")
        validated.append((feature, numeric_score))
    return validated


def compute_top_k_overlap(
    shap_dict_src: Mapping[str, float],
    shap_dict_tgt: Mapping[str, float],
    k_list: Iterable[int] = (5, 10, 20),
) -> dict[str, dict[str, Any]]:
    """Compute overlap percentages and ranked features for requested k values."""
    source = _validate_importance(shap_dict_src, "shap_dict_src")
    target = _validate_importance(shap_dict_tgt, "shap_dict_tgt")
    ranked_src = sorted(source, key=lambda item: (-item[1], item[0]))
    ranked_tgt = sorted(target, key=lambda item: (-item[1], item[0]))
    ranked_src_features = [feature for feature, _ in ranked_src]
    ranked_tgt_features = [feature for feature, _ in ranked_tgt]

    results: dict[str, dict[str, Any]] = {}
    seen_k: set[int] = set()
    for k in k_list:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("Each k value must be a positive integer.")
        if k in seen_k:
            raise ValueError(f"Duplicate k value: {k}.")
        seen_k.add(k)

        source_top_k = ranked_src_features[:k]
        target_top_k = ranked_tgt_features[:k]
        target_features = set(target_top_k)
        shared_features = [
            feature for feature in source_top_k if feature in target_features
        ]
        results[f"Top_{k}"] = {
            "overlap_percentage": (len(shared_features) / k) * 100.0,
            "shared_features": shared_features,
            "source_top_k": source_top_k,
            "target_top_k": target_top_k,
        }
    return results


def export_consistency_report(
    overlap_data: Mapping[str, Any],
    output_path: str | Path = "data/processed/feature_overlap_results.json",
) -> Path:
    """Write overlap results as formatted JSON and return the destination path."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as report:
        json.dump(overlap_data, report, indent=4, allow_nan=False)
        report.write("\n")
    return destination
