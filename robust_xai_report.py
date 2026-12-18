"""Large-sample SHAP/LIME consistency report."""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import lime
from lime.lime_tabular import LimeTabularExplainer
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from models.lightweight_dsc import LightweightDSCCNN
from train_and_eval import _encode_labels
from utils.preprocess import common_feature_columns, load_traffic_dataset
from xai.lime_shap_eval import ModelWrapperForXAI, _normalize_shap_values


ROOT = Path(__file__).resolve().parent
DATASETS = ROOT.parent / "Dataset"
SEED = 42


def rankings_and_metrics(
    source_importance: dict[str, float],
    target_importance: dict[str, float],
) -> dict:
    names = list(source_importance)
    source_rank = [
        name for name in sorted(names, key=lambda item: (-source_importance[item], item))
    ]
    target_rank = [
        name for name in sorted(names, key=lambda item: (-target_importance[item], item))
    ]
    source_positions = {name: index for index, name in enumerate(source_rank)}
    target_positions = {name: index for index, name in enumerate(target_rank)}
    source_positions_values = [source_positions[name] for name in names]
    target_positions_values = [target_positions[name] for name in names]
    spearman = float(
        spearmanr(source_positions_values, target_positions_values).statistic
        if len(names) >= 2
        else 1.0
    )
    top_k = {}
    rng = random.Random(SEED)
    random_jaccards = []
    for k in range(1, len(names)):
        source_top = set(source_rank[:k])
        target_top = set(target_rank[:k])
        jaccard = len(source_top & target_top) / len(source_top | target_top)
        random_jaccard_values = []
        for _ in range(1000):
            random_source = source_rank[:]
            random_target = target_rank[:]
            rng.shuffle(random_source)
            rng.shuffle(random_target)
            left = set(random_source[:k])
            right = set(random_target[:k])
            random_jaccard_values.append(len(left & right) / len(left | right))
        top_k[f"k_{k}"] = {
            "jaccard": float(jaccard),
            "random_jaccard_mean": float(np.mean(random_jaccard_values)),
            "spearman_rank_correlation": spearman,
            "source_top_k": source_rank[:k],
            "target_top_k": target_rank[:k],
        }
    return {
        "spearman": spearman,
        "top_k": top_k,
    }


def lime_ranking(
    model: torch.nn.Module,
    train_x: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, float], dict]:
    wrapper = ModelWrapperForXAI(model, batch_size=1024)
    with torch.inference_mode():
        predictions = wrapper.predict_proba(test_x).argmax(axis=1)
    wrapper.restore_training_state()
    correct = np.flatnonzero(predictions == test_y)
    incorrect = np.flatnonzero(predictions != test_y)
    selected_correct = correct[:50].tolist()
    selected_incorrect = incorrect[:50].tolist()
    selected = selected_correct + selected_incorrect
    explainer = LimeTabularExplainer(
        training_data=train_x,
        feature_names=feature_names,
        class_names=["netflix", "youtube"],
        mode="classification",
        random_state=SEED,
    )
    weight_sum = {name: 0.0 for name in feature_names}
    counts = {name: 0 for name in feature_names}
    for index in selected:
        explanation = explainer.explain_instance(
            test_x[index],
            wrapper.predict_proba,
            num_features=len(feature_names),
            labels=(0, 1),
        )
        for feature_label, weight in explanation.as_list(label=int(predictions[index])):
            name = next(
                (
                    candidate
                    for candidate in feature_names
                    if feature_label.startswith(candidate)
                ),
                None,
            )
            if name is not None:
                weight_sum[name] += abs(float(weight))
                counts[name] += 1
    importance = {
        name: weight_sum[name] / max(1, counts[name])
        for name in feature_names
    }
    return importance, {
        "correct_selected": len(selected_correct),
        "incorrect_selected": len(selected_incorrect),
        "aggregate_method": "mean absolute local LIME weight",
    }


def main() -> None:
    source = load_traffic_dataset(
        "UTMobileNet2021",
        DATASETS / "UTMobileNet2021.zip",
        label_source="filename_app",
        label_map={"youtube": "youtube", "netflix": "netflix"},
        max_rows_per_class=1000,
        chunk_size=5000,
    )
    target = load_traffic_dataset(
        "5G-Traffic",
        DATASETS / "5G_Traffic_Datasets.zip",
        label_source="parent_directory",
        label_map={
            "YouTube": "youtube",
            "YouTube_Live": "youtube",
            "Netflix": "netflix",
        },
        max_rows_per_class=1000,
        chunk_size=5000,
    )
    numeric, categorical = common_feature_columns([source, target])
    columns = numeric + categorical
    indices = np.arange(len(source.labels))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=SEED,
        stratify=source.labels,
    )
    transformer = joblib.load(
        ROOT / "results-real-xai" / "feature_transformer.joblib"
    ) if (ROOT / "results-real-xai" / "feature_transformer.joblib").is_file() else None
    if transformer is None:
        from utils.preprocess import create_feature_transformer
        transformer = create_feature_transformer(numeric, categorical)
        train_x = transformer.fit_transform(source.features.loc[:, columns].iloc[train_idx])
        source_test_x = transformer.transform(source.features.loc[:, columns].iloc[test_idx])
    else:
        train_x = transformer.transform(source.features.loc[:, columns].iloc[train_idx])
        source_test_x = transformer.transform(source.features.loc[:, columns].iloc[test_idx])
    target_x = transformer.transform(target.features.loc[:, columns])
    names = [str(name) for name in transformer.get_feature_names_out()]
    class_names = ["netflix", "youtube"]
    train_y = _encode_labels(source.labels.iloc[train_idx], class_names)
    source_test_y = _encode_labels(source.labels.iloc[test_idx], class_names)
    target_y = _encode_labels(target.labels, class_names)

    checkpoint = torch.load(
        ROOT / "results-real-xai" / "dsc_model.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = LightweightDSCCNN(train_x.shape[1], len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    shap_results = {}
    lime_results = {}
    lime_aggregate = {}
    for domain_name, test_x, test_y in (
        ("UTMobileNet2021", source_test_x, source_test_y),
        ("5G-Traffic", target_x[:500], target_y[:500]),
    ):
        wrapper = ModelWrapperForXAI(model, batch_size=1024)
        background = shap.kmeans(train_x, min(25, len(train_x)))
        explainer = shap.KernelExplainer(wrapper.predict_proba, background)
        values = explainer.shap_values(test_x[:500], nsamples=100)
        wrapper.restore_training_state()
        importance = _normalize_shap_values(
            values,
            sample_count=min(500, len(test_x)),
            feature_count=len(names),
        )
        shap_results[domain_name] = {
            name: float(score)
            for name, score in zip(names, importance, strict=True)
        }
        lime_importance, lime_meta = lime_ranking(
            model,
            train_x,
            test_x,
            test_y,
            names,
        )
        lime_results[domain_name] = lime_importance
        lime_aggregate[domain_name] = lime_meta

    report = {
        "seed": SEED,
        "shap_sample_count_per_domain": 500,
        "lime_samples_per_domain": {
            "correct": 50,
            "incorrect": 50,
            "aggregate": lime_aggregate,
        },
        "shap": shap_results,
        "lime": lime_results,
        "consistency": {
            "SHAP": {},
            "LIME": {},
            "SHAP_vs_LIME": {},
        },
    }
    report["consistency"]["SHAP"] = rankings_and_metrics(
        shap_results["UTMobileNet2021"],
        shap_results["5G-Traffic"],
    )
    report["consistency"]["LIME"] = rankings_and_metrics(
        lime_results["UTMobileNet2021"],
        lime_results["5G-Traffic"],
    )
    for domain in ("UTMobileNet2021", "5G-Traffic"):
        report["consistency"]["SHAP_vs_LIME"][domain] = rankings_and_metrics(
            shap_results[domain],
            lime_results[domain],
        )

    destination = ROOT / "results-final" / "explanation_consistency"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "robust_xai.json"
    with path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
