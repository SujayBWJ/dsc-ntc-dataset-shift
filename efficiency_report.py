"""Fair DSC/baseline parameter, FLOP, and CPU timing report."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from models.baseline_cnn import BaselineCNN
from models.lightweight_dsc import LightweightDSCCNN


ROOT = Path(__file__).resolve().parent


def count_efficiency(model: nn.Module, feature_count: int) -> dict:
    cpu_model = model.cpu().eval()
    sample = torch.zeros(1, feature_count, dtype=torch.float32)
    flops = 0
    hooks = []

    def count(layer: nn.Module, _inputs, output) -> None:
        nonlocal flops
        if isinstance(layer, nn.Conv1d):
            operations = (layer.in_channels // layer.groups) * layer.kernel_size[0] * 2
            flops += int(output.numel()) * operations
        elif isinstance(layer, nn.Linear):
            flops += int(output.numel()) * layer.in_features * 2

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for layer in cpu_model.modules():
            if isinstance(layer, (nn.Conv1d, nn.Linear)):
                hooks.append(layer.register_forward_hook(count))
        with torch.inference_mode():
            cpu_model(sample)
        for hook in hooks:
            hook.remove()
        hooks.clear()
        with torch.inference_mode():
            for _ in range(100):
                cpu_model(sample)
            start = time.perf_counter()
            for _ in range(5000):
                cpu_model(sample)
            elapsed = time.perf_counter() - start
    finally:
        for hook in hooks:
            hook.remove()
        torch.set_num_threads(previous_threads)

    return {
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        "approximate_flops_per_sample": flops,
        "cpu_ms_per_sample": elapsed * 1000.0 / 5000,
        "cpu_inference_threads": 1,
        "warmup_repetitions": 100,
        "timed_repetitions": 5000,
        "flops_method": (
            "Forward-hook estimate: Conv1d = output_elements * "
            "(in_channels/groups * kernel_width) * 2; Linear = "
            "output_elements * in_features * 2."
        ),
    }


def main() -> None:
    report = {
        "paper_reference": {
            "trainable_parameters": 30611,
            "flops": 627000,
            "reported_unit": "approximate FLOPs",
        },
        "current_environment": {
            "torch_threads": 1,
            "timing_method": "100 warmup forwards, 5000 repeated forwards",
        },
        "models": {},
    }
    for feature_count in (5, 3):
        subset = f"top_{feature_count}" if feature_count != 5 else "all_or_top_5"
        report["models"][subset] = {
            "dsc": count_efficiency(
                LightweightDSCCNN(feature_count, 2),
                feature_count,
            ),
            "baseline": count_efficiency(
                BaselineCNN(feature_count, 2),
                feature_count,
            ),
        }

    report["models"]["all"] = report["models"].pop("all_or_top_5")

    destination = ROOT / "results-final" / "efficiency"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "efficiency.json"
    with path.open("w", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
