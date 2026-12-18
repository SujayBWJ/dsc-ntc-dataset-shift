"""Conventional 1-D CNN baseline for network traffic classification."""

from __future__ import annotations

import torch
from torch import nn


def _group_count(channels: int, requested: int = 4) -> int:
    for groups in range(min(channels, requested), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class BaselineCNN(nn.Module):
    """Fair standard-convolution baseline with DSC-CNN-equivalent stages."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        base_channels: int = 32,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        if in_features < 1:
            raise ValueError("in_features must be positive.")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2.")
        if base_channels < 1:
            raise ValueError("base_channels must be positive.")
        if not 0.0 <= dropout_rate <= 1.0:
            raise ValueError("dropout_rate must be between 0 and 1.")

        self.in_features = in_features
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(base_channels), base_channels),
            nn.ReLU(inplace=True),
        )
        self.stage_b1 = nn.ModuleDict(
            {
                "branch1": nn.Sequential(
                    nn.Conv1d(
                        base_channels,
                        base_channels,
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.GroupNorm(_group_count(base_channels), base_channels),
                    nn.ReLU(inplace=True),
                ),
                "branch2": nn.Sequential(
                    nn.Conv1d(
                        base_channels,
                        base_channels,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(_group_count(base_channels), base_channels),
                    nn.ReLU(inplace=True),
                ),
            }
        )
        self.stage_b2 = nn.ModuleDict(
            {
                "branch1": nn.Sequential(
                    nn.Conv1d(
                        base_channels * 2,
                        base_channels * 2,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.GroupNorm(_group_count(base_channels * 2), base_channels * 2),
                    nn.ReLU(inplace=True),
                ),
                "branch2": nn.Sequential(
                    nn.Conv1d(
                        base_channels * 2,
                        base_channels * 2,
                        kernel_size=5,
                        padding=2,
                        bias=False,
                    ),
                    nn.GroupNorm(_group_count(base_channels * 2), base_channels * 2),
                    nn.ReLU(inplace=True),
                ),
            }
        )
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(base_channels * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(
                "Input must have shape (batch, features) or "
                "(batch, 1, features)."
            )
        if x.shape[1] != 1:
            raise ValueError("The input channel dimension must be 1.")
        if x.shape[2] != self.in_features:
            raise ValueError(
                f"Expected {self.in_features} input features, got {x.shape[2]}."
            )

        x = self.stem(x)
        x = torch.cat(
            (
                self.stage_b1["branch1"](x),
                self.stage_b1["branch2"](x),
            ),
            dim=1,
        )
        x = torch.cat(
            (
                self.stage_b2["branch1"](x),
                self.stage_b2["branch2"](x),
            ),
            dim=1,
        )
        x = self.gap(x).squeeze(-1)
        return self.classifier(self.dropout(x))
