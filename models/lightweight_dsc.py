"""Lightweight 1-D DSC-CNN for network traffic classification."""

from __future__ import annotations

import torch
from torch import nn


def _group_count(num_channels: int, requested_groups: int) -> int:
    if num_channels < 1:
        raise ValueError("num_channels must be positive.")
    if requested_groups < 1:
        raise ValueError("num_groups must be positive.")

    for groups in range(min(num_channels, requested_groups), 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


class DepthwiseSeparableConv1d(nn.Module):
    """Depthwise convolution, pointwise projection, GroupNorm, and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        num_groups: int = 4,
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError("in_channels and out_channels must be positive.")
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        self.depthwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=False,
        )
        self.group_norm = nn.GroupNorm(
            num_groups=_group_count(out_channels, num_groups),
            num_channels=out_channels,
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.group_norm(x)
        return self.act(x)


class InceptionBlockB1(nn.Module):
    """Concatenate 1x1 convolution and 3x3 DSC feature branches."""

    def __init__(self, in_channels: int, out_channels_per_branch: int) -> None:
        super().__init__()
        if in_channels < 1 or out_channels_per_branch < 1:
            raise ValueError("Channel counts must be positive.")

        self.branch1 = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels_per_branch,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=_group_count(out_channels_per_branch, 4),
                num_channels=out_channels_per_branch,
            ),
            nn.ReLU(inplace=True),
        )
        self.branch2 = DepthwiseSeparableConv1d(
            in_channels=in_channels,
            out_channels=out_channels_per_branch,
            kernel_size=3,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.branch1(x), self.branch2(x)), dim=1)


class InceptionBlockB2(nn.Module):
    """Concatenate parallel 3x3 and 5x5 DSC feature branches."""

    def __init__(self, in_channels: int, out_channels_per_branch: int) -> None:
        super().__init__()
        if in_channels < 1 or out_channels_per_branch < 1:
            raise ValueError("Channel counts must be positive.")

        self.branch1 = DepthwiseSeparableConv1d(
            in_channels=in_channels,
            out_channels=out_channels_per_branch,
            kernel_size=3,
        )
        self.branch2 = DepthwiseSeparableConv1d(
            in_channels=in_channels,
            out_channels=out_channels_per_branch,
            kernel_size=5,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.branch1(x), self.branch2(x)), dim=1)


class LightweightDSCCNN(nn.Module):
    """Lightweight 1-D DSC-CNN with B1/B2 stages and a pooled classifier."""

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
            nn.Conv1d(
                in_channels=1,
                out_channels=base_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=_group_count(base_channels, 4),
                num_channels=base_channels,
            ),
            nn.ReLU(inplace=True),
        )
        self.stage_b1 = InceptionBlockB1(
            in_channels=base_channels,
            out_channels_per_branch=base_channels,
        )
        self.stage_b2 = InceptionBlockB2(
            in_channels=base_channels * 2,
            out_channels_per_branch=base_channels * 2,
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
        x = self.stage_b1(x)
        x = self.stage_b2(x)
        x = self.gap(x).squeeze(-1)
        x = self.dropout(x)
        return self.classifier(x)
