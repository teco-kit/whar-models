"""LightHARNet, adapted from the MIT-licensed PLOS ONE code supplement.

See the accompanying LICENSE and https://doi.org/10.1371/journal.pone.0358047.s002.
"""

from __future__ import annotations

import torch
from torch import nn

from whar_models._shared.architecture import ArchitectureSpec


class SEBlock1D(nn.Module):
    """Squeeze-and-excitation channel attention for 1D temporal features."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.excitation(self.pool(x))
        return x * weights


class DSConvBlock(nn.Module):
    """Depthwise separable temporal convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        dropout: float = 0.05,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm1d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.SiLU(inplace=True),
            SEBlock1D(out_channels) if use_attention else nn.Identity(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightHARNet(nn.Module):
    """Reference LightHARNet for channel-first inertial windows."""

    NAME = "LightHARNet"
    display_name = "LightHARNet"
    ARCHITECTURE = "Depthwise-separable temporal CNN + squeeze-and-excitation"
    ARCHITECTURE_COMPONENTS = ArchitectureSpec(attention=True, cnn=True, dense=True)
    INPUT_TYPE = "TS"
    SOURCE = "https://doi.org/10.1371/journal.pone.0358047.s002"
    NOTES = "Reference architecture from the paper; trained with the Arena protocol."
    INPUT_REQUIREMENTS = "Input is (B, C, T); T must be at least 2."

    def __init__(
        self,
        input_channels: int = 9,
        num_classes: int = 6,
        dropout: float = 0.20,
        use_attention: bool = True,
        stem_channels: int = 32,
        block_channels: tuple[int, ...] = (64, 96, 128),
        kernel_sizes: tuple[int, ...] = (5, 5, 3),
        attention_stages: tuple[bool, ...] | None = None,
        downsample_pool: str = "max",
        head_pool: str = "avg",
    ) -> None:
        super().__init__()
        if len(block_channels) != len(kernel_sizes):
            raise ValueError("block_channels and kernel_sizes must have equal lengths")
        if not block_channels:
            raise ValueError("LightHARNet requires at least one depthwise block")
        if attention_stages is None:
            attention_stages = tuple(use_attention for _ in block_channels)
        if len(attention_stages) != len(block_channels):
            raise ValueError("attention_stages must match the number of blocks")

        if downsample_pool == "max":
            downsample: nn.Module = nn.MaxPool1d(kernel_size=2)
        elif downsample_pool == "avg":
            downsample = nn.AvgPool1d(kernel_size=2)
        else:
            raise ValueError(f"Unknown downsample_pool: {downsample_pool}")

        layers: list[nn.Module] = [
            nn.Conv1d(input_channels, stem_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.SiLU(inplace=True),
        ]
        in_channels = stem_channels
        for index, (out_channels, kernel_size, stage_attention) in enumerate(
            zip(block_channels, kernel_sizes, attention_stages)
        ):
            layers.append(
                DSConvBlock(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    use_attention=stage_attention,
                )
            )
            if index == 0 and len(block_channels) > 1:
                layers.append(downsample)
            in_channels = out_channels
        self.features = nn.Sequential(*layers)

        if head_pool == "avg":
            self.pool: nn.Module = nn.AdaptiveAvgPool1d(1)
        elif head_pool == "max":
            self.pool = nn.AdaptiveMaxPool1d(1)
        else:
            raise ValueError(f"Unknown head_pool: {head_pool}")
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(block_channels[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


def build_lightharnet(
    *,
    input_channels: int,
    window_length: int,
    num_classes: int,
) -> LightHARNet:
    if window_length < 2:
        raise ValueError("LightHARNet requires at least two timesteps")
    return LightHARNet(input_channels=input_channels, num_classes=num_classes)
