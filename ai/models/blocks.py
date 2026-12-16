"""
ai/models/blocks.py

Shared modular convolutional, upsampling, and attention-gate building blocks
for AEGIS AI SAR flood segmentation architectures (U-Net & Attention U-Net).
Designed for torch.amp.autocast('cuda') mixed precision under a 6 GB VRAM budget.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as fn


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv2d -> BatchNorm2d -> ReLU blocks with optional Dropout2d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        mid = out_channels if mid_channels is None else mid_channels
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(mid, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class DownBlock(nn.Module):
    """Encoder downsampling stage: MaxPool2d(2) followed by DoubleConv."""

    def __init__(
        self, in_channels: int, out_channels: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.conv(self.pool(x))
        return out


class AttentionGate(nn.Module):
    """
    Additive soft-attention gate (Oktay et al., 2018) suppressing irrelevant
    background SAR clutter (specular surfaces, radar shadows) in skip connections.
    """

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        if inter_channels <= 0:
            raise ValueError(f"inter_channels must be positive, got {inter_channels}")

        self.w_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(inter_channels),
        )
        self.w_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g1 = self.w_gate(gate)
        x1 = self.w_skip(skip)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = fn.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        alpha: torch.Tensor = self.psi(self.relu(g1 + x1))
        return skip * alpha


class UpBlock(nn.Module):
    """
    Decoder upsampling stage with optional additive AttentionGate on the skip connection.
    Safely pads/aligns spatial dimensions so odd input shapes never raise cat size errors.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = False,
        use_attention: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            )
            up_out_channels = out_channels
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, out_channels, kernel_size=2, stride=2
            )
            up_out_channels = out_channels

        self.attention: AttentionGate | None = (
            AttentionGate(
                gate_channels=up_out_channels,
                skip_channels=skip_channels,
                inter_channels=max(skip_channels // 2, 1),
            )
            if use_attention
            else None
        )
        self.conv = DoubleConv(
            up_out_channels + skip_channels, out_channels, dropout=dropout
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            diff_y = skip.size(2) - x.size(2)
            diff_x = skip.size(3) - x.size(3)
            x = fn.pad(
                x,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        if self.attention is not None:
            skip = self.attention(x, skip)
        x = torch.cat([skip, x], dim=1)
        out: torch.Tensor = self.conv(x)
        return out
