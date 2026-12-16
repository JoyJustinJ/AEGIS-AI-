"""
ai/models/unet.py

Modular U-Net backbone for 2-channel Sentinel-1 SAR (VV, VH) flood segmentation.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ai.models.blocks import DoubleConv, DownBlock, UpBlock


class UNet(nn.Module):
    """
    4-level encoder-decoder U-Net for multi-spectral / SAR semantic segmentation.

    Default channel widths (32, 64, 128, 256, 512) balance representational capacity
    with low VRAM footprint on 6 GB GPUs (~7.8M parameters).
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 1,
        base_channels: int = 32,
        bilinear: bool = False,
        dropout: float = 0.0,
        use_attention: bool = False,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if base_channels <= 0:
            raise ValueError(f"base_channels must be positive, got {base_channels}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.bilinear = bilinear
        self.use_attention = use_attention

        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )

        self.inc = DoubleConv(in_channels, c1)
        self.down1 = DownBlock(c1, c2)
        self.down2 = DownBlock(c2, c3)
        self.down3 = DownBlock(c3, c4, dropout=dropout)
        self.down4 = DownBlock(c4, c5, dropout=dropout)

        self.up1 = UpBlock(c5, c4, c4, bilinear=bilinear, use_attention=use_attention)
        self.up2 = UpBlock(c4, c3, c3, bilinear=bilinear, use_attention=use_attention)
        self.up3 = UpBlock(c3, c2, c2, bilinear=bilinear, use_attention=use_attention)
        self.up4 = UpBlock(c2, c1, c1, bilinear=bilinear, use_attention=use_attention)

        self.out_conv = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(1) != self.in_channels:
            raise ValueError(
                f"Expected input tensor of shape (B, {self.in_channels}, H, W), "
                f"got {tuple(x.shape)}"
            )

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        d4 = self.up1(x5, x4)
        d3 = self.up2(d4, x3)
        d2 = self.up3(d3, x2)
        d1 = self.up4(d2, x1)

        logits: torch.Tensor = self.out_conv(d1)
        return logits
