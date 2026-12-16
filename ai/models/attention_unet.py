"""
ai/models/attention_unet.py

Attention U-Net and model factory for SAR flood water segmentation.
"""

from __future__ import annotations

from ai.models.unet import UNet


class AttentionUNet(UNet):
    """
    Attention U-Net extending UNet with additive soft-attention gates on all
    decoder skip connections to suppress SAR backscatter noise and clutter.
    """

    def __init__(
        self,
        in_channels: int = 2,
        num_classes: int = 1,
        base_channels: int = 32,
        bilinear: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            bilinear=bilinear,
            dropout=dropout,
            use_attention=True,
        )


def build_segmentation_model(
    arch: str,
    in_channels: int = 2,
    num_classes: int = 1,
    base_channels: int = 32,
    bilinear: bool = False,
    dropout: float = 0.0,
) -> UNet:
    """Instantiate a supported segmentation architecture from config string."""
    key = arch.strip().lower()
    if key == "unet":
        return UNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            bilinear=bilinear,
            dropout=dropout,
            use_attention=False,
        )
    if key in ("attention_unet", "attention-unet", "attunet"):
        return AttentionUNet(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            bilinear=bilinear,
            dropout=dropout,
        )
    raise ValueError(f"Unsupported segmentation architecture '{arch}'")
