"""
ai/training/losses.py

Loss functions for imbalanced satellite flood segmentation supporting Sen1Floods11
ignore_index (-1) pixel masking and all-ignored batch safety.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as fn


class MaskedBCEDiceLoss(nn.Module):
    """
    Combined Binary Cross-Entropy (with logits) and Soft Dice loss computed strictly
    over non-ignored pixels (target != ignore_index) in float32 precision.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        pos_weight: float | None = None,
        ignore_index: int = -1,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        if bce_weight < 0.0 or dice_weight < 0.0 or (bce_weight + dice_weight) <= 0.0:
            raise ValueError(
                f"bce_weight ({bce_weight}) and dice_weight ({dice_weight}) must be "
                "non-negative with positive sum"
            )
        if pos_weight is not None and pos_weight <= 0.0:
            raise ValueError(f"pos_weight must be positive, got {pos_weight}")
        if smooth <= 0.0:
            raise ValueError(f"smooth must be positive, got {smooth}")

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.pos_weight_buf: torch.Tensor | None
        if pos_weight is not None:
            self.register_buffer("pos_weight_buf", torch.tensor([pos_weight], dtype=torch.float32))
        else:
            self.pos_weight_buf = None

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 4 and logits.size(1) == 1:
            logits_2d = logits.squeeze(1)
        elif logits.ndim == 3:
            logits_2d = logits
        else:
            raise ValueError(
                f"Expected logits of shape (B, 1, H, W) or (B, H, W), got {tuple(logits.shape)}"
            )

        if logits_2d.shape != target.shape:
            raise ValueError(
                f"Logits shape {tuple(logits_2d.shape)} != target shape {tuple(target.shape)}"
            )

        valid_mask = target != self.ignore_index
        if not bool(valid_mask.any().item()):
            # Preserve graph connectivity with zero loss when an entire chip/batch is ignored
            return logits.sum() * 0.0

        valid_logits = logits_2d[valid_mask].float()
        valid_targets = target[valid_mask].float()

        unexpected = (valid_targets != 0.0) & (valid_targets != 1.0)
        if bool(unexpected.any().item()):
            raise ValueError("Target contains unexpected labels outside {ignore_index, 0, 1}")

        loss = torch.tensor(0.0, dtype=torch.float32, device=valid_logits.device)

        if self.bce_weight > 0.0:
            bce = fn.binary_cross_entropy_with_logits(
                valid_logits, valid_targets, pos_weight=self.pos_weight_buf
            )
            loss = loss + self.bce_weight * bce

        if self.dice_weight > 0.0:
            probs = torch.sigmoid(valid_logits)
            intersection = torch.sum(probs * valid_targets)
            union_sum = torch.sum(probs) + torch.sum(valid_targets)
            dice_loss = 1.0 - (2.0 * intersection + self.smooth) / (union_sum + self.smooth)
            loss = loss + self.dice_weight * dice_loss

        return loss
